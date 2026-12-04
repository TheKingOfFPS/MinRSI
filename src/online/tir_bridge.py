"""Private Unix-domain connection on the GPU host, relayed over an existing SSH session."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import resource
import signal
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict
from pool_profile import PROFILE
import shlex
import socket
import struct
import subprocess
import sys
import time

MAX_FRAME = 4 * 1024 * 1024
MAX_JOBS = 128
TIMEOUT = 600
DISPATCH_PROTOCOL = 'multiplex_warm_v2'


def read_exact(stream, length):
    chunks = bytearray()
    while len(chunks) < length:
        data = stream.read(length - len(chunks))
        if not data:
            raise EOFError("bridge closed")
        chunks.extend(data)
    return bytes(chunks)


def receive(stream):
    length = struct.unpack(">I", read_exact(stream, 4))[0]
    if not 1 <= length <= MAX_FRAME:
        raise ValueError("bridge frame size outside bounds")
    return json.loads(read_exact(stream, length))


def send(stream, obj):
    data = json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()
    if len(data) > MAX_FRAME:
        raise ValueError("bridge frame exceeds budget")
    stream.write(struct.pack(">I", len(data)) + data)
    stream.flush()


def exchange(message,*,timeout=TIMEOUT):
    path = os.environ['TIR_BRIDGE_SOCKET']
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as conn:
        conn.settimeout(timeout)
        conn.connect(path)
        with conn.makefile('rwb') as stream:
            send(stream, message)
            result = receive(stream)
    if result.get('id')==message['id'] and 'error' in result:
        raise RuntimeError("executor operation failed: "+str(result['error'])[:240])
    if result.get('id') != message['id'] or 'result' not in result:
        raise RuntimeError("invalid executor response")
    return result['result']

def verify_executor(receipt_sha256):
    hello=exchange({'op':'hello','id':os.urandom(16).hex()})
    if (hello.get('cpu_sha256')!=receipt_sha256 or hello.get('dispatch_protocol')!=DISPATCH_PROTOCOL
            or hello.get('pool_profile')!=asdict(PROFILE)):
        raise RuntimeError("executor receipt or batch dispatch protocol differs")


def request_batch(requests):
    if not isinstance(requests, list) or not 1 <= len(requests) <= MAX_JOBS:
        raise ValueError("invalid batch")
    result = exchange({'op': 'batch', 'id': os.urandom(16).hex(), 'jobs': requests})
    if not isinstance(result, list) or len(result) != len(requests):
        raise RuntimeError("incomplete executor batch")
    return result


def prepare_standby():
    return exchange({'op':'warm','id':os.urandom(16).hex()},timeout=1) is True


def reserve_sessions(owners):
    return exchange({'op':'reserve','id':os.urandom(16).hex(),'owners':owners})

def lookup_sessions(owners):
    result=exchange({'op':'lookup','id':os.urandom(16).hex(),'owners':owners})
    if not isinstance(result,list) or len(result)!=len(owners):
        raise RuntimeError('invalid session lookup response')
    return result

def release_sessions(handles):
    return exchange({'op':'release','id':os.urandom(16).hex(),'handles':handles})


MAX_IN_FLIGHT=12

def remote_server(path):
    # Only the sender lock covers framing. A slow reply must not monopolize SSH.
    os.umask(0o077)
    path.parent.mkdir(mode=0o700,exist_ok=False)
    pending={}
    table=threading.Lock()
    writer=threading.Lock()
    closed=threading.Event()
    slots=threading.BoundedSemaphore(MAX_IN_FLIGHT)

    def read_replies():
        try:
            while True:
                reply=receive(sys.stdin.buffer)
                with table:
                    pending[reply['id']].set_result(reply)
        except (EOFError,OSError,ValueError,KeyError,RuntimeError):
            pass
        finally:
            with table:
                closed.set()
                for future in pending.values():
                    if not future.done():future.set_exception(EOFError('executor link closed'))

    def serve(conn):
        try:
            with conn,conn.makefile('rwb') as stream:
                req=receive(stream)
                key=req['id']
                future=Future()
                with table:
                    if closed.is_set() or key in pending:return
                    pending[key]=future
                try:
                    with writer:send(sys.stdout.buffer,req)
                    send(stream,future.result(timeout=TIMEOUT))
                finally:
                    with table:pending.pop(key,None)
        except (EOFError,OSError,ValueError,KeyError,TimeoutError):
            pass
        finally:slots.release()

    try:
        with socket.socket(socket.AF_UNIX,socket.SOCK_STREAM) as server, ThreadPoolExecutor(MAX_IN_FLIGHT) as workers:
            server.bind(str(path));os.chmod(path,0o600)
            server.listen(MAX_IN_FLIGHT);server.settimeout(.25)
            reader=threading.Thread(target=read_replies,name='tir-ssh-replies',daemon=True)
            reader.start()
            while not closed.is_set():
                if not slots.acquire(timeout=.25):continue
                try:conn,_=server.accept()
                except socket.timeout:
                    slots.release();continue
                conn.settimeout(TIMEOUT)
                workers.submit(serve,conn)
    finally:
        path.unlink(missing_ok=True)
        path.parent.rmdir()


def operation_keys(req):
    if req['op']=='batch':
        return {('owner',j['open_owner']) if 'open_owner' in j else ('handle',j['handle']) for j in req['jobs']}
    if req['op'] in ('lookup','reserve'):return {('owner',v) for v in req['owners']}
    if req['op']=='release':return {('handle',v) for v in req['handles']}
    return set()


def dispatch(reader,writer,execute):
    # Serialize operations on the same owner or handle in arrival order.
    # Different leases may finish out of order on one duplex transport.
    slots=threading.BoundedSemaphore(MAX_IN_FLIGHT)
    mutex=threading.Lock()
    tails={}
    def run(req,dependencies):
        for prior in dependencies:prior.result()
        try:reply={'id':req['id'],'result':execute(req)}
        except Exception as exc:reply={'id':req['id'],'error':type(exc).__name__+': '+str(exc)[:200]}
        with mutex:send(writer,reply)
    def finished(future,keys):
        with mutex:
            for key in keys:
                if tails.get(key) is future:del tails[key]
        slots.release()
    with ThreadPoolExecutor(MAX_IN_FLIGHT) as workers:
        while True:
            slots.acquire()
            try:req=receive(reader)
            except EOFError:return
            keys=operation_keys(req)
            with mutex:
                dependencies={tails[k] for k in keys if k in tails}
                future=workers.submit(run,req,dependencies)
                for k in keys:tails[k]=future
            future.add_done_callback(lambda f,keys=keys:finished(f,keys))


def local_executor(ssh, remote_script, endpoint, receipt):
    from sandbox import SessionPool, SESSION_PROTOCOL
    from pool_profile import PROFILE
    import hashlib
    attest=json.loads(receipt.read_bytes())
    if (attest.get('session_protocol')!=SESSION_PROTOCOL or attest.get('status')!='PASS'
            or attest.get('phase') not in ('executor','cpu') or attest.get('pool_profile')!=asdict(PROFILE)):
        raise RuntimeError("executor profile lacks an exact CPU acceptance receipt")
    pinned=attest.get('executor_image',attest.get('image_id'))
    pool=SessionPool(PROFILE)
    pool.pin(pinned)
    fingerprint=hashlib.sha256(receipt.read_bytes()).hexdigest()
    ledger=os.environ.get('TIR_RELAY_LEDGER')
    ledger_lock=threading.Lock()
    previous=cpu_time()

    def meter(request_id,op,started,n,cells=()):
        nonlocal previous
        if ledger:
            with ledger_lock:
                current=cpu_time()
                record=dict(request_id=request_id,op=op,started_unix=started,ended_unix=time.time(),jobs=n,
                            receipt_sha256=fingerprint,controller_and_cli_cpu_s={k:current[k]-previous[k] for k in current},
                            cpu_scope='process_tree_since_previous_ledger_entry')
                if cells:
                    record['dispatch_origins']=[v.get('dispatch_origin') for v in cells]
                    record['ready_ms']=[v.get('docker_ready_ms') for v in cells]
                    record['cached']=[bool(v.get('cached')) for v in cells]
                previous=current
                with open(ledger,'a',encoding='utf8') as stream:stream.write(json.dumps(record)+'\n')

    def execute(req):
        op=req['op']
        if op=='hello':
            return dict(cpu_sha256=fingerprint,session_protocol=SESSION_PROTOCOL,executor_image=pinned,
                        dispatch_protocol=DISPATCH_PROTOCOL,pool_profile=asdict(PROFILE))
        started=time.time()
        cells=[]
        try:
            if op=='warm':
                pool.prepare()
                return True
            if op=='reserve':return pool.reserve(req['owners'])
            if op=='lookup':return pool.lookup(req['owners'])
            if op=='release' and isinstance(req['handles'],list) and len(req['handles'])<=PROFILE.slots:
                return pool.release(req['handles'])
            if op=='batch':
                cells=pool.batch(req['jobs'])
                return cells
            raise ValueError("unexpected executor operation")
        finally:meter(req['id'],op,started,len(req.get('jobs',req.get('handles',[]))),cells)

    cmd=shlex.join(['python3','-B',remote_script,'remote',endpoint])
    with subprocess.Popen([*ssh,cmd],stdin=subprocess.PIPE,stdout=subprocess.PIPE) as tunnel:
        previous_term=signal.getsignal(signal.SIGTERM)
        signal.signal(signal.SIGTERM,lambda *_:tunnel.terminate() if tunnel.poll() is None else None)
        try:
            pool.take_host()
            pool.prepare()
            dispatch(tunnel.stdout,tunnel.stdin,execute)
        finally:
            try:pool.shutdown()
            finally:
                meter('shutdown','shutdown',time.time(),0)
                tunnel.stdin.close()
                if tunnel.poll() is None:tunnel.terminate()
                signal.signal(signal.SIGTERM,previous_term)


def cpu_time():
    user = resource.getrusage(resource.RUSAGE_SELF)
    children = resource.getrusage(resource.RUSAGE_CHILDREN)
    return dict(user=user.ru_utime + children.ru_utime, system=user.ru_stime + children.ru_stime)


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    modes=parser.add_subparsers(dest='mode',required=True)
    remote=modes.add_parser('remote')
    remote.add_argument('path',type=Path)
    local=modes.add_parser('local')
    local.add_argument('--remote-script',required=True)
    local.add_argument('--endpoint',required=True)
    local.add_argument('--cpu-receipt',type=Path,required=True)
    local.add_argument('ssh',nargs=argparse.REMAINDER)
    args=parser.parse_args()
    if args.mode=='remote':
        remote_server(args.path)
    else:
        command=args.ssh[1:] if args.ssh[:1]==['--'] else args.ssh
        if not command or Path(command[0]).name!='ssh':
            parser.error("expected an SSH client command")
        local_executor(command,args.remote_script,args.endpoint,args.cpu_receipt)
