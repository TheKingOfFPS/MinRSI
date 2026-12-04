"""Private Unix-domain connection on the GPU host, relayed over an existing SSH session."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import resource
import selectors
import shlex
import socket
import struct
import subprocess
import sys
import time

MAX_FRAME = 4 * 1024 * 1024
MAX_JOBS = 128
TIMEOUT = 600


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


def exchange(message):
    path = os.environ['TIR_BRIDGE_SOCKET']
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as conn:
        conn.settimeout(TIMEOUT)
        conn.connect(path)
        with conn.makefile('rwb') as stream:
            send(stream, message)
            result = receive(stream)
    if result.get('id') != message['id'] or 'result' not in result:
        raise RuntimeError("invalid executor response")
    return result['result']


def request_batch(requests):
    if not isinstance(requests, list) or not 1 <= len(requests) <= MAX_JOBS:
        raise ValueError("invalid batch")
    result = exchange({'op': 'batch', 'id': os.urandom(16).hex(), 'jobs': requests})
    if not isinstance(result, list) or len(result) != len(requests):
        raise RuntimeError("incomplete executor batch")
    return result


def reserve_sessions(owners):
    return exchange({'op':'reserve','id':os.urandom(16).hex(),'owners':owners})

def release_sessions(handles):
    return exchange({'op':'release','id':os.urandom(16).hex(),'handles':handles})


def remote_server(path):
    # The SSH process owns a fresh directory to avoid binding to an existing endpoint.
    os.umask(0o077)
    path.parent.mkdir(mode=0o700, exist_ok=False)
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as server, selectors.DefaultSelector() as poll:
            server.bind(str(path))
            os.chmod(path, 0o600)
            server.listen(2)
            poll.register(server, selectors.EVENT_READ)
            poll.register(sys.stdin.buffer, selectors.EVENT_READ)
            while True:
                for key, _ in poll.select():
                    if key.fileobj is not server:
                        return
                    conn, _ = server.accept()
                    with conn:
                        conn.settimeout(TIMEOUT)
                        with conn.makefile('rwb') as client:
                            try:
                                msg = receive(client)
                            except (OSError, ValueError, EOFError):
                                continue
                            send(sys.stdout.buffer, msg)
                            answer = receive(sys.stdin.buffer)
                            try:
                                send(client, answer)
                            except OSError:
                                pass
    finally:
        if path.is_socket():
            path.unlink()
        path.parent.rmdir()


def local_executor(ssh, remote_script, endpoint, receipt):
    from sandbox import execute_batch, POOL, SESSION_PROTOCOL
    attest = json.loads(receipt.read_text())
    if attest.get('session_protocol')!=SESSION_PROTOCOL or attest.get('status') != 'PASS' or attest.get('phase') not in ('executor', 'cpu'):
        raise RuntimeError("a successful CPU executor acceptance receipt is required")
    pinned=attest.get('executor_image',attest.get('image_id'))
    POOL.pin(pinned)
    import hashlib
    fingerprint = hashlib.sha256(receipt.read_bytes()).hexdigest()
    cmd = shlex.join(['python3', '-B', remote_script, 'remote', endpoint])
    with subprocess.Popen([*ssh, cmd], stdin=subprocess.PIPE, stdout=subprocess.PIPE) as tunnel:
        try:
            while True:
                request = receive(tunnel.stdout)
                if request.get('op') == 'hello':
                    result = {'cpu_sha256': fingerprint,'session_protocol':SESSION_PROTOCOL,'executor_image':pinned}
                elif request.get('op')=='reserve':
                    result=POOL.reserve(request['owners'])
                elif request.get('op')=='release':
                    handles=request['handles']
                    if not isinstance(handles,list) or len(handles)>4: raise ValueError('invalid release')
                    result=POOL.release(handles)
                elif request.get('op') == 'batch' and isinstance(request.get('jobs'),list) and 1 <= len(request['jobs']) <= MAX_JOBS:
                    tick = time.time()
                    before = cpu_time()
                    result = execute_batch(request['jobs'])
                    ledger = os.environ.get('TIR_RELAY_LEDGER')
                    if ledger:
                        end = cpu_time()
                        record = dict(request_id=request['id'], started_unix=tick, ended_unix=time.time(),
                                      jobs=len(result), receipt_sha256=fingerprint,
                                      controller_and_cli_cpu_s={k:end[k]-v for k,v in before.items()})
                        with open(ledger, 'a', encoding='utf8') as stream:
                            stream.write(json.dumps(record, separators=(',', ':'))+'\n')
                else:
                    raise ValueError("unexpected executor operation")
                send(tunnel.stdin, {'id': request['id'], 'result': result})
        except EOFError:
            pass
        finally:
            POOL.release(list(POOL.leases))
            tunnel.stdin.close()
            if tunnel.poll() is None:
                tunnel.terminate()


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
