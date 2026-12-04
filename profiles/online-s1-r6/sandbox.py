"""Authenticated handles refer to one isolated, persistent CPU interpreter per rollout."""
import concurrent.futures
import dataclasses
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import selectors
import subprocess
import tempfile
import threading
import time
import uuid

R5_EXECUTOR_PROTOCOL=3
SESSION_PROTOCOL='persistent_rollout_v1'
MAX_LIVE_SESSIONS=DEFAULT_MAX_WORKERS=4
DEFAULT_TIMEOUT_S=4.0
MAX_CALLS=4
MAX_JOB_BYTES=15000
MAX_ATTACHED_BYTES=12288
MEMORY_BYTES=384*1024**2
PIDS=8
IDLE_S=120
LIFETIME_S=480
DOCKER=['/usr/bin/docker','--host','unix:///run/docker.sock']
IMAGE_FILE=Path(os.environ.get('RSI_IMAGE_ID_FILE', 'artifacts/executor/image-id.txt')).resolve()
CTRL_DIR=Path(tempfile.gettempdir())/('r5-tir-cpu-v2-'+str(os.getuid()))
WIRE_STATUS={'ok':'ok','model_error':'error','resource_limit':'limit','startup_failure':'infra_startup',
             'protocol_failure':'infra_protocol','infrastructure_failure':'infra_failure',
             'session_lost':'infra_session_lost','capacity':'infra_capacity'}

@dataclasses.dataclass
class ExecutionResult:
    status:str
    output:str
    error:str
    elapsed_ms:float
    output_truncated:bool=False
    cpu_seconds:float|None=None
    peak_rss_kib:int|None=None
    container_cpu_seconds:float|None=None
    container_memory_peak_bytes:int|None=None
    container_wall_ms:int|None=None

@dataclasses.dataclass
class TrajectorySession:
    session_id:str=dataclasses.field(default_factory=lambda:uuid.uuid4().hex)
    calls:list=dataclasses.field(default_factory=list)

def failed(kind,why):
    return dict(status=kind,error=str(why)[:240],output='',elapsed_ms=0,output_truncated=False)

def image_id():
    value=IMAGE_FILE.read_text().strip()
    if not re.fullmatch('sha256:[0-9a-f]{64}',value):
        raise ValueError('invalid immutable image ID')
    return value

def docker_args(slot,cidfile,immutable_image):
    return [*DOCKER,'run','--interactive','--rm','--pull=never','--runtime=runc',
            '--name',f'tir-rsi-r5-v2-slot-{slot}','--label','org.tir-rsi.executor=persistent-v1',
            '--cidfile',str(cidfile),'--read-only','--user','65534:65534','--cap-drop=ALL',
            '--security-opt=no-new-privileges=true','--network=none','--ipc=none','--cgroupns=private',
            '--hostname=tir-executor','--log-driver=none','--cpus=1','--pids-limit',str(PIDS),
            '--memory',str(MEMORY_BYTES),'--memory-swap',str(MEMORY_BYTES),
            '--ulimit','nofile=48:48','--ulimit','core=0:0','--ulimit','fsize=0:0',immutable_image]

def exchange_frame(proc,data,timeout):
    deadline=time.monotonic()+timeout
    output=bytearray()
    stderr=bytearray()
    sent=0
    with selectors.DefaultSelector() as sel:
        sel.register(proc.stdout,selectors.EVENT_READ,'out')
        sel.register(proc.stderr,selectors.EVENT_READ,'err')
        if data: sel.register(proc.stdin,selectors.EVENT_WRITE,'in')
        while sel.get_map():
            left=deadline-time.monotonic()
            if left<=0: raise TimeoutError('executor transport timeout')
            for key,_ in sel.select(left):
                if key.data=='in':
                    sent+=os.write(key.fd,data[sent:sent+4096])
                    if sent==len(data): sel.unregister(key.fd)
                    continue
                buf=output if key.data=='out' else stderr
                block=os.read(key.fd,min(4096,MAX_ATTACHED_BYTES+1-len(buf)))
                if not block:
                    sel.unregister(key.fd)
                    if key.data=='out': raise EOFError('executor closed')
                    continue
                buf.extend(block)
                if len(buf)>MAX_ATTACHED_BYTES: raise ValueError('executor frame exceeds limit')
                if key.data=='out' and b'\n' in buf:
                    if not buf.endswith(b'\n') or buf.count(b'\n')!=1: raise ValueError('invalid framing')
                    value=json.loads(buf)
                    if not isinstance(value,dict): raise ValueError('invalid supervisor response')
                    return value
    raise EOFError('executor closed')

class Lease:
    def __init__(self,owner,slot,lock,immutable_image):
        self.owner=owner
        self.image=immutable_image
        self.handle=uuid.uuid4().hex
        self.lock=lock
        self.slot=slot
        self.proc=None
        self.ready=False
        self.tmp=None
        self.created=self.used=time.monotonic()
        self.cache={}
        self.terminal=False
        self.serial=threading.Lock()

    def start(self):
        self.tmp=tempfile.TemporaryDirectory(dir=CTRL_DIR)
        self.cidfile=Path(self.tmp.name)/'cid'
        self.proc=subprocess.Popen(docker_args(self.slot,self.cidfile,self.image),stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,stderr=subprocess.PIPE,close_fds=True,bufsize=0,start_new_session=True)
        for stream in (self.proc.stdin,self.proc.stdout,self.proc.stderr):
            os.set_blocking(stream.fileno(),False)
        if exchange_frame(self.proc,b'',12).get('status')!='ready':
            raise RuntimeError('interpreter supervision handshake failed')
        self.ready=True

    def stop(self):
        self.terminal=True
        if self.proc:
            self.proc.stdin.close()
            try: self.proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                cid=self.cidfile.read_text().strip() if self.cidfile.is_file() else ''
                if re.fullmatch('[0-9a-f]{64}',cid):
                    try:
                        subprocess.run([*DOCKER,'rm','--force',cid],stdout=subprocess.DEVNULL,
                                       stderr=subprocess.DEVNULL,timeout=6,check=False)
                    except subprocess.TimeoutExpired: pass
                if self.proc.poll() is None: self.proc.kill()
                self.proc.wait(timeout=3)
            self.proc.stdout.close()
            self.proc.stderr.close()
            self.proc=None
        if self.tmp:
            self.tmp.cleanup()
            self.tmp=None
        if self.lock:
            self.lock.close()
            self.lock=None

    def call(self,turn,code):
        digest=hashlib.sha256(code.encode()).hexdigest()
        with self.serial:
            if turn in self.cache:
                old,result=self.cache[turn]
                if digest!=old: return failed('protocol_failure','operation identity changed')
                return {**result,'cached':True}
            if not self.terminal and (time.monotonic()-self.used>IDLE_S or time.monotonic()-self.created>LIFETIME_S):
                self.stop()
            if self.terminal: return failed('session_lost','previous interpreter is unavailable')
            if turn!=len(self.cache)+1 or not 1<=turn<=MAX_CALLS:
                return failed('protocol_failure','turn out of order')
            tick=time.monotonic()
            try:
                if self.proc is None: self.start()
                raw=json.dumps(dict(code=code,turn=turn),ensure_ascii=False).encode()+b'\n'
                if len(raw)>65536: raise ValueError('request size')
                result=exchange_frame(self.proc,raw,8)
                if result.get('status') not in WIRE_STATUS or any(not isinstance(result.get(k),str)
                    or len(result[k])>325 for k in ('output','error')):
                    raise ValueError('invalid supervisor result')
                if result['status']=='resource_limit':
                    result['output']={'wall_timeout':'TimeoutError: execution exceeded 4s',
                                      'output_limit':'OutputLimitError: output exceeded byte limit'}[result['error']]
                    result['output_truncated']=result['error']=='output_limit'
                if result.get('session_terminal') or result['status'] not in ('ok','model_error'):
                    self.stop()
            except (EOFError,OSError,ValueError,KeyError,RuntimeError,TimeoutError,subprocess.TimeoutExpired) as error:
                kind='startup_failure' if not self.ready else 'infrastructure_failure'
                result=failed(kind,type(error).__name__+': '+str(error))
                self.stop()
            result['container_wall_ms']=int((time.monotonic()-tick)*1000)
            result['operation_id']=hashlib.sha256(f'{self.handle}:{turn}:{digest}'.encode()).hexdigest()
            self.used=time.monotonic()
            self.cache[turn]=(digest,result)
            return result

class SessionPool:
    def __init__(self):
        self.leases={}
        self.control=threading.RLock()
        self.immutable_image=None

    def pin(self,expected):
        if not isinstance(expected,str) or expected!=image_id():
            raise ValueError('executor image does not match CPU receipt')
        with self.control:
            if self.leases or self.immutable_image not in (None,expected):
                raise ValueError('cannot change a live executor identity')
            self.immutable_image=expected

    def reserve(self,owners):
        if not isinstance(owners,list) or not 1<=len(owners)<=MAX_LIVE_SESSIONS or len(set(owners))!=len(owners):
            raise ValueError('invalid reservation wave')
        if not all(isinstance(o,str) and re.fullmatch('[A-Za-z0-9_.-]{1,100}',o) for o in owners):
            raise ValueError('invalid session identity')
        CTRL_DIR.mkdir(mode=0o700,exist_ok=True)
        if CTRL_DIR.is_symlink() or CTRL_DIR.stat().st_uid!=os.getuid() or CTRL_DIR.stat().st_mode&0o077:
            raise ValueError('unsafe executor control directory')
        with self.control:
            now=time.monotonic()
            for handle,lease in list(self.leases.items()):
                if now-lease.used>IDLE_S or now-lease.created>LIFETIME_S: self.release([handle])
            values=[]
            for owner in owners:
                lease=next((x for x in self.leases.values() if x.owner==owner),None)
                if lease is None:
                    if len(self.leases)>=MAX_LIVE_SESSIONS:
                        values.append(failed('capacity','all interpreter leases are allocated'))
                        continue
                    for slot in range(MAX_LIVE_SESSIONS):
                        lock=(CTRL_DIR/f'slot-{slot}.lock').open('a')
                        try: fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
                        except BlockingIOError:
                            lock.close()
                            continue
                        lease=Lease(owner,slot,lock,self.immutable_image or image_id())
                        self.leases[lease.handle]=lease
                        break
                values.append(dict(status='ok',handle=lease.handle) if lease else failed('capacity','no free execution slot'))
            return values

    def release(self,handles):
        with self.control:
            leases=[self.leases.pop(h) for h in dict.fromkeys(handles) if h in self.leases]
        def finish(lease):
            with lease.serial: lease.stop()
        if len(leases)==1:
            finish(leases[0])
        elif leases:
            with concurrent.futures.ThreadPoolExecutor(max_workers=len(leases)) as pool:
                list(pool.map(finish,leases))
        return True

    def batch(self,jobs):
        if not isinstance(jobs,list) or not 1<=len(jobs)<=MAX_LIVE_SESSIONS:
            raise ValueError('execution wave exceeds persistent session capacity')
        if len({j.get('handle') for j in jobs})!=len(jobs):
            raise ValueError('duplicate session in execution wave')
        def run(job):
            code=job['code']
            if not isinstance(code,str) or len(code.encode())>MAX_JOB_BYTES or type(job['turn']) is not int:
                return failed('protocol_failure','invalid cell')
            with self.control: lease=self.leases.get(job.get('handle'))
            if lease is None: return failed('session_lost','unknown or expired session handle')
            return lease.call(job['turn'],code)
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(jobs)) as pool:
            return list(pool.map(run,jobs))

POOL=SessionPool()
def execute_batch(requests):
    return POOL.batch(requests)

# Keep the lease even if the caller discarded an unsuccessful copy of its
# trajectory state. A transport retry uses the same handle, turn and code.
_HANDLES={}

def close_sessions(sessions):
    import tir_bridge
    handles=[_HANDLES.pop(s.session_id) for s in sessions if s.session_id in _HANDLES]
    if handles:
        tir_bridge.release_sessions(handles)

def run_batch(items,*,max_workers=DEFAULT_MAX_WORKERS,timeout_s=DEFAULT_TIMEOUT_S):
    import tir_bridge
    if not items: return []
    if len(items)>MAX_LIVE_SESSIONS or timeout_s!=DEFAULT_TIMEOUT_S or not 1<=max_workers<=DEFAULT_MAX_WORKERS:
        raise ValueError('invalid persistent execution wave')
    wire=[None]*len(items)
    try:
        new=[(i,s) for i,(s,_) in enumerate(items) if s.session_id not in _HANDLES and not s.calls]
        if new:
            replies=tir_bridge.reserve_sessions([s.session_id for _,s in new])
            for (i,s),v in zip(new,replies,strict=True):
                if v.get('status')=='ok' and re.fullmatch('[a-f0-9]{32}',v.get('handle','')):
                    _HANDLES[s.session_id]=v['handle']
                else: wire[i]=v
        jobs=[]
        for i,(sess,code) in enumerate(items):
            if wire[i] is not None: continue
            if sess.session_id not in _HANDLES:
                wire[i]=failed('session_lost','previous interpreter is unavailable')
                continue
            jobs.append((i,dict(handle=_HANDLES[sess.session_id],turn=len(sess.calls)+1,code=code)))
        if jobs:
            values=tir_bridge.request_batch([j for _,j in jobs])
            for (i,_),value in zip(jobs,values,strict=True): wire[i]=value
    except Exception as e:
        wire=[v or failed('infrastructure_failure','executor transport '+type(e).__name__) for v in wire]
    out=[]
    for (sess,_),value in zip(items,wire,strict=True):
        status=WIRE_STATUS.get(value.get('status'),'infra_protocol')
        if status=='limit' and value.get('error')=='wall_timeout': status='timeout'
        rec=ExecutionResult(status,value.get('output',''),value.get('error',''),value.get('elapsed_ms',0),
            value.get('output_truncated',False),value.get('cpu_seconds'),value.get('peak_rss_kib'),
            value.get('container_cpu_seconds'),value.get('container_memory_peak_bytes'),value.get('container_wall_ms'))
        if not status.startswith('infra'): sess.calls.append(status)
        out.append(rec)
    return out
