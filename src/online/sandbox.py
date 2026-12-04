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
from pool_profile import PROFILE, Profile

R5_EXECUTOR_PROTOCOL=3
SESSION_PROTOCOL='persistent_rollout_v1'
MAX_LIVE_SESSIONS=PROFILE.slots
DEFAULT_MAX_WORKERS=PROFILE.active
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

def docker_args(slot,cidfile,immutable_image,cpus=None):
    return [*DOCKER,'run','--interactive','--rm','--pull=never','--runtime=runc',
            '--name',f'tir-rsi-r5-v2-slot-{slot}','--label','org.tir-rsi.executor=persistent-v1',
            '--cidfile',str(cidfile),'--read-only','--user','65534:65534','--cap-drop=ALL',
            '--security-opt=no-new-privileges=true','--network=none','--ipc=none','--cgroupns=private',
            '--hostname=tir-executor','--log-driver=none','--cpus=1','--pids-limit',str(PIDS),
            '--memory',str(MEMORY_BYTES),'--memory-swap',str(MEMORY_BYTES),
            '--ulimit','nofile=48:48','--ulimit','core=0:0','--ulimit','fsize=0:0',*(['--cpuset-cpus',cpus] if cpus else []),immutable_image]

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
    def __init__(self,owner,slot,lock,immutable_image,cpus=None):
        self.cpus=cpus
        self.from_standby=owner is None
        self.ready_ms=None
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
        tick=time.monotonic()
        self.tmp=tempfile.TemporaryDirectory(dir=CTRL_DIR)
        self.cidfile=Path(self.tmp.name)/'cid'
        self.proc=subprocess.Popen(docker_args(self.slot,self.cidfile,self.image,self.cpus),stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,stderr=subprocess.PIPE,close_fds=True,bufsize=0,start_new_session=True)
        for stream in (self.proc.stdin,self.proc.stdout,self.proc.stderr):
            os.set_blocking(stream.fileno(),False)
        boot=exchange_frame(self.proc,b'',12)
        if boot.get('status')!='ready' or boot.get('claim_protocol')!=1:
            raise RuntimeError('interpreter supervision handshake failed')
        self.ready=True
        self.ready_ms=round((time.monotonic()-tick)*1000,3)

    def claim(self):
        if self.proc is not None:
            reply=exchange_frame(self.proc,b'{"claim":true}\n',4)
            if reply!={'status':'claimed'}:
                raise RuntimeError('fresh interpreter claim was not acknowledged')
        self.created=self.used=time.monotonic()

    def stop(self):
        self.terminal=True
        if self.proc:
            self.proc.stdin.close()
            try:rc=self.proc.wait(timeout=2)
            except subprocess.TimeoutExpired:rc=None
            if rc!=0:
                cid=self.cidfile.read_text().strip() if self.cidfile.is_file() else ''
                if re.fullmatch('[0-9a-f]{64}',cid):
                    removed=subprocess.run([*DOCKER,'rm','--force',cid],stdout=subprocess.DEVNULL,
                                           stderr=subprocess.DEVNULL,timeout=6)
                    selector='id='+cid if removed.returncode else None
                elif rc is None:
                    raise RuntimeError('cannot confirm shutdown without a container ID')
                else:
                    # An early CLI failure can lack a cidfile. Never remove an
                    # object by name. Only acknowledge a verified empty slot.
                    selector=f'name=^/tir-rsi-r5-v2-slot-{self.slot}$'
                if selector:
                    remaining=subprocess.check_output([*DOCKER,'ps','-aq','--no-trunc',
                        '--filter',selector],timeout=6).strip()
                    if remaining:raise RuntimeError('executor container still present after shutdown')
                if self.proc.poll() is None:self.proc.kill()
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
                if turn==1: self.claim()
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
            result['dispatch_origin']='continuation' if turn>1 else 'standby' if self.from_standby else 'cold'
            if turn==1:result['docker_ready_ms']=self.ready_ms
            result['container_wall_ms']=int((time.monotonic()-tick)*1000)
            result['operation_id']=hashlib.sha256(f'{self.handle}:{turn}:{digest}'.encode()).hexdigest()
            self.used=time.monotonic()
            self.cache[turn]=(digest,result)
            return result

def ensure_control():
    CTRL_DIR.mkdir(mode=0o700,exist_ok=True)
    if CTRL_DIR.is_symlink() or CTRL_DIR.stat().st_uid!=os.getuid() or CTRL_DIR.stat().st_mode&0o077:
        raise ValueError('unsafe executor control directory')


class SessionPool:
    def __init__(self,profile=None):
        # The legacy single-process CPU fixtures explicitly exercise four cold slots.
        self.profile=profile or Profile(4,4,0)
        self.leases={}
        self.control=threading.RLock()
        self.condition=threading.Condition(self.control)
        self.active=threading.BoundedSemaphore(self.profile.active)
        self.immutable_image=None
        self.spares=[]
        self.warming=0
        self.retiring=set()
        self.closed=False
        self.failure=None
        self.warmer=None
        self.demand=0.
        self.opened_warm=0
        self.host_lock=None
        self.cpu_set=None

    def take_host(self):
        ensure_control()
        self.host_lock=(CTRL_DIR/'pool-controller.lock').open('a')
        try:
            fcntl.flock(self.host_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            # The frozen R6 relay predates this controller lock and can have
            # zero resident containers between batches. Check its process too.
            for cmdline in Path('/proc').glob('[0-9]*/cmdline'):
                if cmdline.parent.name==str(os.getpid()):continue
                try:argv=cmdline.read_bytes().split(b'\0')
                except (FileNotFoundError,ProcessLookupError,PermissionError):continue
                if (any(a.endswith(b'/tir_bridge.py') and b==b'local' for a,b in zip(argv,argv[1:]))
                        and any(b'rsi_dr_grpo_m0_tir_v1/' in a for a in argv)):
                    raise RuntimeError('another TIR relay is live on this executor host')
            live=subprocess.check_output([*DOCKER,'ps','-q','--filter','label=org.tir-rsi.executor=persistent-v1'],timeout=8)
            if live.strip():raise RuntimeError('an executor already owns this Docker host')
            cpus=sorted(os.sched_getaffinity(0))
            if len(cpus)<self.profile.active:raise RuntimeError('insufficient CPU affinity for sealed pool profile')
            self.cpu_set=','.join(map(str,cpus[-self.profile.active:]))
        except BaseException:
            self.host_lock.close();self.host_lock=None
            raise

    def prepare(self):
        with self.condition:
            self.demand=time.monotonic()
            if self.profile.spares and self.warmer is None:
                self.warmer=threading.Thread(target=self.maintain,name='tir-clean-standby')
                self.warmer.start()
            self.condition.notify_all()

    def maintain(self):
        try:self.warm_loop()
        except Exception as error:
            with self.condition:
                self.failure=error
                self.condition.notify_all()


    def allocate(self,owner):
        ensure_control()
        for slot in range(self.profile.slots):
            lock=(CTRL_DIR/f'slot-{slot}.lock').open('a')
            try: fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                lock.close()
                continue
            return Lease(owner,slot,lock,self.immutable_image or image_id(),self.cpu_set)
        return None

    def warm_loop(self):
        while True:
            with self.condition:
                if self.closed or self.failure:return
                now=time.monotonic()
                expired=next((h for h,v in self.leases.items() if h not in self.retiring and
                              (now-v.used>IDLE_S or now-v.created>LIFETIME_S)),None)
                if expired:
                    lease=None
                    dispose=False
                elif self.spares and now-self.spares[0].created>30:
                    lease=self.spares.pop(0)
                    dispose=True
                elif (now-self.demand<5 and len(self.spares)<self.profile.spares and
                      len(self.leases)+len(self.spares)<self.profile.slots):
                    lease=self.allocate(None)
                    dispose=False
                else:lease=None
                if not expired and lease is None:
                    self.condition.wait(.25)
                    continue
                if not expired:self.warming+=1
            if expired:
                self.release([expired]);continue
            try:
                if dispose:lease.stop()
                else:
                    with self.active:lease.start()
            except Exception as exc:
                with self.condition:
                    self.failure=exc
                    self.spares.append(lease)
            finally:
                with self.condition:
                    self.warming-=1
                    if not dispose and self.failure is None:self.spares.append(lease)
                    self.condition.notify_all()

    def shutdown(self):
        with self.condition:
            self.closed=True
            self.condition.notify_all()
        if self.warmer:self.warmer.join()
        self.release(list(self.leases))
        for lease in self.spares:lease.stop()
        self.spares.clear()
        if self.host_lock:self.host_lock.close();self.host_lock=None

    def pin(self,expected):
        if not isinstance(expected,str) or expected!=image_id():
            raise ValueError('executor image does not match CPU receipt')
        with self.control:
            if self.leases or self.immutable_image not in (None,expected):
                raise ValueError('cannot change a live executor identity')
            self.immutable_image=expected

    def lookup(self,owners):
        """Resolve an uncertain first reply without creating or restarting anything."""
        self.validate_owners(owners)
        with self.control:
            active={lease.owner:lease.handle for lease in self.leases.values()}
            return [active.get(owner) for owner in owners]

    def validate_owners(self,owners):
        if not isinstance(owners,list) or not 1<=len(owners)<=self.profile.slots or len(set(owners))!=len(owners):
            raise ValueError('invalid reservation wave')
        if not all(isinstance(o,str) and re.fullmatch('[A-Za-z0-9_.-]{1,100}',o) for o in owners):
            raise ValueError('invalid session identity')

    def reserve(self,owners):
        self.validate_owners(owners)
        if not self.profile.spares:
            with self.control:
                now=time.monotonic()
                expired=[h for h,v in self.leases.items() if now-v.used>IDLE_S or now-v.created>LIFETIME_S]
            self.release(expired)
        with self.condition:
            if self.closed or self.failure:raise RuntimeError('executor pool unavailable') from self.failure
            self.prepare()
            values=[]
            for owner in owners:
                lease=next((x for x in self.leases.values() if x.owner==owner),None)
                if lease and lease.handle in self.retiring:
                    values.append(failed('session_lost','interpreter is closing'))
                    continue
                if lease is None:
                    # A last free slot may be mid-start; wait only for that bounded
                    # startup. A demand request never takes an unacknowledged close.
                    if (not self.spares and self.warming and
                        len(self.leases)+self.warming>=self.profile.slots):
                        if not self.condition.wait_for(lambda:self.spares or not self.warming or self.failure,45):
                            raise TimeoutError('standby did not report readiness')
                    if self.closed or self.failure:raise RuntimeError('standby pool unavailable') from self.failure
                    if self.spares:
                        lease=self.spares.pop(0)
                        lease.owner=owner
                        self.opened_warm+=1
                    elif len(self.leases)+self.warming<self.profile.slots:
                        lease=self.allocate(owner)
                    if lease:self.leases[lease.handle]=lease
                values.append(dict(status='ok',handle=lease.handle) if lease else failed('capacity','no free execution slot'))
            self.condition.notify_all()
            return values

    def release(self,handles):
        def finish(handle):
            with self.condition:
                self.condition.wait_for(lambda:handle not in self.retiring)
                lease=self.leases.get(handle)
                if lease is None:return
                self.retiring.add(handle)
            try:
                with lease.serial:lease.stop()
                with self.condition:del self.leases[handle]
            finally:
                with self.condition:
                    self.retiring.remove(handle)
                    self.condition.notify_all()
        unique=list(dict.fromkeys(handles))
        if len(unique)==1:finish(unique[0])
        elif unique:
            with concurrent.futures.ThreadPoolExecutor(max_workers=min(len(unique),self.profile.active)) as pool:
                list(pool.map(finish,unique))
        return True

    def batch(self,jobs):
        if not isinstance(jobs,list) or not 1<=len(jobs)<=self.profile.slots:
            raise ValueError('execution wave exceeds persistent session capacity')
        for job in jobs:
            if (('open_owner' in job)==('handle' in job)
                    or ('handle' in job and not isinstance(job['handle'],str))
                    or ('open_owner' in job and (type(job.get('turn')) is not int or job['turn']!=1))):
                raise ValueError('invalid session address')
        fresh=[job['open_owner'] for job in jobs if 'open_owner' in job]
        openings=dict(zip(fresh,self.reserve(fresh),strict=True)) if fresh else {}
        handles=[job['handle'] if 'handle' in job else openings[job['open_owner']].get('handle') for job in jobs]
        live=[h for h in handles if h is not None]
        if len(set(live))!=len(live):
            raise ValueError('duplicate session in execution wave')
        def run(job,handle):
            if handle is None:
                return openings[job['open_owner']]
            code=job['code']
            if not isinstance(code,str) or len(code.encode())>MAX_JOB_BYTES or type(job['turn']) is not int:
                result=failed('protocol_failure','invalid cell')
            else:
                with self.control: lease=self.leases.get(handle)
                if lease is None: return failed('session_lost','unknown or expired session handle')
                with self.active:result=lease.call(job['turn'],code)
            return dict(result,session_handle=handle) if 'open_owner' in job else result
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(jobs)) as pool:
            return list(pool.map(run,jobs,handles))

POOL=SessionPool()
def execute_batch(requests):
    return POOL.batch(requests)

# Keep the lease even if the caller discarded an unsuccessful copy of its
# trajectory state. A transport retry uses the same handle, turn and code.
_HANDLES={}

def resolve_pending(owners):
    import tir_bridge
    pending=[o for o in owners if o in _HANDLES and _HANDLES[o] is None]
    if pending:
        result=tir_bridge.lookup_sessions(pending)
        for owner,handle in zip(pending,result,strict=True):
            if handle is not None:
                if not isinstance(handle,str) or not re.fullmatch('[a-f0-9]{32}',handle):
                    raise ValueError('invalid executor lookup')
                _HANDLES[owner]=handle

def close_sessions(sessions):
    import tir_bridge
    owners=[s.session_id for s in sessions if s.session_id in _HANDLES]
    resolve_pending(owners)
    handles=[_HANDLES[o] for o in owners if _HANDLES[o] is not None]
    if handles and tir_bridge.release_sessions(handles) is not True:
        raise RuntimeError('executor did not confirm session release')
    for owner in owners:
        del _HANDLES[owner]

def run_batch(items,*,max_workers=DEFAULT_MAX_WORKERS,timeout_s=DEFAULT_TIMEOUT_S):
    import tir_bridge
    if not items: return []
    if len(items)>MAX_LIVE_SESSIONS or timeout_s!=DEFAULT_TIMEOUT_S or not 1<=max_workers<=DEFAULT_MAX_WORKERS:
        raise ValueError('invalid persistent execution wave')
    wire=[None]*len(items)
    try:
        resolve_pending([s.session_id for s,_ in items])
        jobs=[]
        for i,(sess,code) in enumerate(items):
            owner=sess.session_id
            job=dict(turn=len(sess.calls)+1,code=code)
            if owner not in _HANDLES and not sess.calls:
                # The broker mints the actual handle. Until we know it, only
                # allow lookup of the original owner on an uncertain retry.
                job['open_owner']=owner
                _HANDLES[owner]=None
            elif _HANDLES.get(owner) is not None:
                job['handle']=_HANDLES[owner]
            else:
                wire[i]=failed('session_lost','previous interpreter is unavailable')
                continue
            jobs.append((i,job))
        if jobs:
            values=tir_bridge.request_batch([j for _,j in jobs])
            for (i,job),value in zip(jobs,values,strict=True):
                if 'open_owner' in job:
                    owner=job['open_owner']
                    if value.get('status')=='capacity':
                        del _HANDLES[owner]
                    else:
                        handle=value.get('session_handle')
                        if not isinstance(handle,str) or not re.fullmatch('[a-f0-9]{32}',handle):
                            raise ValueError('invalid first-cell handle')
                        _HANDLES[owner]=handle
                wire[i]=value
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
