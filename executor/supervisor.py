"""Trusted PID 1 owns four bounded cell turns in one persistent interpreter."""
import ctypes
import json
import os
from pathlib import Path
import selectors
import signal
import struct
import subprocess
import sys
import time

CAP=8192
IDLE=120
LIFETIME=480
libc=ctypes.CDLL(None,use_errno=True)
libc.ptrace.restype=ctypes.c_long
gates=json.loads(Path('/opt/tir/gates.json').read_text())

def trace(operation,pid,addr=0,data=0):
    ctypes.set_errno(0)
    value=libc.ptrace(operation,pid,ctypes.c_void_p(addr),ctypes.c_void_p(data))
    if value==-1 and ctypes.get_errno():
        raise OSError(ctypes.get_errno(),'trace supervision failed')
    return value

def fail(status,why):
    return dict(status=status,error=why,output='',output_truncated=False)

def cell_time():
    stats=dict(line.split() for line in Path('/sys/fs/cgroup/cpu.stat').read_text().splitlines())
    return int(stats['usage_usec']) / 1e6

def read_visible(data,limit):
    value=data.decode('utf-8','replace').rstrip('\n')
    return (value[:limit].rstrip()+'\n... [truncated]',True) if len(value)>limit else (value,False)

class Capsule:
    def __init__(self):
        if libc.prctl(4,0,0,0,0):
            raise RuntimeError('supervisor could not become non-dumpable')
        self.events=os.pipe2(os.O_NONBLOCK|os.O_CLOEXEC)
        signal.signal(signal.SIGCHLD,lambda *_:None)
        signal.set_wakeup_fd(self.events[1])
        self.proc=subprocess.Popen(['/opt/tir/session'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,bufsize=0,close_fds=True,env=dict(os.environ,PYTHONUNBUFFERED='1'))
        self.pid=self.proc.pid
        self.stack=None
        self.cpu=0.0
        self.cg_cpu=0.0
        for f in (self.proc.stdin,self.proc.stdout,self.proc.stderr):
            os.set_blocking(f.fileno(),False)
        self.alive=True
        self.spent=False

    def collect(self,code):
        start=time.monotonic()
        out,err=bytearray(),bytearray()
        payload=None if code is None else struct.pack('>I',len(code))+code
        if payload is not None:
            trace(7,self.pid)  # PTRACE_CONT on our own kernel-stopped child
        def drain(fd,buf):
            while True:
                try:
                    chunk=os.read(fd,min(4096,CAP+1-len(buf)))
                except BlockingIOError:
                    return
                if not chunk: return
                buf.extend(chunk)
                if len(buf)>CAP: raise OverflowError
        deadline=start+(5 if code is None else 4)
        done=0
        with selectors.DefaultSelector() as poll:
            poll.register(self.events[0],selectors.EVENT_READ,'event')
            poll.register(self.proc.stdout,selectors.EVENT_READ,'out')
            poll.register(self.proc.stderr,selectors.EVENT_READ,'err')
            if payload:
                poll.register(self.proc.stdin,selectors.EVENT_WRITE,'input')
            while True:
                left=deadline-time.monotonic()
                if left<=0:
                    self.spent=True
                    return fail('resource_limit' if code is not None else 'startup_failure','wall_timeout')
                try:
                    for key,_ in poll.select(left):
                        if key.data=='event':
                            os.read(key.fd,4096)
                        elif key.data=='input':
                            done+=os.write(key.fd,payload[done:done+4096])
                            if done==len(payload):
                                poll.unregister(key.fd)
                        else:
                            drain(key.fd,out if key.data=='out' else err)
                    pid,state,usage=os.wait4(self.pid,os.WNOHANG|os.WUNTRACED)
                    if not pid:
                        continue
                    if not os.WIFSTOPPED(state):
                        self.alive=False
                        self.spent=True
                        return fail('infrastructure_failure','interpreter_exit_without_verified_boundary')
                    if os.WSTOPSIG(state)!=signal.SIGTRAP:
                        self.spent=True
                        return fail('protocol_failure','unexpected_interpreter_stop')
                    regs=(ctypes.c_ulonglong*27)()
                    sig=(ctypes.c_int*32)()
                    trace(12,pid,0,ctypes.addressof(regs))
                    trace(0x4202,pid,0,ctypes.addressof(sig))
                    address=regs[16]
                    frame=(regs[19],trace(2,pid,regs[19]) & ((1<<64)-1))
                    kind=gates.get(str(address))
                    if (sig[2] not in (1,128) or (code is None and kind!='ready')
                        or (code is not None and (frame!=self.stack or kind not in ('ok','error') or done!=len(payload)))):
                        self.spent=True
                        return fail('protocol_failure','unverified_dispatch_boundary')
                    self.stack=frame
                    drain(self.proc.stdout.fileno(),out)
                    drain(self.proc.stderr.fileno(),err)
                    if code is None:
                        return dict(status='ready')
                    if kind=='ok':
                        text,truncated=read_visible(out,300)
                        result=dict(status='ok',output=text if text.strip() else '(no output)',error='',output_truncated=truncated)
                    else:
                        lines=err.splitlines()
                        if not lines:
                            self.spent=True
                            return fail('protocol_failure','exception_without_diagnostic')
                        text,truncated=read_visible(lines[-1],240)
                        result=dict(status='model_error',output=text,error=text,output_truncated=truncated)
                    cpu=usage.ru_utime+usage.ru_stime
                    result.update(stdout_bytes=len(out),stderr_bytes=len(err),cpu_seconds=max(0,cpu-self.cpu),
                                  peak_rss_kib=usage.ru_maxrss)
                    self.cpu=cpu
                    return result
                except OverflowError:
                    self.spent=True
                    return fail('resource_limit' if code is not None else 'startup_failure','output_limit')

    def close(self):
        if self.alive:
            try:
                os.kill(self.pid,signal.SIGKILL)
                _,state,usage=os.wait4(self.pid,0)
                self.last_usage=usage
                self.proc.returncode=os.waitstatus_to_exitcode(state)
            except (ChildProcessError,ProcessLookupError):
                pass
        self.alive=False

def publish(value):
    raw=json.dumps(value,ensure_ascii=True).encode()
    if len(raw)>12287: raise ValueError('supervisor reply bound')
    sys.stdout.buffer.write(raw+b'\n')
    sys.stdout.buffer.flush()

def main():
    deadline=time.monotonic()+LIFETIME
    session=Capsule()
    try:
        boot=session.collect(None)
        if boot.get('status')=='ready':boot['claim_protocol']=1
        publish(boot)
        if boot.get('status')!='ready': return
        for turn in range(1,5):
            signal.alarm(max(1,min(IDLE,int(deadline-time.monotonic()))))
            request=sys.stdin.buffer.readline(65537)
            if not request or time.monotonic()>=deadline: return
            if len(request)>65536: return
            cmd=json.loads(request)
            if turn==1 and cmd=={'claim':True}:
                deadline=time.monotonic()+LIFETIME
                publish({'status':'claimed'})
                signal.alarm(max(1,min(IDLE,int(deadline-time.monotonic()))))
                request=sys.stdin.buffer.readline(65537)
                if not request or len(request)>65536 or time.monotonic()>=deadline:return
                cmd=json.loads(request)
            code=cmd['code'].encode()
            if cmd.get('turn')!=turn or len(code)>15000: return
            signal.alarm(max(1,min(8,int(deadline-time.monotonic()))))
            start=time.monotonic()
            result=session.collect(code)
            if session.spent:
                session.close()
                if hasattr(session,'last_usage'):
                    u=session.last_usage
                    result.update(cpu_seconds=max(0,u.ru_utime+u.ru_stime-session.cpu),peak_rss_kib=u.ru_maxrss)
            now=cell_time()
            result.update(elapsed_ms=int((time.monotonic()-start)*1000),
                          container_cpu_seconds=max(0,now-session.cg_cpu),
                          container_memory_peak_bytes=int(Path('/sys/fs/cgroup/memory.peak').read_text()),
                          session_terminal=session.spent or turn==4)
            session.cg_cpu=now
            publish(result)
            if session.spent: return
    finally:
        session.close()

def serve():
    # Namespace PID 1 must explicitly handle its hard watchdog signal.
    signal.signal(signal.SIGALRM,lambda *_:os._exit(125))
    signal.alarm(8)
    try: main()
    except Exception:
        publish(fail('infrastructure_failure','supervisor_failed'))

if __name__=='__main__':
    serve()
