"""This process emits only ordinary program stdout and stderr."""
import ast
import contextlib
import ctypes
import errno
import io
import json
import os
import platform
import random
import sys


class Forward(io.TextIOBase):
    """Mirror Python writes to an OS pipe, tracking only bounded metadata."""
    def __init__(self, destination):
        self.destination = destination
        self.has_text = False
        self.count = 0

    def write(self, text):
        # Enforce a per-block bound before creating any large encoded copy.
        # PID 1 separately limits the actual OS stream, including native writes.
        if len(text) > 8192:
            self.destination.write(text[:8192] + "!")
            self.destination.flush()
            raise OverflowError("output exceeds byte limit")
        self.count += len(text.encode("utf-8", "replace"))
        self.has_text |= bool(text.strip())
        self.destination.write(text)
        self.destination.flush()
        if self.count > 8192:
            raise OverflowError("output exceeds byte limit")
        return len(text)

    def flush(self):
        return self.destination.flush()

    def fileno(self):
        return self.destination.fileno()

    @property
    def buffer(self):
        return self.destination.buffer


def restrict():
    # Stack a deny filter over Docker's default ALLOWLIST. Fail closed on a
    # different syscall ABI. Only the trusted supervisor can create children.
    if platform.machine() != "x86_64":
        raise RuntimeError("unsupported syscall ABI")
    class Filter(ctypes.Structure):
        _fields_ = [("code",ctypes.c_ushort),("jt",ctypes.c_ubyte),
                    ("jf",ctypes.c_ubyte),("k",ctypes.c_uint32)]
    class Program(ctypes.Structure):
        _fields_ = [("len",ctypes.c_ushort),("filter",ctypes.POINTER(Filter))]
    deny = 0x50000 | errno.EPERM
    ops = [Filter(0x20,0,0,4),Filter(0x15,1,0,0xc000003e),Filter(0x06,0,0,0x80000000),
           Filter(0x20,0,0,0),Filter(0x35,0,1,0x40000000),Filter(0x06,0,0,deny)]
    # Process/thread creation, exec, socket and IPC, signalling, accessing
    # another process, session/group changes and modifying namespace layout.
    blocked = (41,53,56,57,58,59,62,101,109,112,155,161,165,166,200,234,
               129,272,297,298,304,308,310,311,313,319,320,321,322,323,424,425,
               426,427,428,429,430,431,432,433,434,435,438,440,442)
    for nr in blocked:
        ops.extend([Filter(0x15,0,1,nr),Filter(0x06,0,0,deny)])
    # Prevent file writes (including procfs memory handles) and fixed mappings
    # over the non-PIE supervisor-visible dispatch site at addresses below 16 MiB.
    # These rules are additional to the read-only root and OCI device controls.
    for nr,arg,mask in ((2,1,3|64|512|1024),(257,2,3|64|512|1024),(25,3,2)):
        ops.extend([Filter(0x15,0,4,nr),Filter(0x20,0,0,16+8*arg),
                    Filter(0x45,0,1,mask),Filter(0x06,0,0,deny),Filter(0x20,0,0,0)])
    for nr in (85,437,30,67):
        ops.extend([Filter(0x15,0,1,nr),Filter(0x06,0,0,deny)])
    for nr in (10,11,25,28,329):
        ops.extend([Filter(0x15,0,6,nr),Filter(0x20,0,0,20),Filter(0x15,0,3,0),
                    Filter(0x20,0,0,16),Filter(0x35,1,0,0x01000000),
                    Filter(0x06,0,0,deny),Filter(0x20,0,0,0)])
    ops.extend([Filter(0x15,0,8,9),Filter(0x20,0,0,40),Filter(0x45,0,5,0x10),
                Filter(0x20,0,0,20),Filter(0x15,0,3,0),Filter(0x20,0,0,16),
                Filter(0x35,1,0,0x01000000),Filter(0x06,0,0,deny),Filter(0x20,0,0,0)])
    ops.append(Filter(0x06,0,0,0x7fff0000))
    array = (Filter*len(ops))(*ops)
    program = Program(len(ops),array)
    libc = ctypes.CDLL(None,use_errno=True)
    if libc.prctl(38,1,0,0,0) or libc.prctl(22,2,ctypes.byref(program),0,0):
        raise OSError(ctypes.get_errno(),"seccomp installation failed")

def run(code, ns):
    out = Forward(sys.stdout)
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(Forward(sys.stderr)):
        tree = ast.parse(code, mode="exec")
        last = tree.body.pop() if tree.body and isinstance(tree.body[-1],ast.Expr) else None
        exec(compile(tree, "<model>", "exec"), ns)
        if last is not None:
            value = eval(compile(ast.Expression(last.value), "<model>", "eval"), ns)
            if value is not None and not out.has_text:
                print(repr(value))


# Globals belong exclusively to this rollout and survive normal exceptions.
namespace = {"__name__": "__main__"}

def activate():
    sys.stdout.reconfigure(write_through=True)
    sys.stderr.reconfigure(write_through=True)
    random.seed(0)
    restrict()

def evaluate(source):
    run(source, namespace)

def report_error(exc):
    detail=str(exc)[:240].strip().splitlines()
    first=type(exc).__name__ + (": " + detail[0] if detail else "")
    os.write(2, b"\n" + first[:240].encode("utf-8","replace") + b"\n")
