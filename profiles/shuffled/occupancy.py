"""One GPU reservation interval per process attempt and generation; open spans survive a crash."""
import time
import uuid
from rsi_common import write


class Occupancy:
    def __init__(self, out, gpu):
        self.root = out/"cost"
        self.attempt = uuid.uuid4().hex
        self.gpu = gpu
        self.path = None

    def begin(self, generation):
        self.end("generation_boundary")
        self.start = time.monotonic()
        self.record = dict(attempt=self.attempt,generation=generation,uuid=self.gpu,start_unix=time.time())
        self.path = self.root/f"{self.attempt}-R{generation:02}.json"
        write(self.path,self.record)

    def end(self, reason):
        if self.path:
            write(self.path,dict(self.record,seconds=time.monotonic()-self.start,end_unix=time.time(),reason=reason))
            self.path = None

    def __enter__(self):
        return self

    def __exit__(self, kind, error, trace):
        self.end("exception" if kind else "process_exit")

