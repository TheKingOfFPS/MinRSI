"""Immutable compressed JSONL, one bounded rollout at a time. Reuse the frozen reader."""
import gzip
import json
import os
from pathlib import Path
import tempfile


def write_traces(path,rows):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as f:
        tmp=Path(f.name)
        try:
            with gzip.GzipFile(filename='',fileobj=f,mode='wb',compresslevel=6,mtime=0) as z:
                for row in rows:
                    z.write(json.dumps(row,ensure_ascii=False,allow_nan=False,separators=(',',':')).encode()+b'\n')
            f.flush();os.fsync(f.fileno())
            tmp.replace(path)
        finally:tmp.unlink(missing_ok=True)
