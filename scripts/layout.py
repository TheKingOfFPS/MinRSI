"""Resolve the portable package and the selected, sealed module overlay."""
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(Path(path).read_bytes())


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def configure(profile="dynamic-s1", online=None):
    dirs = []
    if online:
        dirs.append(ROOT / "profiles" / online)
    dirs += [ROOT / "profiles" / profile, ROOT / "src/online", ROOT / "src/text",
             ROOT / "src/scoring", ROOT / "src/formal", ROOT / "src/data", ROOT / "src/analysis"]
    sys.path[:0] = [str(p) for p in dirs if p.is_dir()]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def data_path(path):
    value = Path(path).expanduser().resolve()
    require(not value.is_relative_to(ROOT), "Choose a data/run directory outside the source checkout")
    return value


def check_gpu(uuid, kind):
    import atexit
    import fcntl
    import re
    import subprocess
    import tempfile
    require(re.fullmatch(r"GPU-[0-9a-fA-F-]{36}", uuid or "") is not None, "Invalid physical UUID")
    directory=Path(tempfile.gettempdir())/("minimalist-rsi-lease-"+str(os.getuid()))
    directory.mkdir(mode=0o700,exist_ok=True)
    st=directory.lstat()
    require(directory.is_dir() and not directory.is_symlink() and st.st_uid==os.getuid() and st.st_mode&0o077==0,
            "Unsafe GPU lease directory")
    fd=os.open(directory/uuid,os.O_CREAT|os.O_RDWR|os.O_NOFOLLOW|os.O_CLOEXEC,0o600)
    try:
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BaseException:
        os.close(fd)
        raise
    atexit.register(os.close,fd)
    require(uuid and uuid.startswith("GPU-") and os.environ.get("CUDA_VISIBLE_DEVICES") == uuid,
            "Set CUDA_VISIBLE_DEVICES to the assigned physical UUID")
    query = ["nvidia-smi", "-i", uuid, "--format=csv,noheader,nounits",
             "--query-gpu=uuid,name,memory.used"]
    gpu, name, used = subprocess.check_output(query, text=True).strip().split(", ")
    require(gpu == uuid and kind in name and int(used) < 100, "Incorrect hardware or occupied GPU")
    apps = subprocess.check_output(["nvidia-smi", "-i", uuid, "--query-compute-apps=pid",
                                    "--format=csv,noheader"], text=True)
    require(not apps.strip(), "The selected GPU has an active compute process")


def binding():
    lock = ROOT / "SHA256SUMS"
    for line in lock.read_text().splitlines():
        digest, name = line.split("  ", 1)
        path = (ROOT / name).resolve()
        require(path.is_relative_to(ROOT) and sha(path) == digest, "Source binding changed: " + name)
    return sha(lock)
