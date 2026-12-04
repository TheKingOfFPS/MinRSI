"""Check distributable file scope, source integrity, relative links and optional local Git history."""
import argparse
import csv
import gzip
import hashlib
import io
from pathlib import Path
import re
import subprocess
from urllib.parse import urlsplit
from layout import ROOT


def patterns():
    return {
        "personal absolute path":rb"(?:/ho"+rb"me/[^/\s)]+/|/ro"+rb"ot/|/m"+rb"nt/[A-Za-z]/|[A-Za-z]:[\\\\/]Users[\\\\/])",
        "private key header":rb"-----BEGIN (?:OPENSSH |RSA |EC |DSA |ENCRYPTED )?PRIVATE KEY-----",
        "credential literal":rb"(?:gh[pousr]_[a-zA-Z0-9]{28,}|github_pat_[A-Za-z0-9_]{25,}|(?:AKIA|ASIA)[A-Z0-9]{16}|sk-(?:proj-)?[A-Za-z0-9_-]{27,}|hf_[A-Za-z0-9]{24,})",
        "literal credential assignment":rb"(?i)\b(?:api[_-]?key|access[_-]?token|password|secret[_-]?key)\s*[:=]\s*[\x22\x27][^\x22\x27\r\n]{5,}[\x22\x27]",
        "personal email":rb"\b[A-Za-z0-9][A-Za-z0-9._+-]*@[A-Za-z0-9-]+\.[A-Za-z]{2,}\b",
        "hardware assignment":rb"GPU-[a-f0-9]{8}(?:-[a-f0-9]{4}){3}-[a-f0-9]{12}",
        "training row or family identifier":rb"(?:numina:train-\d{5}-of-\d{5}\.parquet:\d+|pf_v02_[a-f0-9]{14,})",
        "excluded project":rb"(?:brain[ _-]" + rb"atlas|transplant[ _-]host|paper2[_/-]|rsi[_-]9[bB]|sft[_-]rsi|shallow[_-]rollback)",
        "internal agent workspace":rb"(?:/\.cod"+rb"ex/|/\.gem"+rb"ini/|/\.ss"+rb"h/|sshpa"+rb"ss\s+-p\s+)",
    }


def validate_file(name,blob):
    roots={"scafrsi","results","figures","configs","docs","executor","manifests","profiles","provenance","requirements","scripts","src","tests"}
    top={"README.md","CITATION.cff","LICENSE_PENDING.md",".gitignore",".gitattributes","SHA256SUMS"}
    if ("/" not in name and name not in top) or ("/" in name and name.split("/",1)[0] not in roots):
        raise ValueError("Outside the release inventory: "+name)
    if not re.fullmatch(r"[A-Za-z0-9./_+-]+",name) or ".." in Path(name).parts:
        raise ValueError("Invalid release path: "+name)
    allowed={".py",".c",".md",".csv",".gz",".json",".txt",".lock",".cff"}
    if Path(name).suffix not in allowed and Path(name).name not in {"Dockerfile",".gitignore",".gitattributes","SHA256SUMS"}:
        raise ValueError("Unregistered file type: "+name)
    if name.endswith(".gz"):
        if not name.startswith("manifests/") or not name.endswith(".csv.gz"):
            raise ValueError("Unexpected compressed asset: "+name)
        blob=gzip.decompress(blob)
    if len(blob)>30_000_000 or b"\x00" in blob:
        raise ValueError("Unexpected binary or oversized asset: "+name)
    content=blob.decode("utf-8-sig")
    private_address = r"(?<![\w.])(?:10\.\d{1,3}|192\.168|172\.(?:1[6-9]|2\d|3[01]))\.\d{1,3}\.\d{1,3}(?![\w.])"
    for line in content.splitlines():
        if re.search(private_address,line) and not (name.endswith(".lock") and re.fullmatch(r"[A-Za-z0-9_.-]+==[A-Za-z0-9._+-]+",line)):
            raise ValueError("Private network address in "+name)
    public_hosts={"huggingface.co","raw.githubusercontent.com","github.com","arxiv.org"}
    for url in re.findall(r"https?://[^\s\"'<>\x60)\\]+",content):
        parsed=urlsplit(url)
        if parsed.username or parsed.password or parsed.hostname not in public_hosts:
            raise ValueError("Unregistered endpoint in "+name)
    for kind,pattern in patterns().items():
        # Sensitive matches are identified by category and filename only.
        if re.search(pattern,blob,re.I):
            raise ValueError(kind+" in "+name)
    if name.endswith(".py"):compile(blob,name,"exec")
    if name.endswith(".gz"):
        fields=next(csv.reader(io.StringIO(blob.decode())))
        if set(fields)&{"problem","solution","answer","generation","completion","conversation","family","code","output","messages","training_id"}:
            raise ValueError("Content-bearing public manifest: "+name)


def scoped_files():
    for path in sorted(ROOT.rglob("*")):
        rel=path.relative_to(ROOT)
        if any(p in {".git",".venv","__pycache__",".ruff_cache",".pytest_cache"} for p in rel.parts):continue
        if path.is_symlink():raise ValueError("Unexpected symbolic link: "+str(rel))
        if path.is_file():yield rel.as_posix(),path


def git(*args):
    return subprocess.check_output(["git","-C",str(ROOT),*args])


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--history",action="store_true");a=p.parse_args()
    paths=dict(scoped_files())
    for name,path in paths.items():
        validate_file(name,path.read_bytes())
        if name.endswith(".md"):
            for target in re.findall(r"\[[^\]\n]+\]\(([^)\s]+)\)",path.read_text()):
                if "://" in target or target.startswith("#"):continue
                t=(path.parent/target.split("#")[0]).resolve()
                if not t.is_relative_to(ROOT) or not t.exists():raise ValueError("Broken local link: "+name+" -> "+target)
    lock=ROOT/"SHA256SUMS"
    entries={}
    for line in lock.read_text().splitlines():
        h,name=line.split("  ",1)
        if name in entries:raise ValueError("Repeated checksum entry")
        entries[name]=h
    if entries.keys()!=paths.keys()-{"SHA256SUMS"}:raise ValueError("Checksum inventory differs from the directory")
    for name,h in entries.items():
        if hashlib.sha256(paths[name].read_bytes()).hexdigest()!=h:raise ValueError("Hash mismatch: "+name)
    if a.history:
        first=git("rev-list","--max-parents=0","--all").splitlines()
        if len(first)!=1:raise ValueError("Unexpected number of local roots")
        seen=set()
        for commit in git("rev-list","--all").decode().splitlines():
            for line in git("ls-tree","-rz",commit).split(b"\0"):
                if not line:continue
                desc,n=line.split(b"\t",1);mode,kind,blob=desc.split();n=n.decode()
                if mode not in (b"100644",b"100755") or kind!=b"blob":raise ValueError("Unexpected Git file mode")
                if (n,blob) not in seen:
                    validate_file(n,git("cat-file","blob",blob));seen.add((n,blob))
        if set(git("ls-files","-z").decode().split("\0")[:-1])!=paths.keys():raise ValueError("Git/disk scope mismatch")
    print(f"Verified {len(paths)} local files, {len(entries)} SHA-256 entries"+(" and reachable Git trees" if a.history else ""))


if __name__=="__main__":main()
