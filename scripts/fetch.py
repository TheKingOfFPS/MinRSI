"""Acquire published, immutable resources only when explicitly invoked."""
import argparse
import os
from pathlib import Path
import shutil
import tempfile
from layout import ROOT, data_path, read, require, sha


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("kind", choices=["numina","base","adapter"])
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--checkpoint", help="Paper checkpoint key for future releases")
    args = p.parse_args()
    out = data_path(args.out)
    if args.kind == "adapter":
        published = read(ROOT / "configs/paper_models.json").get("published", {})
        require(args.checkpoint in published, "Paper adapter publication pending. Use a verified local checkpoint.")
    from huggingface_hub import hf_hub_download
    entry = read(ROOT/"configs/public_models.json")["base"] if args.kind in ("base","numina") else published[args.checkpoint]
    if args.kind=="numina":
        entry=read(ROOT/"configs/numina.json")
    for name, expected in entry["files"].items():
        require(not Path(name).is_absolute() and ".." not in Path(name).parts, "Invalid artifact path")
        dest = out/name
        if dest.exists():
            require(sha(dest)==expected, "Existing file differs: "+name)
            continue
        src = Path(hf_hub_download(repo_id=entry["repo"],revision=entry.get("revision","main"),repo_type=entry.get("repo_type","model"),filename=name))
        require(sha(src)==expected, "Model file mismatch: "+name)
        dest.parent.mkdir(parents=True,exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=dest.parent) as f, src.open("rb") as raw:
            shutil.copyfileobj(raw,f)
            f.flush()
            os.link(f.name,dest)


if __name__=="__main__":
    main()
