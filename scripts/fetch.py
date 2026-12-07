"""Acquire published, immutable resources only when explicitly invoked."""
import argparse
import csv
import os
from pathlib import Path
import shutil
import tempfile
from layout import ROOT, data_path, read, require, sha


def adapter_entry(checkpoint):
    release = read(ROOT / "configs/paper_models.json")
    with (ROOT / release["integrity_registry"]).open(newline="") as stream:
        for row in csv.DictReader(stream):
            if checkpoint and row["hub_subfolder"] == checkpoint:
                return {
                    "repo": release["repo"],
                    "revision": release["revision"],
                    "subfolder": checkpoint,
                    "files": {
                        "adapter_model.safetensors": row["adapter_sha256"],
                        "adapter_config.json": row["portable_config_sha256"],
                    },
                }
    raise ValueError("Choose a released hub_subfolder from manifests/checkpoints.csv")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("kind", choices=["numina","base","adapter"])
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--checkpoint", help="Registered hub_subfolder for a released adapter")
    args = p.parse_args()
    out = data_path(args.out)
    if args.kind == "adapter":
        entry = adapter_entry(args.checkpoint)
    elif args.kind == "base":
        entry = read(ROOT / "configs/public_models.json")["base"]
    else:
        entry = read(ROOT / "configs/numina.json")
    from huggingface_hub import hf_hub_download
    for name, expected in entry["files"].items():
        require(not Path(name).is_absolute() and ".." not in Path(name).parts, "Invalid artifact path")
        dest = out/name
        if dest.exists():
            require(sha(dest)==expected, "Existing file differs: "+name)
            continue
        src = Path(hf_hub_download(
            repo_id=entry["repo"], revision=entry.get("revision", "main"),
            repo_type=entry.get("repo_type", "model"), filename=name,
            subfolder=entry.get("subfolder"),
        ))
        require(sha(src)==expected, "Model file mismatch: "+name)
        dest.parent.mkdir(parents=True,exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=dest.parent) as f, src.open("rb") as raw:
            shutil.copyfileobj(raw,f)
            f.flush()
            try:
                os.link(f.name, dest)
            except FileExistsError:
                require(sha(dest) == expected, "Concurrent file differs: " + name)


if __name__=="__main__":
    main()
