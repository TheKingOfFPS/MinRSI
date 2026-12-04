"""Stage verified input files in a fresh experiment directory. Inputs are never edited."""
import argparse
import os
from pathlib import Path
import shutil
import tempfile
from layout import ROOT, data_path, read, require, sha


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--profile", required=True, choices=sorted(p.stem for p in (ROOT/"configs/text").glob("*.json")))
    p.add_argument("--source", type=Path, required=True, help="Authorized profile-specific data and metadata bundle")
    p.add_argument("--shared", type=Path, help="Shared M0 input/R0 bundle")
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    config = read(ROOT / "configs/text" / (args.profile + ".json"))
    out = data_path(args.out)
    require(not out.exists(), "Choose a fresh study directory")
    files = {"inputs/" + k: v for k, v in config["inputs"].items()}
    files.update({"r0/" + k: v for k, v in config["r0"].items()})
    files.update({"inputs/FROZEN.json":config["frozen_sha256"], "FINAL_ACCEPTANCE.json":config["formal_source_sha256"],
                  "runtime.json":config["runtime_sha256"], "protocol.json":config["protocol_sha256"]})
    for name in ("PANEL", "PROTOCOL"):
        files["entropy/"+name+".json"] = (read(ROOT/"configs/entropy.json")["panel_sha256"] if name=="PANEL" else sha(ROOT/"configs/entropy.json"))
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as temporary:
        staged = Path(temporary)/"study"
        for name, required_hash in files.items():
            candidates = [root / name for root in [args.source, args.shared] if root]
            if name=="entropy/PROTOCOL.json":
                candidates.append(ROOT/"configs/entropy.json")
            src = next((f for f in candidates if f.is_file() and sha(f)==required_hash), None)
            require(src is not None, "Missing verified artifact: " + name)
            dest = staged/name
            dest.parent.mkdir(exist_ok=True,parents=True)
            shutil.copyfile(src,dest)
        os.rename(staged, out)


if __name__=="__main__":
    main()
