"""Run one frozen Text-RSI profile from a verified local study bundle."""
import argparse
import os
from pathlib import Path
from layout import ROOT, binding, check_gpu, configure, data_path, read, require, sha


def bind_study(study, config, model_root):
    frozen = read(study / "inputs/FROZEN.json")
    require(sha(study / "inputs/FROZEN.json") == config["frozen_sha256"], "Incorrect profile input freeze")
    for name, expected in config["inputs"].items():
        require(sha(study / "inputs" / name) == expected, "Input changed: " + name)
    require(sha(study / "runtime.json") == config["runtime_sha256"], "Incorrect runtime receipt")
    require(sha(study / "FINAL_ACCEPTANCE.json") == config["formal_source_sha256"], "Incorrect source release")
    for name, expected in config["r0"].items():
        require(sha(study / "r0" / name) == expected, "R0 predecessor changed: " + name)
    import importlib.metadata as md
    spec = read(ROOT / "configs/base.json")
    for dist, version in spec["packages"].items():
        if version is not None:
            require(md.version(dist) == version, "Runtime version differs: " + dist)
    for name, expected in spec["model_files"].items():
        require(sha(model_root / "models/Qwen2.5-Math-1.5B" / name) == expected, "Incorrect base file: " + name)
    return frozen


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--profile", required=True, choices=[x.stem for x in sorted((ROOT/"configs/text").glob("*.json"))])
    p.add_argument("--study", type=Path, required=True)
    p.add_argument("--assets", type=Path, required=True)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--disposition", type=Path)
    p.add_argument("--mode", choices=["smoke","formal"], default="formal")
    p.add_argument("--steps", type=int)
    args = p.parse_args()
    require(args.steps is None or args.mode == "smoke" and args.steps > 0, "Step limit is smoke-only")
    study = data_path(args.study)
    assets = data_path(args.assets)
    os.environ.update(RSI_STUDY=str(study), RSI_PROJECT_ROOT=str(assets), RSI_FORCE_EAGER="0",
                      VLLM_BATCH_INVARIANT="0", VLLM_ENABLE_V1_MULTIPROCESSING="0", VLLM_USE_FLASHINFER_SAMPLER="0")
    configure(args.profile)
    from train import execute
    cfg = read(ROOT / "configs/text" / (args.profile + ".json"))
    frozen = bind_study(study, cfg, assets)
    args.gpu = os.environ.get("CUDA_VISIBLE_DEVICES")
    args.generations = cfg["generations"]
    args.stop_after_r5 = False  # The published three-seed Text runs continue through R15.
    # Include the shipped code in the checkpoint/restore identity.
    frozen = dict(frozen, portable_release_sha256=binding())
    check_gpu(args.gpu, "A100")
    execute(args, frozen)


if __name__ == "__main__":
    main()
