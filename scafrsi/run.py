"""Run M0 through M22 on operator-supplied family, panel and reference inputs."""
import argparse
import os
from pathlib import Path
import json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study", required=True, type=Path)
    p.add_argument("--base", required=True, type=Path)
    p.add_argument("--seed", required=True, type=int, choices=(20261106,1729043957,1924270601))
    args = p.parse_args()
    study=args.study.resolve()
    if study.is_relative_to(Path(__file__).resolve().parents[1]):
        p.error("Use a study directory outside the checkout")
    os.environ.update(SCAF_STUDY=str(study), SCAF_BASE=str(args.base.resolve()),
                      SCAF_SEED=str(args.seed), CUBLAS_WORKSPACE_CONFIG=":4096:8",
                      VLLM_BATCH_INVARIANT="1", VLLM_ENABLE_V1_MULTIPROCESSING="0",
                      TOKENIZERS_PARALLELISM="false", HF_HUB_OFFLINE="1")
    from greedy_core import INPUTS, read, sha, load_guard, protocol
    import cycle
    load_guard()
    binding = {"seed":args.seed,"protocol":protocol()["sha256"],
               "inputs":{p.name:sha(p) for p in sorted(INPUTS.iterdir()) if p.is_file()},
               "guard":sha(study/"datasets/processed/clean_v02/FROZEN.json")}
    marker=study/"scaf-binding.json"
    if marker.exists():
        if read(marker)!=binding:raise ValueError("Study identity differs on resume")
    else:
        if (study/"rounds").exists():raise ValueError("Unbound previous run")
        with marker.open("x") as f:json.dump(binding,f,sort_keys=True)
    cycle.main()


if __name__=="__main__":
    main()
