"""Resume the online optimizer from the matching, evaluated Text parent."""
import argparse
import fcntl
import json
import os
from pathlib import Path
from layout import ROOT, binding, check_gpu, configure, data_path, read, require, sha
from train_text import bind_study


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--profile",choices=("online-s1-r6","online-s1","online-s2","online-s3"),required=True)
    for key in ("study","assets","parent","baseline","executor-receipt","out"):
        p.add_argument("--"+key,required=True,type=Path)
    p.add_argument("--r6-run",type=Path,help="Required terminal source run for Seed 1 R7+")
    p.add_argument("--smoke-run",type=Path,help="Completed two-process smoke with the same training identity")
    p.add_argument("--phase",choices=["start","resume","smoke","smoke-resume"],default="start")
    p.add_argument("--reproduced-text-r6",type=Path,help="Use this verified local Text R6 schedule and its same-study R5 parent")
    args=p.parse_args()
    cfg=read(ROOT/"configs/online"/(args.profile+".json"))
    text="dynamic-s"+("1" if args.profile.startswith("online-s1") else args.profile[-1])
    study=data_path(args.study); assets=data_path(args.assets); out=data_path(args.out)
    uuid=os.environ.get("CUDA_VISIBLE_DEVICES")
    lifecycle="smoke" if args.phase.startswith("smoke") else "formal"
    cfgtext=read(ROOT/"configs/text"/(text+".json"))
    os.environ.update(RSI_STUDY=str(study),RSI_PROJECT_ROOT=str(assets),RSI_R5_PARENT=str(args.parent.resolve()),
                      RSI_R5_MANIFEST=cfg["historical_r5_manifest"], RSI_FORCE_EAGER="0",
                      VLLM_BATCH_INVARIANT="0",VLLM_ENABLE_V1_MULTIPROCESSING="0",VLLM_USE_FLASHINFER_SAMPLER="0",
                      RSI_LAST_GENERATION=str(cfg["last_generation"]))
    configure(text,args.profile)
    frozen=bind_study(study,cfgtext,assets)
    from rsi_common import digest, write
    if args.reproduced_text_r6:
        from parent_binding import verify_text
        s5=verify_text(study,args.parent,frozen)
        s6=verify_text(study,args.reproduced_text_r6,frozen)
        require((s5["generation"],s6["generation"])==(5,6),"A locally verified R5 and R6 Text pair is required")
        os.environ["RSI_R5_MANIFEST"]=sha(args.parent/"SHA256.json")
        os.environ["RSI_R6_FAMILIES"]=digest([{k:r[k] for k in ("family","role","actual_role")} for r in s6["course"]])
    from online_state import permanent_r5
    from online_train import execute
    import tir_bridge
    from stage1_gate import R5_MANIFEST
    cp, prior=permanent_r5()
    baseline=read(args.baseline)
    require(baseline["r5_manifest_sha256"]==R5_MANIFEST,"Wrong baseline parent")
    from rsi_common import jsonl
    ids={r["id"] for r in jsonl(study/"inputs/audit_prompts.jsonl.gz")}
    require(len(ids)==5292 and set(baseline["arms"])=={"text","tir"},"Wrong baseline scope")
    for arm, scores in baseline["arms"].items():
        require(set(scores)==ids and all(v in [0,1,None] for v in scores.values())
                and sum(v is None for v in scores.values())<=5, "Incomplete R5 "+arm+" baseline")
    require(len(baseline.get("receipts",[]))==2 and all(len(x)==64 for x in baseline["receipts"]), "Require the two physical R5 arm receipts")
    base_pin=sha(args.baseline)
    baseline=dict(baseline,complete_sha256=base_pin)
    cpu=sha(args.executor_receipt)
    identity=dict(mode=lifecycle,profile=args.profile,commit=cfg["release"],release_sha256=binding(),
                  stage1_cpu_sha256=cpu,r5_manifest_sha256=R5_MANIFEST,baseline_sha256=base_pin,
                  input_freeze=cfgtext["frozen_sha256"])
    if args.profile=="online-s1":
        require(args.r6_run and args.r6_run.is_dir(),"Seed 1 R7+ requires its R6 terminal transaction")
        os.environ["RSI_R6_RUN"]=str(args.r6_run.resolve())
        from r6_parent import checked_parent
        summary=sha(args.r6_run/"generations/R06.json")
        anchor,_,_=checked_parent(None,None,summary)
        identity["r6_parent"]=anchor
    elif args.r6_run:
        raise ValueError("This branch begins at the seed-matched R5 checkpoint")
    if lifecycle=="formal":
        require(args.smoke_run is not None,"Provide the committed two-process smoke for formal admission")
        smoke=args.smoke_run
        proof=smoke/"GPU-QUALIFIED.json"
        require(proof.is_file() and not (smoke/"HOLD.json").exists(),"Smoke qualification missing or paused")
        smoke_id=read(smoke/"RUN.json")
        require(smoke_id==dict(identity,mode="smoke"),"Smoke and formal identities differ")
        from online_train import qualify_committed_smoke
        qualify_committed_smoke(smoke,smoke_id,baseline)
        identity["gpu_qualified_sha256"]=sha(proof)
    check_gpu(uuid,"A100")
    if hasattr(tir_bridge, "verify_executor"):
        tir_bridge.verify_executor(cpu)
    else:
        from uuid import uuid4
        hello=tir_bridge.exchange({"op":"hello","id":uuid4().hex})
        require(hello.get("cpu_sha256")==cpu, "Unverified R6 CPU executor")
    out.mkdir(parents=True,exist_ok=True)
    with (out/".writer.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        manifest=out/"RUN.json"
        if manifest.exists():
            require(read(manifest)==identity,"Run or parent identity changed")
        else:
            require(args.phase in ("start","smoke"),"Cannot resume a missing run")
            write(manifest,identity)
        execute(out,identity,baseline,frozen,"smoke-first" if args.phase=="smoke" else args.phase)


if __name__=="__main__":
    main()
