"""A100 Unified Audit, fixed probes and physical-parent zero-shot evaluation."""
import argparse
import csv
import fcntl
import os
from pathlib import Path
import time
from layout import ROOT,binding,check_gpu,configure,data_path,read,require,sha


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("study","assets","out"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--checkpoint",type=Path,help="Permanent checkpoint including progress.json and its SHA256.json")
    p.add_argument("--reproduced-text",action="store_true",help="Verify a local formal Text checkpoint from this release")
    p.add_argument("--seed",type=int,choices=[1,2,3],default=1)
    p.add_argument("--mode",choices=["native","zero-shot","online-off","online-on"],required=True)
    p.add_argument("--suite",choices=["unified","panel","passk"],default="unified")
    p.add_argument("--parents",type=Path,help="Committed native archive; required for zero-shot")
    p.add_argument("--executor-receipt",type=Path)
    args=p.parse_args();study=data_path(args.study);root=data_path(args.assets);out=data_path(args.out)
    profile=f"dynamic-s{args.seed}"
    os.environ.update(RSI_STUDY=str(study),RSI_PROJECT_ROOT=str(root),RSI_FORCE_EAGER="0",
                      VLLM_BATCH_INVARIANT="0",VLLM_ENABLE_V1_MULTIPROCESSING="0",VLLM_USE_FLASHINFER_SAMPLER="0")
    online=args.mode.startswith("online")
    overlay=f"online-s{args.seed}" if online else "zero-shot" if args.mode=="zero-shot" else None
    configure(profile,overlay)
    from train_text import bind_study
    from rsi_common import digest,jsonl,unique,write_rows,write
    frozen=bind_study(study,read(ROOT/"configs/text"/(profile+".json")),root)
    prompts=unique(jsonl(study/"inputs/audit_prompts.jsonl.gz"),"id")
    gold=unique(jsonl(study/"inputs/audit_gold.jsonl.gz"),"id")
    require(len(prompts)==5292 and set(prompts)==set(gold),"Incomplete Unified Audit")
    panel=read(ROOT/"configs/panel128.json");diag=read(study/"inputs/passk.json");entropy=read(ROOT/"configs/entropy.json")
    require(sha(study/"entropy/PANEL.json")==entropy["panel_sha256"],"Panel changed")
    gpu=os.environ.get("CUDA_VISIBLE_DEVICES");g=step=ver=0;checkpoint_pin=None
    if args.checkpoint:
        cp=args.checkpoint;checkpoint_pin=sha(cp/"SHA256.json")
        regs=list(csv.DictReader((ROOT/"manifests/checkpoints.csv").open()))
        branch=("TIR" if online else "Text")+f"-s{args.seed}"
        match=[r for r in regs if r["lineage"]==branch and r["manifest_sha256"]==checkpoint_pin]
        if args.reproduced_text:
            from parent_binding import verify_text
            require(not online,"Use a Text checkpoint for local Text replay")
            local=verify_text(study,cp,frozen)
        else:
            require(len(match)==1,"Provide a registered historical checkpoint for this evaluation")
        for name,h in read(cp/"SHA256.json").items():
            target=(cp/name).resolve();require(target.is_relative_to(cp.resolve()) and sha(target)==h,"Changed checkpoint file")
        state=read(cp/"progress.json");g,step,ver=[state[k] for k in ("generation","step","version")]
        require((local["step"] if args.reproduced_text else int(match[0]["step"]))==step,"Incorrect checkpoint step")
    else:require(not online,"Online evaluation requires an online checkpoint")
    from online_eval import evaluation_suites
    suites=evaluation_suites(list(prompts),[r["id"] for r in panel["rows"]],diag,entropy,g)
    _,order,k,temp,label,scope,width=next(s for s in suites if s[0]==args.suite)
    if args.mode=="zero-shot":
        require(args.parents is not None,"Use the actual physical Text parents")
    else:require(args.parents is None,"Unexpected parent archive")
    tool=args.mode in ("online-on","zero-shot")
    if tool:
        require(args.executor_receipt is not None,"CPU executor qualification required")
        from tir_bridge import verify_executor
        verify_executor(sha(args.executor_receipt))
    cfg=dict(seed=args.seed,checkpoint=checkpoint_pin,source=binding(),generation=g,step=step,version=ver,suite=args.suite,
             mode=args.mode,request_order=digest(order),draws=k,temperature=temp,top_p=1,complete_budget=3000,
             parent=sha(args.parents/"COMPLETE.json") if args.parents else None,
             executor=sha(args.executor_receipt) if tool else None,input_freeze=digest(frozen))
    token=digest(cfg);out.mkdir(parents=True,exist_ok=True)
    with (out/".lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (out/"RUN.json").exists():require(read(out/"RUN.json")==cfg,"Run identity changed")
        else:write(out/"RUN.json",cfg)
        parent=read(args.parents/"COMPLETE.json") if args.parents else None
        if parent:
            require(all(parent["config"][x]==cfg[x] for x in ("seed","checkpoint","suite","request_order","draws","version","input_freeze"))
                    and parent["config"]["mode"]=="native","Unmatched physical parent")
        check_gpu(gpu,"A100")
        if args.mode=="native":
            from engine import GenerationEngine as Engine
        elif online:
            from online_engine import OnlineTIREngine as Engine
        else:
            from tir_engine import TIRGenerationEngine as Engine
        zero_adapter=None
        if args.mode=="native" and not args.checkpoint and args.suite=="panel":
            from tempfile import TemporaryDirectory
            from train import Trainer
            import torch,gc
            zero_adapter=TemporaryDirectory()
            trainer=Trainer()
            require(all(torch.count_nonzero(v)==0 for n,v in trainer.model.named_parameters() if "lora_B" in n),"Nonzero M0 adapter")
            trainer.model.save_pretrained(zero_adapter.name,safe_serialization=True)
            del trainer
            gc.collect()
            torch.cuda.empty_cache()
        engine=Engine(gpu,allow_lora=True)
        if zero_adapter:engine.load_adapter(0,Path(zero_adapter.name))
        if args.checkpoint:engine.load_adapter(ver,args.checkpoint/"adapter")
        import score_isolation
        scores={};members={}
        for off in range(0,len(order),width):
            chunk=order[off:off+width];items=[prompts[q] for q in chunk]
            name=f"{off:05}.jsonl.gz";dest=out/name;rec=out/(name+".receipt.json")
            bid=digest([token,chunk])
            if rec.is_file():
                saved=read(rec);require(saved["binding"]==bid and sha(dest)==saved["sha256"],"Changed committed shard")
                rows=list(jsonl(dest))
            else:
                start=time.monotonic();cpu=time.process_time();limits={} if args.suite=="panel" else frozen["evaluation"]["completion_limits"]
                options=dict(generation=g,step=step,label=label,temperature=temp,top_p=1.,seed_scope=scope,
                             completion_limits=limits,use_adapter=bool(args.checkpoint or zero_adapter),logprobs=args.suite=="panel")
                if args.mode=="native":
                    rows,_=engine.generate(items,k,**options)
                    requests=[dict(gold[r["question_id"]],id=r["id"],problem=prompts[r["question_id"]]["problem"],
                              generation=r["generation"],finish_reason=r["finish_reason"]) for r in rows]
                    values,_=score_isolation.evaluate(requests)
                    for r,v in zip(rows,values,strict=True):r["score"]=v
                else:
                    from stage1_zeroshot_tir import score_rows,verify_shared_pair
                    if parent:
                        from archive_parent import parent_row,effective_seed
                        src=args.parents/name
                        require(sha(src)==parent["files"][name],"Wrong physical parent file")
                        prior=[];bind={};suite={"unified":"unified5292","panel":"panel128","passk":"passk48"}[args.suite]
                        for r in jsonl(src):
                            q=r["question_id"];d=r["draw"];limit=limits.get(q,3000)
                            ids=engine.encode(prompts[q]["problem"],limit)
                            base=effective_seed(r,q,g,suite,diag,entropy)
                            a=parent_row(r,ids,bid,{"sha256":sha(src)},temp,limit,base)
                            prior.append(a);bind[q,d]=dict(prompt_ids=ids,limit=limit,id=a["id"],seed=a["seed"])
                        options.update(parent_scope=bid,first_responses=engine.shared_first_responses(prior,parent_scope=bid),archive_bindings=bind)
                    rows,_,_=engine.generate(items,k,enable_tir=tool,**options)
                    if parent:
                        for a,b in zip(prior,rows,strict=True):verify_shared_pair(a,b)
                    score_rows(rows,prompts,gold)
                require([(r["question_id"],r["draw"]) for r in rows]==[(q,d) for q in chunk for d in range(k)],"Draw coverage drift")
                write_rows(dest,rows)
                write(rec,dict(binding=bid,sha256=sha(dest),wall_s=time.monotonic()-start,controller_cpu_s=time.process_time()-cpu))
            members[name]=sha(dest)
            for r in rows:scores.setdefault(r["question_id"],[]).append(r["score"]["reward"])
        require(set(scores)==set(order) and all(len(v)==k for v in scores.values()),"Incomplete evaluation")
        write(out/"COMPLETE.json",dict(config=cfg,files=members,scores=scores))


if __name__=="__main__":
    main()
