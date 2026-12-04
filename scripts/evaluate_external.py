"""Run a single registered arm and decoding mode on one dedicated RTX 4090."""
import argparse
from collections import Counter
import csv
import fcntl
import gzip
import json
import os
from pathlib import Path
import time
from layout import ROOT, binding, check_gpu, configure, data_path, read, require, sha


def canonical_model(value):
    aliases = {"text-r14-zero-shot": "seed1-text-r14-zero-shot-tir",
               "seed2-text-r14-zero-shot": "seed2-text-r14-zero-shot-tir",
               "seed3-text-r14-zero-shot": "seed3-text-r14-zero-shot-tir"}
    return aliases.get(value, value)


def verify_adapter(entry, directory):
    """Bind a formal arm to the registered weight and an exact configuration digest."""
    expected_weight = entry.get("adapter_sha256")
    if not expected_weight:
        require(directory is None, "Unexpected adapter")
        return None
    require(directory is not None, "This arm requires an adapter")
    require(sha(directory / "adapter_model.safetensors") == expected_weight, "Adapter differs")
    actual = sha(directory / "adapter_config.json")
    original = entry["adapter_config_sha256"]
    if actual == original:
        return actual
    with (ROOT / "manifests/checkpoints.csv").open(newline="") as stream:
        matched = any(row["adapter_sha256"] == expected_weight
                      and row["adapter_config_sha256"] == original
                      and row["portable_config_sha256"] == actual
                      for row in csv.DictReader(stream))
    require(matched, "Adapter configuration differs")
    return actual


def table(path):
    with gzip.open(path,"rt") as f:
        return list(csv.DictReader(f))


def bind_parent(rows,ids,scope,engine,items,jobs,parent_name):
    from tir_engine import request_identity,response_digest
    from rsi_common import digest
    parents=[]; bindings={}
    require(len(rows)==len(jobs),"Parent count differs")
    questions={q["id"]:q for q in items}
    for r,j in zip(rows,jobs,strict=True):
        q,d=j["canonical_id"],j["draw"]
        prefix=engine.encode(questions[q]["problem"],j["max_tokens"])
        require((r["question_id"],r["draw"],r["model_id"],r["policy_version"])==(q,d,parent_name,1750)
                and not r["tool_calls"] and r["infra_fault"] is None and r["seed"]==j["seed"]
                and len(r["segments"])==1 and digest(prefix)==r["prompt_token_sha256"]==j["expected_prompt_token_sha256"]
                and r["max_completion_tokens"]==j["max_tokens"] and r["sampling_config"]["temperature"]==j["temperature"]
                and r["sampling_config"]["top_p"]==j["top_p"],"Text parent identity differs")
        seg=r["segments"][0].copy()
        require(seg["input_ids"]==prefix and seg["emitted_ids"]==r["token_ids"]==seg["accepted_ids"],"Invalid physical parent")
        a=dict(r,parent_scope=scope)
        identity=request_identity(a,scope,j["temperature"],j["top_p"],False)
        pin=response_digest(identity,seg["request_id"],seg["emitted_ids"],seg["sampled_text"],seg["engine_finish"],seg["engine_stop"],None)
        seg.update(source="vllm_shared_parent",parent_response_sha256=pin)
        a.update(segments=[seg],parent_response_sha256=pin)
        parents.append(a);bindings[q,d]=dict(prompt_ids=prefix,limit=j["max_tokens"],id=r["id"],seed=r["seed"])
    return dict(parent_scope=scope,first_responses=engine.shared_first_responses(parents,parent_scope=scope),archive_bindings=bindings),parents


def run(args,cfg,entry,work,fingerprint):
    from batching import batches
    from runtime import build
    from formal_check import check,pdigest
    from seeds import sampler_seed
    from rsi_common import jsonl,write,write_rows
    from physical import generate_physical
    from stage1_zeroshot_tir import verify_shared_pair
    tool=(entry["parent"].endswith("-on") or entry["parent"]=="instruct-tir" or "physical_parent" in entry)
    if tool:
        require(args.executor_receipt is not None,"A bound CPU executor receipt is required")
        from tir_bridge import verify_executor
        verify_executor(sha(args.executor_receipt))
    work.mkdir(parents=True,exist_ok=True)
    with (work/".lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        inputs=read(args.data/"receipt.json")
        require(inputs["roster_sha256"]==sha(ROOT/"manifests/formal96.csv.gz")
                and sha(args.data/"prompts.jsonl")==inputs["files"]["prompts.jsonl"],"Dataset changed")
        prompts={r["id"]:r for r in jsonl(args.data/"prompts.jsonl")}
        roster=table(ROOT/"manifests/formal96.csv.gz")
        require(len( prompts )==len(roster)==14810,"Wrong prompt set")
        import hashlib
        for r in roster:
            require(hashlib.sha256(prompts[r["id"]]["problem"].encode()).hexdigest()==r["problem_sha256"],"Changed question: "+r["id"])
        tpl=entry["template_manifest"]
        pins={r["id"]:r for r in table(ROOT/"manifests/templates"/(tpl+".csv.gz"))} if tpl else {}
        ids=(list(pins) if pins else [r["id"] for r in roster]) if args.mode=="greedy" else read(ROOT/"configs/formal96/contest.json")
        weights=args.weights.resolve()
        assets=dict(entry["shards"],**{"config.json":entry["model_config_sha256"],"tokenizer.json":entry["tokenizer_sha256"]})
        assets.update(entry.get("files",{}))
        for k,h in assets.items():require(sha(weights/k)==h,"Incorrect weight/tokenizer asset: "+k)
        adapter_config = verify_adapter(entry, args.adapter)
        require(bool(args.parents)==("physical_parent" in entry),"This arm requires its actual matching parent archive")
        identity=dict(model=args.model,mode=args.mode,source=fingerprint,weights=assets,adapter=entry.get("adapter_sha256"),
                      adapter_config_sha256=adapter_config,config=cfg,scope=inputs["roster_sha256"],parent=sha(args.parents/"COMPLETE.json") if args.parents else None,
                      executor=sha(args.executor_receipt) if args.executor_receipt else None)
        pin=pdigest(identity)
        if (work/"RUN.json").exists():require(read(work/"RUN.json")==identity,"Incompatible run directory")
        else:write(work/"RUN.json",identity)
        parent_commit=read(args.parents/"COMPLETE.json") if args.parents else None
        if parent_commit:
            require(parent_commit["model"]==entry["physical_parent"] and parent_commit["mode"]==args.mode,"Wrong completed Text run")
        gpu=os.environ["CUDA_VISIBLE_DEVICES"]
        check_gpu(gpu,"RTX 4090")
        engine,official,witness=build(cfg,entry,weights,args.adapter,gpu,args.author)
        write(work/"WORKER.json",dict(run=pin,gpu=gpu,witness=witness))
        cursor=0;members={}
        for subset,first,k in batches(ids,args.mode,96):
            label=f"{args.mode}-{cursor:06d}";path=work/(label+".jsonl.gz");receipt=work/(label+".receipt.json")
            items=[prompts[q] for q in subset];jobs=[];caps={};prompt_ids={}
            for q in subset:
                if pins:
                    cap=int(pins[q]["budget"])
                else:
                    from deepscaler_prompt import native_encode
                    _,cap=native_encode("deep",prompts[q]["problem"],engine.tokenizer)
                ids0=engine.encode(prompts[q]["problem"],cap);h=pdigest(ids0);caps[q]=cap;prompt_ids[q]=ids0
                if pins:require(h==pins[q]["token_sha256"] and len(ids0)==int(pins[q]["input_tokens"]),"Prompt token identity changed: "+q)
                for d in range(first,first+k):
                    jobs.append(dict(model=args.model,canonical_id=q,mode=args.mode,draw=d,max_tokens=cap,input_tokens=len(ids0),
                                     expected_prompt_token_sha256=h,seed=sampler_seed(q,d),**entry["sampling"][args.mode]))
            bid=pdigest([pin,label,jobs]);cursor+=len(jobs)
            if receipt.exists():
                rec=read(receipt);require(rec["binding"]==bid and rec["rows"]==len(jobs) and sha(path)==rec["sha256"],"Invalid completed shard")
                members[path.name]=rec["sha256"];continue
            start=time.monotonic();cpu=time.process_time();parent_rows=None
            opts=dict(generation=0,step=0,label=label,draw_start=first,seed_scope=20261127,completion_limits=caps,
                      use_adapter=bool(args.adapter),enable_tir=tool,**entry["sampling"][args.mode])
            if parent_commit:
                file=args.parents/path.name
                require(sha(file)==parent_commit["files"][file.name],"Unbound physical Text parent")
                additional,parent_rows=bind_parent(list(jsonl(file)),subset,bid,engine,items,jobs,entry["physical_parent"])
                opts.update(additional)
            if entry["parent"].startswith("torl-"):
                import torl
                torl.RUN=pin
                raw,engine_s,tool_s=torl.generate(engine.llm,engine.tokenizer,tool,jobs,prompt_ids,bid,pin)
            else:
                raw,_,tool_s,_=generate_physical(engine,official if tool else None,items,k,opts,bid)
                engine_s=getattr(engine,"last_vllm_wall_s",None)
            for i,(row,job) in enumerate(zip(raw,jobs,strict=True)):
                row.update(model_id=args.model,canonical_id=row["question_id"],mode=args.mode,run_id=pin,batch_identity=bid)
                if official:official.project_for_scorer(row)
                check(row,job,bid,pin)
                if parent_rows:verify_shared_pair(parent_rows[i],row)
            write_rows(path,raw);members[path.name]=sha(path)
            write(receipt,dict(binding=bid,rows=len(raw),sha256=members[path.name],wall_s=time.monotonic()-start,
                               controller_cpu_s=time.process_time()-cpu,engine_s=engine_s,tool_dispatch_s=tool_s))
        require(cursor==(14810 if args.mode=="greedy" else 4160),"Incomplete request coverage")
        write(work/"COMPLETE.json",dict(model=args.model,mode=args.mode,run=pin,count=cursor,files=members))


def main():
    models=read(ROOT/"configs/formal96/models.json");p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",required=True,type=canonical_model,choices=sorted(models));p.add_argument("--mode",choices=["greedy","sample"],required=True)
    for name in ("weights","data","out"):p.add_argument("--"+name,required=True,type=Path)
    for name in ("adapter","parents","author","executor-receipt"):p.add_argument("--"+name,type=Path)
    args=p.parse_args();entry=models[args.model];parent=entry["parent"]
    os.environ.update(VLLM_BATCH_INVARIANT="1",VLLM_ENABLE_V1_MULTIPROCESSING="0",VLLM_USE_FLASHINFER_SAMPLER="0",
                      RSI_FORCE_EAGER="1",RSI_EXECUTOR_PROFILE=str(ROOT/"configs/executor/external.json"),HF_HUB_OFFLINE="1",
                      VLLM_NO_USAGE_STATS="1",OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1")
    os.environ.pop("RSI_SLIM_CONTROL",None)
    overlay="zero-shot" if "physical_parent" in entry else "formal-online" if parent.startswith(("r12-","r14-")) else None
    configure(online=overlay)
    from verify_runtime import check_components
    check_components()
    run(args,read(ROOT/"configs/formal96/engine.json"),entry,data_path(args.out),binding())


if __name__=="__main__":
    main()
