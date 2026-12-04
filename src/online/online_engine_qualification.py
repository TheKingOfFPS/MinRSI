"""Called only inside the isolated, GPU-leased Stage 2 smoke, after a real optimizer update."""
import math
import time
from pathlib import Path

from online_adapter_reference import assess_native, loaded_slot, probe_batch, stable_mean

from online_engine import GPU, validate_online_trace
from rsi_common import digest, require, write


def _sites(rows,version):
    """At most eight real paths. Include before- and after-feedback actions independently."""
    rows=[r for r in rows if r["infra_fault"] is None]
    after=[r for r in rows if any(s["role"]=="model" and s["start"] and s["accepted_ids"] for s in r["segments"])]
    require(after,"need a real generated action after an injected observation")
    selected={r["id"]:r for r in after[:4]+rows[:4]}
    sites=[]
    for r in selected.values():
        validate_online_trace(r,policy_version=version)
        for seg in r["segments"]:
            count=len(seg["accepted_ids"])
            if not count or seg["role"]!="model":continue
            for j in sorted({0,count//4,count//2,3*count//4,count-1}):
                pos=seg["start"]+j
                sites.append((r,pos,r["prompt_ids"]+r["token_ids"][:pos],r["token_ids"][pos],bool(seg["start"])))
    require(any(s[-1] for s in sites) and any(not s[-1] for s in sites),"missing multi-turn probability probe")
    return sites


def _measure(engine,sites):
    from vllm import SamplingParams
    values=[]
    for i in range(0,len(sites),16):
        part=sites[i:i+16]
        prompts=[{"prompt_token_ids":ctx} for _,_,ctx,_,_ in part]
        params=[SamplingParams(n=1,temperature=1.,top_p=1.,top_k=-1,max_tokens=1,
                               logprobs=1,logprob_token_ids=[target],seed=17) for _,_,_,target,_ in part]
        out=engine.llm.generate(prompts,params,lora_request=engine.adapter,use_tqdm=False)
        for result,(_,_,ctx,target,_) in zip(out,part,strict=True):
            require(list(result.prompt_token_ids)==ctx and result.lora_request.lora_int_id==engine.adapter.lora_int_id,
                    "wrong probe adapter or conditioning tokens")
            values.append(float(result.outputs[0].logprobs[0][target].logprob))
    require(all(math.isfinite(v) for v in values),"nonfinite measured action probability")
    return values


def _error(a,b):
    diff=[x-y for x,y in zip(a,b,strict=True)]
    require(diff,"empty numerical probe")
    return dict(n=len(diff),mae=sum(abs(v) for v in diff)/len(diff),
                rmse=(sum(v*v for v in diff)/len(diff))**0.5,max_abs=max(map(abs,diff)))


def verify_adapter_cycle(engine, trainer, *, a_version, a_path, b_version, b_path, probe_rows,
                         cold_references, attempt_directory=None):
    """Keep the signed PASS and the measurements from failed attempts separately."""
    evidence = {"status": "FAIL", "replicates": 8, "cold_references": cold_references, "adapter_versions": [a_version, b_version]}
    try:
        _verify(engine, trainer, a_version, Path(a_path), b_version, Path(b_path), probe_rows, evidence)
        evidence["status"] = "PASS"
    except Exception as exc:
        evidence["error"] = {"type": type(exc).__name__, "message": str(exc)[:1000]}
        raise
    finally:
        if attempt_directory is not None:
            write(attempt_directory / f"{time.time_ns()}.json", evidence)
    return evidence


def _verify(engine, trainer, a_version, a_path, b_version, b_path, probe_rows, evidence):
    import torch
    require(engine.gpu == GPU and a_version != b_version, "GPU or adapter cycle identities invalid")
    sites = _sites(probe_rows, a_version)
    old = [r["logprobs"][pos] for r,pos,_,_,_ in sites]
    model_b = {}
    with torch.no_grad():
        for row, *_ in sites:
            if row["id"] not in model_b:
                vals, _ = trainer.action_logprobs(row)
                model_b[row["id"]] = vals.detach().float().cpu().tolist()
    hf = [model_b[r["id"]][sum(r["loss_mask"][:p])] for r,p,_,_,_ in sites]
    refs=evidence['cold_references']
    contexts=[site[2] for site in sites]
    targets=refs[0]['targets']
    require(len(refs)==2 and all(r['contexts_sha256']==digest(contexts) and r['status']=='PASS'
            and r['n']==16 and r['targets']==targets for r in refs),'cold references do not match this smoke')
    evidence.update(
        method="independent_cold_policy_reference_v1",
        thresholds=dict(sample_mae_lt=.12,sample_rmse_lt=.5,
                        separation_gt="max(1e-6, 2 * repeat_or_stale_noise)",nearest_cold_policy=True),
        probes=[dict(id=r["id"],position=p,after_feedback=after,condition_sha256=digest(ctx),token=token,
                     sampled_old=old[i],hf_updated=hf[i]) for i,(r,p,ctx,token,after) in enumerate(sites)],
        sampled_vectors=[],adapter_sha256=[],resident_slots=[],stale_resident_slots=[],errors={})
    versions=[(a_version,a_path),(b_version,b_path)]*2
    live=[[] for _ in versions]
    stale=[[],[]]
    for rep in range(evidence['replicates']):
        # Half the blocks reverse the order. The final B activation is explicit below.
        for i in (range(4) if rep%2==0 else reversed(range(4))):
            version,path=versions[i]
            engine.load_adapter(version,path)
            live[i].append(probe_batch(engine,contexts,targets))
            if rep==0:
                evidence['adapter_sha256'].append(engine.adapter_sha256)
                evidence['sampled_vectors'].append(_measure(engine,sites))
                slot=loaded_slot(engine,path)
                evidence['resident_slots'].append(slot)
                require(not slot['mismatches'] and slot['sha256']==refs[i%2]['resident']['sha256']
                        and engine.adapter_sha256==refs[i%2]['adapter_sha256'],
                        'vLLM resident adapter differs from the independent cold reference')
        for i in ((0,1) if rep%2==0 else (1,0)):
            # Deliberately request the old file under each ID in this smoke process only.
            engine.load_adapter(versions[i][0],a_path)
            stale[i].append(probe_batch(engine,contexts,targets))
            if rep==0:
                slot=loaded_slot(engine,a_path)
                evidence['stale_resident_slots'].append(slot)
                require(not slot['mismatches'] and slot['sha256']==refs[0]['resident']['sha256']
                        and engine.adapter_sha256==refs[0]['adapter_sha256'],'invalid same-file control')
    hashes=evidence['adapter_sha256']
    require(hashes==[r['adapter_sha256'] for r in refs]*2 and hashes[0]!=hashes[1]
            and all(r['adapter_sha256']==hashes[0] for r,_,_,_,_ in sites),'adapter fingerprints disagree')
    # The last control and the inference engine that performs the real next update are distinct states.
    engine.load_adapter(b_version,b_path)
    final_actions=_measure(engine,sites)
    final_slot=loaded_slot(engine,b_path)
    require(not final_slot['mismatches'] and final_slot['sha256']==refs[1]['resident']['sha256'],
            'failed to restore the updated policy after stale control')
    a,b,a2,b2=evidence["sampled_vectors"]
    for flag,name in ((False,"before_feedback"),(True,"after_feedback")):
        mask=[i for i,s in enumerate(sites) if s[-1]==flag]
        for typ,x,y in (("old_vs_A",old,a),("HF_vs_B",hf,b2),("A_repeat",a,a2),("B_repeat",b,b2),("HF_vs_final_B",hf,final_actions)):
            gap=_error([x[i] for i in mask],[y[i] for i in mask])
            evidence["errors"][name+"_"+typ]=gap
            require(gap["mae"]<.12 and gap["rmse"]<.5,f"{name} {typ} exceeds frozen behavior tolerance")
    evidence["sampled_action_separation_rmse"]=min(_error(a,b)["rmse"],_error(a2,b2)["rmse"])
    evidence["sampled_action_repeat_noise_rmse"]=max(_error(a,a2)["rmse"],_error(b,b2)["rmse"])
    evidence['live_means']=[stable_mean(g) for g in live]
    evidence['same_file_control_means']=[stable_mean(g) for g in stale]
    gate=assess_native(refs[0]['means'],refs[1]['means'],evidence['live_means'],evidence['same_file_control_means'])
    evidence['cold_reference_comparison']=gate
    evidence['final_updated_slot']=final_slot
    require(gate['correct_identity'] and gate['signal_over_twice_noise'],
            'updated policy distribution not distinguishable from stale/noisy policy on fixed contexts')
