"""Versioned, resumable paired-mode generation evaluations and masked exact policy entropy."""
from collections import Counter,defaultdict
from pathlib import Path
import math
import time
from stage1_gate import GPU,R5_MANIFEST
from rsi_common import STUDY,digest,jsonl,read,require,sha,unique,write
from trace_io import write_traces
from stage1_metrics import bounds,prefix_pass
from early_stop import assess
from online_state import validate_members






def verdict_interval(baseline,history,correct,unknown,previous,n):
    """A held-out unresolved R5 score remains an interval on both baseline thresholds."""
    a,b=baseline
    low=assess(a,n,history,correct,unknown,previous)
    high=assess(b,n,history,correct,unknown,previous) if b!=a else low
    out=dict(high,baseline_range=[a,b])
    if any(low[k]!=high[k] for k in ('level','pause','proof','streak_range')):
        out.update(level='engineering_stop',pause=True,reason='R5 baseline interval changes stop conditions')
    return out


def evaluation_suites(order,panel,diag,entropy,generation):
    # The frozen entropy and Pass@K requests have different seed labels even on overlapping IDs.
    k=max(diag["k"]) if generation in diag["full_k_generations"] else diag["first_k"]
    return [("unified",order,1,0.,"unified",None,128),
            ("panel",panel,8,1.,"rsi-entropy-v1-k8",entropy["shared_seed"],16),
            ("passk",diag["ids"],k,1.,"diagnostic",diag["sample_seed"],4)]


def entropy_summary(families):
    groups=[vs for vs in families.values() if vs]
    flat=[v for vs in groups for v in vs]
    require(flat and all(v["n"]>0 and math.isfinite(v["sum"]) and v["sum"]>=0
                         and math.isfinite(v["behavior_logprob_mae"]) for v in flat),"invalid entropy rows")
    ns=sum(v["n"] for v in flat);hs=sum(v["sum"] for v in flat)
    gap=sum(v["behavior_logprob_mae"] for v in flat)/len(flat)
    require(gap<.12,"panel behavior discrepancy exceeds frozen entropy-audit tolerance")
    return dict(nats_token_weighted=hs/ns,
        nats_family_equal=sum(sum(v["sum"]/v["n"] for v in vs)/len(vs) for vs in groups)/len(groups),
        nats_family_equal_token_means=sum(sum(v["sum"] for v in vs)/sum(v["n"] for v in vs)
                                        for vs in groups)/len(groups),families=len(groups),usable_draws=len(flat),
        action_tokens=ns,teacher_behavior_logprob_mae_mean=gap)


def tool_cost(row):
    calls=row["tool_calls"]
    failed=[a for c in calls for a in c.get("attempts",[])]
    if row["infra_fault"]:failed+=row["infra_fault"].get("attempts",[])
    executed=[c for c in calls if c.get("code_executed",True)]
    all_attempts=[*executed,*failed]
    cpu=[a["container_cpu_seconds"] for a in all_attempts if a.get("container_cpu_seconds") is not None]
    return dict(rows=1,native_requested=int(any(s["event"]=="native_tool" for s in row["segments"])),
                multi_execution=int(len(executed)>1),executions=len(executed),closed_session_requests=len(calls)-len(executed),
                successful=sum(c["status"]=="ok" for c in calls),
                infra_attempts=len(failed),unresolved_infrastructure=int(row["infra_fault"] is not None),
                executor_container_cpu_s=sum(cpu),attempts_without_cgroup_cpu=len(all_attempts)-len(cpu))

def add_schedule(meter,schedule):
    for name,value in schedule.items():
        if name.endswith("_peak"):
            meter[name]=max(meter[name],value)
        elif not name.endswith("_time_mean"):
            meter[name]+=value
    if meter["decode_step_wall_s"]:
        for key in ("outstanding","emitting"):
            meter[key+"_requests_time_mean"]=meter[key+"_request_wall_s"]/meter["decode_step_wall_s"]


def score_evaluation_batch(rows,prompts,gold,*,incident_dir,batch_identity,offset,engine_timing):
    from online_health import check_tool_channel
    from stage1_zeroshot_tir import score_rows
    from score_isolation import take_receipts
    try:
        check_tool_channel(rows)
        return score_rows(rows,prompts,gold)
    except Exception as error:
        incident=incident_dir/f'{offset:05d}-{time.time_ns()}.jsonl.gz'
        write_traces(incident,rows)
        write(incident.with_suffix('.receipt.json'),dict(status='UNCOMMITTED',batch_identity=batch_identity,
              data=incident.name,sha256=sha(incident),exception=type(error).__name__,detail=str(error)[:1600],
              tool_faults=dict(Counter(r['infra_fault']['status'] for r in rows if r['infra_fault'])),
              **engine_timing,scorer=take_receipts()))
        raise


def evaluate_generation(out,engine,trainer,state,baseline):
    import torch
    from online_engine import validate_online_trace
    from score_isolation import take_receipts
    generation,version,step=state['generation'],state['version'],state['step']
    root=out/'evaluation'/f'R{generation:02d}'
    identity=digest([state['binding'],version,state['adapter_digest'],generation,step,baseline['complete_sha256']])
    if (root/'COMPLETE.json').exists():
        c=read(root/'COMPLETE.json'); require(c['identity']==identity,'cached evaluation changed')
        validate_members(root,c['files'])
        return read(root/'decisions.json')
    inp=STUDY/'inputs'
    prompts=unique(jsonl(inp/'audit_prompts.jsonl.gz'),'id')
    gold=unique(jsonl(inp/'audit_gold.jsonl.gz'),'id')
    limits=read(inp/'FROZEN.json')['evaluation']['completion_limits']
    diag=read(inp/'passk.json')
    entropy=read(STUDY/'entropy/PROTOCOL.json')
    require(sha(STUDY/'entropy/PANEL.json')==entropy['panel_sha256'] and entropy['draws']==8
            and entropy['temperature']==entropy['top_p']==1. and entropy['max_completion']==3000,
            'frozen entropy protocol drifted')
    panel_rows=unique(read(STUDY/'entropy/PANEL.json')['rows'],'id')
    panel=list(panel_rows)
    require(len(panel)==len(set(panel))==128 and len(diag['ids'])==48 and set(diag['ids'])<=set(panel), 'bad panel')
    digest_map={}
    result={}
    timed=time.monotonic()
    trainer.model.eval()
    try:
        for arm in ('text','tir'):
            scores={}; draws=defaultdict(dict); fam=defaultdict(list)
            statuses=Counter();tool=Counter();actions=observations=multi=called=0
            suites=evaluation_suites(list(prompts),panel,diag,entropy,generation)
            k=suites[-1][2]; panel_scores=defaultdict(dict); suite_meters=defaultdict(Counter)
            for suite,order,n,temp,label,scope,width in suites:
                suite_limits={} if suite=="panel" else limits
                for offset in range(0,len(order),width):
                    qids=order[offset:offset+width]
                    target=root/arm/suite/f'{offset:05d}.jsonl.gz'
                    rec_file=target.with_suffix('.receipt.json')
                    bind=digest([identity,arm,suite,qids,n,temp,label,scope,width])
                    if rec_file.is_file():
                        rec=read(rec_file);require(rec['identity']==bind and sha(target)==rec['sha256'],'evaluation batch drifted')
                        rows=list(jsonl(target))
                    else:
                        take_receipts()
                        rows,wall,cpu_wait=engine.generate([prompts[q] for q in qids],n,generation=generation,step=step,
                            label=label,max_tokens=3000,temperature=temp,seed_scope=scope,logprobs=suite=='panel',
                            enable_tir=arm=='tir',completion_limits=suite_limits)
                        for r in rows:
                            validate_online_trace(r,policy_version=version,require_logprobs=suite=='panel')
                        events=score_evaluation_batch(rows,prompts,gold,incident_dir=root/'incidents'/arm/suite,
                            offset=offset,batch_identity=bind,engine_timing=dict(decode_wall_s=wall,tool_wall_s=cpu_wait,
                                                                              schedule=engine.last_schedule))
                        for r in rows:
                            if suite=='panel':
                                with torch.no_grad():
                                    current,h=trainer.action_logprobs(r)
                                behavior=[v for v,m in zip(r['logprobs'],r['loss_mask'],strict=True) if m]
                                require(len(behavior)==h.numel() and bool(torch.isfinite(h).all()) and bool((h>=0).all()),
                                        'invalid full-vocabulary action entropy')
                                err=float((current-current.new_tensor(behavior)).abs().mean()) if behavior else None
                                r['exact_action_entropy']=dict(n=h.numel(),sum=float(h.double().sum()),
                                    per_action_nats=h.detach().float().cpu().tolist(),behavior_logprob_mae=err)
                        write_traces(target,rows)
                        rec=dict(identity=bind,sha256=sha(target),decode_wall_s=wall,tool_wall_s=cpu_wait,
                                 schedule=engine.last_schedule,scorer=take_receipts(),events=events)
                        write(rec_file,rec)
                    for name in ('decode_wall_s','tool_wall_s'):suite_meters[suite][name]+=rec[name]
                    add_schedule(suite_meters[suite],rec['schedule'])
                    require(len(rows)==n*len(qids) and {(r['question_id'],r['draw']) for r in rows}==
                            {(q,d) for q in qids for d in range(n)}, 'evaluation lost draw identity')
                    digest_map[str(target.relative_to(root))]=sha(target)
                    digest_map[str(rec_file.relative_to(root))]=sha(rec_file)
                    for r in rows:
                        suite_meters[suite].update(tool_cost(r))
                        q=r['question_id']; v=r['score']['reward']
                        expected_seed=int(digest([*([generation,step,label] if scope is None else [scope,label]),q])[:8],16)+r['draw']
                        require(r['id']==f"{q}::{generation}:{step}:{label}:{r['draw']}" and r['seed']==expected_seed and
                                r['policy_version']==version and r['adapter_sha256']==engine.adapter_sha256
                                and r['max_completion_tokens']==suite_limits.get(q,3000),
                                'evaluation sample identity or budget drifted')
                        if suite=='panel':
                            require(r['prompt_token_sha256']==panel_rows[q]['prompt_token_sha256'] and
                                    r['prompt_tokens']==panel_rows[q]['prompt_tokens'],'frozen entropy prompt tokens differ')
                        if suite=='unified':
                            scores[q]=v; statuses[r['score']['status']]+=1
                            cs=r['tool_calls']; tool.update(c['status'] for c in cs);called+=bool(cs);multi+=len(cs)>1
                            actions+=r['loss_mask'].count(1);observations+=r['loss_mask'].count(0)
                        elif suite=='passk':
                            draws[q][r['draw']]=v
                        else:
                            panel_scores[q][r['draw']]=v
                            h=r['exact_action_entropy']
                            require(h['n']==sum(r['loss_mask'])==len(h['per_action_nats']),'entropy attribution differs')
                            if h['n']:fam[q].append(h)
            if generation==7 and 'r6_parent' in read(out/'RUN.json'):
                from r6_parent import previous_scores
                prev=previous_scores(out.parents[2],read(out/'RUN.json')['r6_parent'],arm)
            else:
                prev=(baseline['arms'][arm] if generation==6 else read(out/'evaluation'/f'R{generation-1:02d}'/arm/'greedy.json'))
            require(set(prev)==set(scores)==set(prompts),'unpaired evaluation')
            dest=root/arm/'greedy.json';write(dest,scores);digest_map[str(dest.relative_to(root))]=sha(dest)
            count=bounds(scores.values()); hist=state[f'{arm}_scores'];old=state[f'{arm}_decision']
            base=bounds(baseline['arms']['tir'].values())
            official=read(STUDY/'protocol.json')['evaluation']['official_b0_correct']
            threshold=[official,official] if arm=='text' else [base['correct'],base['correct']+base['unknown']]
            decision=verdict_interval(threshold,hist,count['correct'],count['unknown'],old,len(scores))
            changes=Counter('unresolved' if None in (prev[q],v) else 'newly_correct' if (prev[q],v)==(0,1)
                else 'forgotten' if (prev[q],v)==(1,0) else 'same' for q,v in scores.items())
            passes={str(prefix):bounds(prefix_pass([draws[q][i] for i in range(prefix)],prefix) for q in diag['ids'])
                    for prefix in (1,8,32) if prefix<=k}
            for meter in suite_meters.values():
                meter["native_request_rate"]=meter["native_requested"]/meter["rows"]
                meter["infrastructure_unresolved_rate"]=meter["unresolved_infrastructure"]/meter["rows"]
                meter["execution_success_rate"]=(meter["successful"]/meter["executions"] if meter["executions"] else None)
            result[arm]=dict(decision=decision,greedy=count,paired_changes=dict(changes),passk48=passes,
                     exact_entropy=dict(entropy_summary(fam),context_mode=arm),
                     panel128=dict(first_draw=bounds(g[0] for g in panel_scores.values()),
                                   pass8=bounds(prefix_pass([g[i] for i in range(8)],8) for g in panel_scores.values()),
                                   trajectory_accuracy=bounds(v for g in panel_scores.values() for v in g.values())),
                     suite_costs=dict(suite_meters),
                     scoring_statuses=dict(statuses),tool_statuses=dict(tool),called=called,multi=multi,
                     action_tokens=actions,observation_tokens=observations)
    finally:
        trainer.model.train()
    write(root/'decisions.json',result);digest_map['decisions.json']=sha(root/'decisions.json')
    write(root/'COMPLETE.json',dict(identity=identity,files=digest_map,elapsed_s=time.monotonic()-timed))
    return result
