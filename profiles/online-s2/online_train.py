"""Single-GPU online Native TIR Dr. GRPO. Launcher acquires the shared GPU0 lease."""
import argparse
from collections import Counter,defaultdict
import os
from pathlib import Path
import resource
import tempfile
import time
import uuid

from rsi_common import GROUP,STUDY,digest,jsonl,read,require,sha,unique,write,write_rows
from prepare import course
from scoring_policy import training_quarantine
from frozen_training import adapter_digest,base_fingerprint,train_inputs,update_states
from trace_io import write_traces
from online_health import check_tool_channel
from online_eval import evaluate_generation
from online_state import commit,fork_r5,latest,optimizer_identity,permanent_r5,restore,verify_restored
from stage1_gate import GPU
from training_seed import TRAINING_SEED, training_group_seed


def usage():
    summary={k:dict(user=r.ru_utime,system=r.ru_stime,peak_kib=r.ru_maxrss)
        for k,r in ((k,resource.getrusage(who)) for k,who in (('self',resource.RUSAGE_SELF),('children',resource.RUSAGE_CHILDREN)))}
    summary['proc_meminfo_kib']={key:int(value.split()[0]) for key,value in (line.split(':',1) for line in Path('/proc/meminfo').read_text().splitlines()) if key in ('MemTotal','MemAvailable')}
    summary['loadavg']=list(os.getloadavg())
    return summary


def graded(rows,selected,golds,state,isolate,engine):
    from online_engine import validate_online_trace
    from stage1_zeroshot_tir import score_rows
    items=unique(selected,'id');groups=defaultdict(list);pending=[]
    gen=state['generation'];step=state['step'];version=state['version']
    expected={q['id']:engine.encode(q['problem'],3000) for q in selected}
    require(len(rows)==128 and len(items)==16,'wrong training batch size')
    for r in rows:
        qid=r['question_id'];q=items[qid];d=r['draw'];gold=golds[qid]
        require(q['family']==gold['family'] and gold['problem_sha']==digest(q['problem']) and
                r['id']==f'{qid}::{gen}:{step}:train:{d}' and r['adapter_sha256']==engine.adapter_sha256
                and r['seed']==training_group_seed(gen,step,qid)+d and r['prompt_ids']==expected[qid],
                'unmatched rollout or training policy')
        validate_online_trace(r,policy_version=version)
        groups[qid].append(r)
        r.update(family=q['family'],problem=q['problem'])
        if qid in isolate:
            r['score']=dict(id=r['id'],status='system_fault',reason='known_unreliable_gold',reward=None)
        else:pending.append(r)
    ordered=[sorted(groups[q['id']],key=lambda r:r['draw']) for q in selected]
    require(all([r['draw'] for r in g]==list(range(GROUP)) for g in ordered),'incomplete training group')
    return ordered,score_rows(pending,items,golds)


def transition(out,engine,trainer,state,baseline,planned):
    gen=state['generation']
    import random
    import torch
    # Diagnostics must not advance training RNG, including when resumed from cached batches.
    rng=(random.getstate(),torch.get_rng_state(),torch.cuda.get_rng_state())
    try:
        result=evaluate_generation(out,engine,trainer,state,baseline)
    finally:
        random.setstate(rng[0]);torch.set_rng_state(rng[1]);torch.cuda.set_rng_state(rng[2])
    summary=out/'generations'/f'R{gen:02d}.json'
    ref=read(latest(out)/'COMMIT.json')
    data=dict(generation=gen,version=state['version'],step=state['step'],checkpoint=ref['checkpoint'],
              checkpoint_sha256=ref['checkpoint_sha256'],evaluation_sha256=sha(out/'evaluation'/f'R{gen:02d}'/'COMPLETE.json'),
              decisions={arm:result[arm]['decision'] for arm in ('text','tir')})
    progress=summary.parent/summary.stem/'progress.json'
    finished=dict(state,evaluated=True)
    for arm,decision in data['decisions'].items():
        finished[arm+'_decision']=decision
        finished[arm+'_scores']=state[arm+'_scores']+[decision['correct_range']]
    if progress.exists():require(read(progress)==finished,'permanent generation history changed')
    else:write(progress,finished)
    data['progress_sha256']=sha(progress)
    if summary.exists():require(read(summary)==data,'generation summary changed')
    else:write(summary,data)
    if any(v['pause'] for v in data['decisions'].values()):
        write(out/'HOLD.json',dict(reason='frozen generation stop',generation=gen,decisions=data['decisions']))
        return False
    if gen==planned:
        write(out/'COMPLETE.json',dict(status='COMPLETE',generation=gen,step=state['step'],final=sha(summary)))
        return False
    for arm,v in data['decisions'].items():
        state[arm+'_decision']=v
        state[arm+'_scores']=state[arm+'_scores']+[v['correct_range']]
    eligible={k:v for k,v in state['family_states'].items() if k not in state['train_quarantine']}
    state.update(generation=gen+1,offset=0,evaluated=False,course=course(eligible,gen+1))
    return True


def qualify_committed_smoke(out,identity,baseline):
    """Issue or verify the qualification using only the two durable optimizer transactions."""
    from online_state import validate_members
    origin=identity.get('r6_parent',{}).get('step',625)
    steps=(origin+1,origin+2)
    proof_dirs=[out/'updates'/f'{n:07d}' for n in steps]
    receipts=[]
    bound=['RUN.json','adapter-cycle.json']
    starts=[]
    parent=identity.get('r6_parent',{}).get('commit_sha256',identity['r5_manifest_sha256'])
    for n,directory in zip(steps,proof_dirs,strict=True):
        commit_record=read(directory/'COMMIT.json')
        require(commit_record['binding']==digest(identity) and commit_record['parent_commit_sha256']==parent
                and commit_record['pre_step']==n-1 and commit_record['post_step']==n,'wrong smoke commit chain')
        validate_members(directory,commit_record['files'])
        receipt=read(directory/'receipt.json')
        require(receipt['post_step']==n and receipt['pre_step']==n-1,'wrong smoke receipt')
        receipts.append(receipt)
        name=f"starts/{receipt['process_start_ns']}.json"
        require(sha(out/name)==receipt['process_start_sha256'],'wrong training process start')
        starts.append(read(out/name))
        cp=out/'checkpoints'/commit_record['checkpoint']
        require(cp.resolve().parent==(out/'checkpoints').resolve()
                and sha(cp/'SHA256.json')==commit_record['checkpoint_sha256'],'wrong smoke checkpoint')
        validate_members(cp,read(cp/'SHA256.json'))
        bound.extend([str((directory/file).relative_to(out)) for file in ('COMMIT.json','receipt.json','rollouts.jsonl.gz')])
        bound.extend((str((cp/'SHA256.json').relative_to(out)),name))
        parent=sha(directory/'COMMIT.json')
    a,b=receipts
    first,second=starts
    previous=read(proof_dirs[0]/'COMMIT.json')
    checks=dict(nonzero=all(r['updated'] and r['train']['norm']>0 for r in receipts),
                multiline=sum(r['valid_multiturn'] for r in receipts)>0,
                feedback_actions=sum(r['post_feedback_actions'] for r in receipts)>0,
                isolated_processes=a['process']!=b['process'] and first['pid']==a['process'] and second['pid']==b['process']
                    and first['phase']=='smoke-first' and second['phase']=='smoke-resume',
                restored_adam=a['optimizer_after']==second['optimizer_identity'] and
                    second['restored_checkpoint']==previous['checkpoint_sha256'],
                cycle=sha(out/'adapter-cycle.json')==b['adapter_cycle_sha256'] and read(out/'adapter-cycle.json')['status']=='PASS',
                frozen_base=first['base']==second['base']==a['base']==b['base'])
    if 'r6_parent' in identity:
        anchor=identity['r6_parent']
        checks['r6_restore']=(first['restored_checkpoint']==anchor['checkpoint_sha256'] and
            first['step']==750 and first['version']==anchor['version'] and
            first['r6_restore']['course_sha256']==anchor['course_sha256'] and
            first['r6_restore']['parent_sha256']==digest(anchor) and
            all(s['r6_restore']['checked_optimizer_and_rng'] for s in starts))
    require(all(checks.values()),f'online smoke qualification failed {checks}')
    result=dict(status='PASS',post_step=steps[-1],release_sha256=identity['release_sha256'],
                baseline_sha256=baseline['complete_sha256'],cpu_sha256=identity['stage1_cpu_sha256'],checks=checks,
                files={n:sha(out/n) for n in sorted(bound)})
    target=out/'GPU-QUALIFIED.json'
    if target.exists():require(read(target)==result,'existing qualification differs')
    else:write(target,result)


def execute(out,identity,baseline,frozen,phase):
    origin=identity.get("r6_parent",{}).get("step",625)
    entry=latest(out)
    if phase=='smoke-resume' and entry is not None and int(entry.name)==origin+2:
        require(not (out/'HOLD.json').exists() and identity['mode']=='smoke','invalid qualification recovery')
        qualify_committed_smoke(out,identity,baseline)
        return
    import torch
    from online_engine import OnlineTIREngine
    from online_engine_qualification import _sites, verify_adapter_cycle
    from online_adapter_reference import cold_reference_pair
    from online_trainer import OnlineTrainer
    from score_isolation import cold_after_vllm,take_receipts
    smoke=identity['mode']=='smoke'
    require(not (out/'HOLD.json').exists(),'paused lineage requires incident review')
    require(not (out/'COMPLETE.json').exists() and not (out/'GPU-QUALIFIED.json').exists(),'run already completed')
    binding=digest(identity)
    if 'r6_parent' in identity:
        from r6_parent import checked_parent
        branch=out.parents[2]
        seal=branch/'releases'/identity['commit'][:12]/'release-manifest.json'
        anchor,parent_cp,parent_state=checked_parent(branch,seal,identity['r6_parent']['summary_sha256'])
        require(anchor==identity['r6_parent'],'R6 anchor changed after admission')
        parent_state=dict(parent_state,binding=binding)
        parent_version=anchor['version']
    else:
        parent_cp,prior=permanent_r5()
        parent_state=fork_r5(prior,binding)
        parent_version=prior['version']
    require((entry is not None)==(phase in ('resume','smoke-resume')),'use the phase matching committed state')
    cp,state=restore(out,binding) if entry else (parent_cp,parent_state)
    require(state.get('training_seed')==TRAINING_SEED,'checkpoint training seed differs from TIR release')
    if phase=='smoke-resume':
        require(state['step']==origin+1,'smoke continuation must start after first update')
        probes=list(jsonl(entry/'rollouts.jsonl.gz'))
        sites=_sites(probes,parent_version)
        try:
            refs=cold_reference_pair(GPU,[(parent_version,parent_cp/'adapter'),(state['version'],cp/'adapter')],sites)
        except Exception as exc:
            write(out/'qualification_attempts'/f'{time.time_ns()}.json',
                  dict(status='FAIL',phase='cold_reference',run_binding=binding,reason=str(exc)[:1000]))
            raise
    engine=OnlineTIREngine(GPU,allow_lora=True)
    scorer=cold_after_vllm()
    trainer=OnlineTrainer(cp)
    verify_restored(trainer,cp,state,audit=smoke or origin==750)
    train,golds=train_inputs()
    base=base_fingerprint(trainer.model) if smoke else None
    stamp=dict(pid=os.getpid(),time_ns=time.time_ns(),phase=phase,step=state['step'],version=state['version'],
               restored_checkpoint=sha(cp/'SHA256.json'),restored_adapter=state['adapter_digest'],
               optimizer_identity=optimizer_identity(trainer) if smoke or origin==750 else None,scorer=scorer,base=base)
    if origin==750:
        stamp['r6_restore']=dict(parent_sha256=digest(identity['r6_parent']),course_sha256=digest(state['course']),
                                 checked_optimizer_and_rng=True)
    write(out/'starts'/f"{stamp['time_ns']}.json",stamp)
    loaded=None
    if phase=='smoke-resume':
        first=read(entry/'receipt.json')
        require(first['process']!=stamp['pid'] and first['optimizer_after']==stamp['optimizer_identity'] and
                first['base']==base,'smoke restart must recover same optimizer/weights in a new process')
        import random
        python_state=random.getstate()
        try:
            with torch.random.fork_rng(devices=[0]):
                cycle=verify_adapter_cycle(engine,trainer,a_version=parent_version,a_path=parent_cp/'adapter',b_version=state['version'],
                                           b_path=cp/'adapter',probe_rows=probes,cold_references=refs,
                                           attempt_directory=out/'qualification_attempts')
        finally:
            random.setstate(python_state)
        write(out/'adapter-cycle.json',cycle)
        loaded=state['version']
    planned=int(os.environ['RSI_LAST_GENERATION'])
    while state['generation']<=planned:
        started=time.monotonic()
        start_unix=time.time()
        sync=0.
        if loaded!=state['version']:
            t=time.monotonic();engine.load_adapter(state['version'],cp/'adapter')
            sync=time.monotonic()-t;loaded=state['version']
        if state['offset']==2000:
            if not transition(out,engine,trainer,state,baseline,planned):return
            continue
        require(len(state['course'])==2000 and state['offset']%16==0,'invalid course position')
        step=state['step'];gen=state['generation'];segment=state['course'][state['offset']:state['offset']+16]
        selected=[train[x['family']] for x in segment]
        stage=Path(tempfile.mkdtemp(dir=out,prefix='.attempt-'))
        resources=usage();torch.cuda.reset_peak_memory_stats()
        rows=None
        try:
            take_receipts()
            rows,roll_s,tools_s=engine.generate(selected,GROUP,generation=gen,step=step,label='train',logprobs=True)
            check_tool_channel(rows)
            s=time.monotonic()
            groups,events=graded(rows,selected,golds,state,set(frozen['isolated_train_gold_ids']),engine)
            isolated=training_quarantine(groups,golds,gen,step);state['train_quarantine'].update(isolated)
            score_s=time.monotonic()-s
            io_start=time.monotonic()
            write_traces(stage/'rollouts.jsonl.gz',({k:v for k,v in r.items() if k!='problem'} for r in rows))
            trace_write_s=time.monotonic()-io_start
            prior_digest=state['adapter_digest']
            stats=trainer.advance(groups,audit=smoke)
            updated=bool(stats['mixed_groups'])
            adapter=adapter_digest(trainer.model)
            if smoke:require(updated and stats['norm']>0 and adapter!=prior_digest and base_fingerprint(trainer.model)==base,
                             'smoke requires a real nonzero LoRA-only update')
            update_states(state['family_states'],groups,gen,loaded,updated)
            state.update(step=step+1,offset=state['offset']+16,version=loaded+int(updated),adapter_digest=adapter)
            calls=[c for r in rows for c in r['tool_calls']]
            metered=[v for c in calls for v in [*c.get('attempts',[]),c] if v.get('code_executed',True)]
            metered.extend(v for r in rows if r['infra_fault'] for v in r['infra_fault'].get('attempts',[]))
            tool_cost=dict(attempts=len(metered),container_cpu_s=sum((v.get('container_cpu_seconds') or 0) for v in metered),
                    missing_cgroup_cpu=sum(v.get('container_cpu_seconds') is None for v in metered),
                    max_container_memory_bytes=max((v.get('container_memory_peak_bytes') or 0 for v in metered),default=0))
            receipt=dict(pre_step=step,post_step=step+1,generation=gen,process=os.getpid(),start_unix=start_unix,
                    policy_version_before=loaded,policy_version_after=state['version'],adapter_before=prior_digest,adapter_after=adapter,
                    optimizer_after=optimizer_identity(trainer) if smoke else None,base=base,updated=updated,train=stats,
                    course=segment,scorer_events=events,scorer_receipts=take_receipts(),train_quarantine=isolated,
                    rollout_seconds=roll_s,sandbox_wall_s=tools_s,schedule=engine.last_schedule,trace_write_s=trace_write_s,scoring_seconds=score_s,sync_seconds=sync,
                    action_tokens=sum(r['action_tokens'] for r in rows),observation_tokens=sum(r['observation_tokens'] for r in rows),
                    physical_model_tokens=sum(r['sampled_tokens'] for r in rows),discarded_tokens=sum(r['discarded_tokens'] for r in rows),
                    called=sum(bool(r['tool_calls']) for r in rows),multiple=sum(len(r['tool_calls'])>=2 for r in rows),
                    valid_multiturn=sum(r['infra_fault'] is None and r['score']['reward'] is not None and
                        sum(c.get('code_executed',True) for c in r['tool_calls'])>=2 and any(c['status']=='ok' for c in r['tool_calls']) for r in rows),
                    post_feedback_actions=sum(any(s['role']=='model' and s['end']>s['start'] and any(
                        x['role']=='observation' and x['end']<=s['start'] and x['end']>x['start'] for x in r['segments']) for s in r['segments']) for r in rows),
                    call_statuses=dict(Counter(c['status'] for c in calls)),tool_cost=tool_cost,infra_unresolved=sum(bool(r['infra_fault']) for r in rows),
                    server_cpu_before=resources,server_cpu_after=usage(),peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                    peak_reserved_bytes=torch.cuda.max_memory_reserved(),precommit_wall_s=time.monotonic()-started)
            if smoke:
                receipt.update(process_start_ns=stamp['time_ns'],process_start_sha256=sha(out/'starts'/f"{stamp['time_ns']}.json"))
                if phase=='smoke-resume':receipt['adapter_cycle_sha256']=sha(out/'adapter-cycle.json')
            cp=commit(out,stage,trainer,state,receipt)
            write(out/'timing'/f'{step+1:07d}.json',dict(start_unix=start_unix,end_unix=time.time(),step_wall_s=time.monotonic()-started,
                    gpu_reserved_hours=(time.monotonic()-started)/3600))
        except Exception as exc:
            if stage.exists():
                if rows is not None and not (stage/'rollouts.jsonl.gz').exists():
                    write_traces(stage/'uncommitted-rollouts.jsonl.gz',rows)
                write(stage/'ERROR.json',dict(step=step,exception=type(exc).__name__,message=str(exc)[:2000]))
                failed=out/'failed_attempts';failed.mkdir(exist_ok=True);stage.rename(failed/f'{step:07d}-{uuid.uuid4().hex}')
            raise
        print(f"Committed step {state['step']} version {state['version']} rollout={roll_s:.2f}s update={stats['seconds']:.2f}s",flush=True)
        if phase=='smoke-first':return
        if phase=='smoke-resume':
            qualify_committed_smoke(out,identity,baseline)
            return
