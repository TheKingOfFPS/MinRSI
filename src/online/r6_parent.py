"""Read-only import of the evaluated R6 terminal transaction from the pinned source run."""
from pathlib import Path
import os
import re
from rsi_common import read,sha,digest,require
from prepare import course
from online_state import latest,restore,validate_members,R6_FAMILIES
from stage1_gate import R5_MANIFEST

SOURCE='dcd09214cfcbe28f3dc0ef2d75e3379e6c0d0f4a'
RELEASE_SHA='f28b5272945729d1d9c003419eeed94f12aca28cdd350fbe5b793a5203a75d76'
RUN_SHA='08068edf23448ca90248c62977d91969c516f18111ac721e6b7e385d18b39059'

def source_run(branch):
    return Path(os.environ['RSI_R6_RUN']).resolve()

def checked_parent(branch,target,summary_sha):
    require(isinstance(summary_sha,str) and re.fullmatch('[0-9a-f]{64}',summary_sha),'expected independently pinned R06 summary digest')
    src=source_run(branch)
    run=read(src/'RUN.json')
    received=sha(src/'RUN.json')
    target_hash=sha(Path(__file__).resolve().parents[2]/'SHA256SUMS')
    archived=received==RUN_SHA and run.get('release_sha256')==RELEASE_SHA
    reproduced=(run.get('profile')=='online-s1-r6' and run.get('release_sha256')==target_hash)
    require((archived or reproduced) and run.get('mode')=='formal'
            and run['r5_manifest_sha256']==R5_MANIFEST and not (src/'HOLD.json').exists(),
            'wrong or paused R6 source')
    entry=latest(src)
    require(entry is not None and entry.name=='0000750','source must end at R6 step 750')
    cp,state=restore(src,digest(run))
    summary=src/'generations/R06.json'
    require(sha(summary)==summary_sha,'R6 summary digest differs')
    g=read(summary)
    manifest=read(cp/'SHA256.json')
    stored={str(p.relative_to(cp)) for p in cp.rglob('*') if p.is_file() and p!=cp/'SHA256.json'}
    require(stored==set(manifest) and not any(p.is_symlink() for p in cp.rglob('*')),'unsealed checkpoint member')
    terminal=read(entry/'COMMIT.json')
    require({'receipt.json','rollouts.jsonl.gz'}<=terminal['files'].keys(),'terminal update is missing its receipts')
    last=read(entry/'receipt.json')
    require(last['generation']==6 and last['post_step']==750 and last['adapter_after']==state['adapter_digest']
            and last['policy_version_after']==state['version'],'terminal optimizer transaction differs')
    required={'adapter/adapter_model.safetensors','adapter/adapter_config.json','state.pt','progress.json'}
    require(required<=manifest.keys() and g['checkpoint']==cp.name and g['checkpoint_sha256']==sha(cp/'SHA256.json')
            and (state['generation'],state['step'],state['offset'],state['evaluated'])==(6,750,2000,False)
            and (g['generation'],g['step'],g['version'])==(6,750,state['version'])
            and state['r6_schedule_sha256']==R6_FAMILIES and state['r5_parent']==R5_MANIFEST,'wrong terminal checkpoint')
    ev=src/'evaluation/R06'
    require(sha(ev/'COMPLETE.json')==g['evaluation_sha256'],'R6 evaluation differs')
    comp=read(ev/'COMPLETE.json')
    require(comp['identity']==digest([digest(run),state['version'],state['adapter_digest'],6,750,run['baseline_sha256']])
            and {'decisions.json','text/greedy.json','tir/greedy.json'}<=comp['files'].keys(),'evaluation binding differs')
    validate_members(ev,comp['files'])
    decisions=read(ev/'decisions.json')
    progress=src/'generations/R06/progress.json'
    require(sha(progress)==g['progress_sha256'],'evaluated progress differs')
    finished=dict(state,evaluated=True)
    for arm in ('text','tir'):
        d=decisions[arm]['decision']
        require(d==g['decisions'][arm] and d['pause'] is False,'source hard stop or decision differs')
        finished[arm+'_decision']=d
        finished[arm+'_scores']=state[arm+'_scores']+[d['correct_range']]
    require(read(progress)==finished,'evaluated course, history, or checkpoint state differs')
    eligible={k:v for k,v in finished['family_states'].items() if k not in finished['train_quarantine']}
    schedule=course(eligible,7)
    anchor=dict(step=750,version=state['version'],source_commit=SOURCE,source_release_sha256=RELEASE_SHA,
            target_release_sha256=target_hash,run_sha256=received,commit_sha256=sha(entry/'COMMIT.json'),
            summary_sha256=summary_sha,checkpoint_sha256=g['checkpoint_sha256'],state_sha256=manifest['state.pt'],
            adapter_sha256=manifest['adapter/adapter_model.safetensors'],progress_sha256=g['progress_sha256'],
            evaluation_sha256=g['evaluation_sha256'],course_sha256=digest(schedule),
            previous_scores={a:comp['files'][a+'/greedy.json'] for a in ('tir','text')})
    return anchor,cp,dict(finished,generation=7,offset=0,evaluated=False,course=schedule)

def previous_scores(branch,anchor,arm):
    p=source_run(branch)/'evaluation/R06'/arm/'greedy.json'
    require(sha(p)==anchor['previous_scores'][arm],'R6 comparison scores changed')
    return read(p)
