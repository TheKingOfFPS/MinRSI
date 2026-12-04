"""Transaction boundary for R5-derived online learning. A directory rename commits one update."""
from pathlib import Path
import os
import shutil
import tempfile
import uuid
from rsi_common import STUDY, read, write, sha, digest, require
from prepare import course
from stage1_gate import R5_MANIFEST
from training_seed import TRAINING_SEED

R6_FAMILIES=os.environ.get('RSI_R6_FAMILIES','301e358d434c0d15647e2b58d84d5732e30c5fbb334aacd69bf48f081c8d2bbc')


def members(directory):
    return {str(p.relative_to(directory)):sha(p) for p in sorted(directory.rglob('*')) if p.is_file()}


def validate_members(directory, hashes):
    for name,h in hashes.items():
        p=(directory/name).resolve()
        require(p.is_relative_to(directory.resolve()) and not (directory/name).is_symlink() and sha(p)==h,
                f'file digest mismatch: {name}')


def permanent_r5(study=STUDY):
    path=Path(os.environ.get('RSI_R5_PARENT', study/'runs/formal/generations/R05'))
    require(sha(path/'SHA256.json')==R5_MANIFEST,'wrong permanent R5')
    validate_members(path,read(path/'SHA256.json'))
    progress=read(path/'progress.json')
    require((progress['generation'],progress['step'],progress['offset'],progress['version'],progress['evaluated'])
            ==(5,625,2000,625,True),'incomplete R5 progress')
    require(progress.get('training_seed')==TRAINING_SEED,'R5 training seed differs')
    return path,progress


def fork_r5(state,binding):
    eligible={f:v for f,v in state['family_states'].items() if f not in state['train_quarantine']}
    # Source is exclusively R5. This digest independently matches all 125 ordered R6-Text course receipts.
    schedule=course(eligible,6)
    identity=digest([{k:x[k] for k in ('family','role','actual_role')} for x in schedule])
    require(identity==R6_FAMILIES,'R6 family schedule differs from the verified Text control')
    return dict(state,binding=binding,generation=6,offset=0,evaluated=False,course=schedule,
                text_scores=state['scores'],text_decision=state['decision'],
                tir_scores=[],tir_decision=None,r5_parent=R5_MANIFEST,r6_schedule_sha256=identity)


def sync_dir(path):
    fd=os.open(path,os.O_RDONLY|os.O_DIRECTORY)
    try:os.fsync(fd)
    finally:os.close(fd)


def chain_origin(out):
    run=out/'RUN.json'
    parent=read(run).get('r6_parent') if run.is_file() else None
    return (750,parent['commit_sha256']) if parent else (625,R5_MANIFEST)


def latest(out):
    zone=out/'updates'
    if not zone.exists():return None
    numbers=sorted(int(p.name) for p in zone.iterdir() if p.is_dir() and len(p.name)==7 and p.name.isdigit())
    if not numbers:return None
    require(numbers==list(range(chain_origin(out)[0]+1,numbers[-1]+1)),'committed step gap')
    return zone/f'{numbers[-1]:07d}'


def restore(out, binding):
    entry=latest(out)
    require(entry is not None,'no committed update to resume')
    proof=read(entry/'COMMIT.json')
    require(proof['binding']==binding and proof['post_step']==int(entry.name),'wrong checkpoint identity')
    origin,expected_parent=chain_origin(out)
    for step in range(origin+1,int(entry.name)+1):
        path=entry.parent/f'{step:07d}'/'COMMIT.json'
        link=read(path)
        require(link['binding']==binding and link['parent_commit_sha256']==expected_parent
                and link['post_step']==step and link['pre_step']==step-1,'broken commit chain')
        expected_parent=sha(path)
    validate_members(entry,proof['files'])
    checkpoint=out/'checkpoints'/proof['checkpoint']
    require(checkpoint.resolve().parent==(out/'checkpoints').resolve() and sha(checkpoint/'SHA256.json')==proof['checkpoint_sha256'],
            'wrong checkpoint pointer')
    validate_members(checkpoint,read(checkpoint/'SHA256.json'))
    state=read(checkpoint/'progress.json')
    require(state['binding']==binding and state['step']==proof['post_step'] and
            state['adapter_digest']==proof['adapter_digest'] and state['version']==proof['policy_version_after'],
            'checkpoint progress mismatch')
    return checkpoint,state


def commit(out, staging, trainer, state, receipt):
    """Install weights first. Only publishing the update makes them reachable. Ignore orphan attempts on retry."""
    zone=out/'checkpoints'
    zone.mkdir(exist_ok=True)
    updates=out/'updates'
    updates.mkdir(exist_ok=True)
    previous=latest(out)
    origin,anchor=chain_origin(out)
    last=int(previous.name) if previous else origin
    step=state['step']
    require(step==last+1 and receipt['policy_version_before']+int(receipt['updated'])==state['version']
            and receipt['pre_step']==last,'stale or duplicate optimizer transaction')
    with tempfile.TemporaryDirectory(prefix='.saving-',dir=zone) as tmp:
        cp=Path(tmp)/'state'
        cp.mkdir()
        trainer.save(cp)
        write(cp/'progress.json',state)
        write(cp/'SHA256.json',members(cp))
        key=f'step-{step:07d}-{uuid.uuid4().hex}'
        for child in cp.rglob('*'):
            if child.is_file():
                with child.open('rb') as f:os.fsync(f.fileno())
        for child in sorted(cp.rglob('*'),reverse=True):
            if child.is_dir():sync_dir(child)
        sync_dir(cp)
        cp.rename(zone/key)
        sync_dir(zone)
    write(staging/'receipt.json',receipt)
    proof=dict(binding=state['binding'],pre_step=last,post_step=step,policy_version_after=state['version'],
               checkpoint=key,checkpoint_sha256=sha(zone/key/'SHA256.json'),adapter_digest=state['adapter_digest'],
               parent_commit_sha256=sha(previous/'COMMIT.json') if previous else anchor,files=members(staging))
    write(staging/'COMMIT.json',proof)
    sync_dir(staging)
    staging.rename(updates/f'{step:07d}')
    sync_dir(updates)
    sync_dir(out)
    # Only committed rolling states are pruned. Every receipt, rollout, and generation-end state stays addressable.
    if previous is not None and last%125 and last!=origin+1:
        old=read(previous/'COMMIT.json')['checkpoint']
        if (zone/old).is_dir() and (zone/old).resolve().parent==zone.resolve():
            shutil.rmtree(zone/old)
    return zone/key


def optimizer_identity(trainer):
    import hashlib
    import torch
    h=hashlib.sha256()
    blob=trainer.optimizer.state_dict()
    h.update(digest(blob['param_groups']).encode())
    for index,state in sorted(blob['state'].items()):
        for key,value in sorted(state.items()):
            h.update(str((index,key)).encode())
            if isinstance(value,torch.Tensor):
                v=value.detach().contiguous().cpu()
                h.update(str((v.shape,v.dtype)).encode())
                h.update(v.reshape(-1).view(torch.uint8).numpy().tobytes())
            else:h.update(repr(value).encode())
    return h.hexdigest()


def verify_restored(trainer, checkpoint, state, *, audit=False):
    from frozen_training import adapter_digest
    import torch,random
    require(adapter_digest(trainer.model)==state['adapter_digest'],'adapter state restore mismatch')
    steps={int(v['step']) for v in trainer.optimizer.state.values()}
    require(len(trainer.optimizer.state)==len(trainer.parameters) and steps=={state['version']},'AdamW state mismatch')
    for group in trainer.optimizer.param_groups:
        require(group['lr']==1e-5 and tuple(group['betas'])==(.9,.95) and group['weight_decay']==0,'optimizer configuration drift')
    if audit:
        saved=torch.load(checkpoint/'state.pt',map_location='cpu',weights_only=False)
        require(torch.equal(torch.get_rng_state(),saved['torch_rng']) and
                torch.equal(torch.cuda.get_rng_state(),saved['cuda_rng']) and random.getstate()==saved['python_rng'],
                'restored RNG differs')
        now=trainer.optimizer.state_dict()
        require(now['param_groups']==saved['optimizer']['param_groups'],'optimizer param groups differ')
        for i,v in now['state'].items():
            for k,val in v.items():
                require(torch.equal(val.detach().cpu(),saved['optimizer']['state'][i][k]),'optimizer moments differ')
