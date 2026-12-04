"""On-policy Dr. GRPO. The observation stays in the model input throughout the update."""
from collections import Counter
import math
import time
import torch
from frozen_training import FrozenTrainer
from loss import advantages, objective
from rsi_common import GROUP, MAX_COMPLETION, CONTEXT, digest, require


def reliable_groups(groups):
    require(groups and len({g[0]['question_id'] for g in groups if g})==len(groups),'duplicate or empty family')
    for g in groups:
        require(len(g)==GROUP and all(r['question_id']==g[0]['question_id'] for r in g)
                and sorted(r['draw'] for r in g)==list(range(GROUP)), 'incomplete or mixed G=8 group')
        require(all(r['score']['reward'] in (None,0,1) for r in g),'non-binary math reward')
    return [g for g in groups if all(r['score']['reward'] is not None for r in g)]


def action_targets(base, row, project, device):
    """hidden[j-1] predicts ids[j]; attention includes all observations before j."""
    prompt, completion, mask=row['prompt_ids'],row['token_ids'],row['loss_mask']
    require(prompt and digest(prompt)==row['prompt_token_sha256'] and len(completion)==len(mask)
            and len(completion)<=MAX_COMPLETION and len(prompt)+len(completion)<=CONTEXT
            and all(m in (0,1) for m in mask), 'invalid policy input or action mask')
    positions=[i for i,m in enumerate(mask) if m]
    if not positions:
        empty=torch.empty(0,device=device,dtype=torch.float32)
        return empty,empty
    ids=torch.tensor(prompt+completion,device=device)
    hidden=base.model(input_ids=ids[None,:],use_cache=False).last_hidden_state[0]
    targets=torch.tensor(positions,device=device)+len(prompt)
    return project(base.lm_head,hidden.index_select(0,targets-1),ids.index_select(0,targets))


def old_actions(row):
    values=row['logprobs']
    require(isinstance(values,list) and len(values)==len(row['loss_mask']), 'missing behavior logprobs')
    result=[p for p,m in zip(values,row['loss_mask'],strict=True) if m]
    require(all(isinstance(p,(int,float)) and math.isfinite(p) and p<=1e-5 for p in result),
            'invalid action log probability')
    return result


class PhaseTimers:
    def __init__(self, device):
        self.gpu=torch.device(device).type=='cuda'
        self.spans=[]
    def start(self):
        if not self.gpu:
            return time.monotonic()
        event=torch.cuda.Event(enable_timing=True)
        event.record()
        return event
    def end(self, phase, start):
        self.spans.append((phase,start,self.start()))
    def totals(self):
        if self.gpu:
            torch.cuda.synchronize()
        totals=Counter()
        for phase,start,end in self.spans:
            totals[phase]+=start.elapsed_time(end)/1000 if self.gpu else end-start
        return dict(totals)


class OnlineTrainer(FrozenTrainer):
    def action_logprobs(self,row):
        return action_targets(self.base,row,self.logprobs,self.parameters[0].device)

    def advance(self, groups, *, audit=False):
        started=time.monotonic()
        valid=reliable_groups(groups)
        require(valid,'all training groups unresolved')
        mixed=[g for g in valid if 0<sum(r['score']['reward'] for r in g)<GROUP]
        denominator=len(valid)*GROUP*MAX_COMPLETION
        device=self.parameters[0].device
        timer=PhaseTimers(device)
        agg=torch.zeros(7,device=device)
        tokens=active_tokens=0
        old=[p for g in valid for r in g for p in old_actions(r)]
        self.optimizer.zero_grad(set_to_none=True)
        reference=None
        mixed_ids={g[0]['question_id'] for g in mixed}
        for g in valid if audit else mixed:
            adv=advantages(torch.tensor([r['score']['reward'] for r in g],device=device,dtype=torch.float32))
            for i,r in enumerate(g):
                selected=old_actions(r)
                if not selected:continue
                active=r['question_id'] in mixed_ids  # Binary, mean-centered mixed groups give every draw nonzero advantage.
                timed=timer.start()
                with torch.set_grad_enabled(active):
                    current,entropy=self.action_logprobs(r)
                    behavior=torch.tensor(selected,dtype=torch.float32,device=device)
                    loss,metrics=objective(current,behavior,adv[i],denominator)
                timer.end('forward_s',timed)
                if active:
                    timed=timer.start()
                    loss.backward()
                    timer.end('backward_s',timed)
                    active_tokens+=len(selected)
                agg[:5]+=metrics
                agg[5]+=loss.detach()
                agg[6]+=entropy.detach().sum()
                tokens+=len(selected)
                if reference is None:
                    with torch.no_grad(),self.model.disable_adapter():
                        base,_=self.action_logprobs(r)
                        gap=base-behavior
                        reference=dict(question_id=r['question_id'],tokens=len(selected),
                                       sampled_kl_k3=float((gap.exp()-1-gap).mean()),mean_log_ratio=float(-gap.mean()))
                    require(all(math.isfinite(reference[k]) for k in ('sampled_kl_k3','mean_log_ratio')),
                            'nonfinite reference divergence')
        ratio,clip,kl,absolute,square,loss_total,ent=agg.tolist()
        require(all(math.isfinite(v) for v in agg.tolist()),'nonfinite policy update')
        mae=absolute/tokens if tokens else None
        rmse=math.sqrt(square/tokens) if tokens else None
        if tokens:require(mae<0.12 and rmse<0.5,'old logprob / current policy mismatch before update')
        norm=None
        if mixed:
            require(active_tokens>0,'mixed group has no actions')
            timed=timer.start()
            norm=float(torch.nn.utils.clip_grad_norm_(self.parameters,1.,error_if_nonfinite=True))
            self.optimizer.step()
            timer.end('optimizer_s',timed)
        phases=timer.totals()
        return dict(loss=loss_total,norm=norm,training_tokens=active_tokens,reliable_groups=len(valid),
                    mixed_groups=len(mixed),isolated_groups=len(groups)-len(valid),denominator=denominator,
                    all_correct=sum(all(r['score']['reward']==1 for r in g) for g in valid),
                    all_wrong=sum(all(r['score']['reward']==0 for r in g) for g in valid),
                    entropy=ent/tokens if tokens else None,on_policy_sampled_entropy=-sum(old)/len(old) if old else None,
                    ratio=ratio/tokens if tokens else None,clip_fraction=clip/tokens if tokens else None,
                    behavior_kl=kl/tokens if tokens else None,logprob_abs_gap=mae,logprob_rmse=rmse,
                    reference_drift=reference,phases=phases,seconds=time.monotonic()-started)
