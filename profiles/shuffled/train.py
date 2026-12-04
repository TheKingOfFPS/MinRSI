"""Continuous M0-initialized single-A100 Dr. GRPO lineage."""
import argparse
import collections
from contextlib import contextmanager
import fcntl
import importlib.metadata
import math
import os
from pathlib import Path
import random
import shutil
import tempfile
import time
import uuid

from rsi_common import (GROUP, MAX_COMPLETION, ROOT_MODEL, MODEL, ROOT, SEED, STUDY,
                    TARGETS, TOKENIZER, digest, jsonl, read, require, sha, unique, write, write_rows)
from early_stop import assess
from first_batch import verify as verify_first_batch
from engine import GenerationEngine, verify_gpu
from evaluation import generate_unified, measure_passk, save_eval, score_outputs
from prepare import eligibility
from reward_assignment import assign, frozen_course, validate_position
from occupancy import Occupancy
from reward import evaluate
from scoring_policy import training_quarantine

FAMILIES_PER_STEP = 16
SMOKE_FAMILIES = 64


def files(directory):
    return {str(p.relative_to(directory)):sha(p) for p in sorted(directory.rglob("*")) if p.is_file()}




@contextmanager
def lock(directory):
    directory.mkdir(parents=True,exist_ok=True)
    with (directory/".writer.lock").open("a") as stream:
        fcntl.flock(stream,fcntl.LOCK_EX|fcntl.LOCK_NB)
        yield


def adapter_digest(model):
    import hashlib
    import torch

    h = hashlib.sha256()
    for name,p in model.named_parameters():
        if p.requires_grad:
            h.update(name.encode())
            h.update(p.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def base_fingerprint(model):
    import hashlib
    import torch
    h = hashlib.sha256()
    for name,p in model.named_parameters():
        if not p.requires_grad:
            h.update(name.encode())
            h.update(p.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


class Trainer:
    def __init__(self, checkpoint=None):
        import torch
        from transformers import AutoModelForCausalLM
        from peft import LoraConfig, PeftModel, get_peft_model
        torch.manual_seed(SEED)
        random.seed(SEED)
        base = AutoModelForCausalLM.from_pretrained(ROOT/MODEL, dtype=torch.bfloat16,
            local_files_only=True, attn_implementation="sdpa").to("cuda")
        base.config.use_cache = False
        self.base = base
        self.model = (PeftModel.from_pretrained(base, checkpoint/"adapter", is_trainable=True) if checkpoint else
            get_peft_model(base, LoraConfig(r=32,lora_alpha=64,lora_dropout=0,target_modules=TARGETS,
                                          bias="none",task_type="CAUSAL_LM")))
        self.model.train()
        self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
        self.model.enable_input_require_grads()
        self.parameters = [p for name,p in self.model.named_parameters() if p.requires_grad]
        require(self.parameters and all("lora_" in n for n,p in self.model.named_parameters() if p.requires_grad),
                "unintended trainable parameters")
        self.optimizer = torch.optim.AdamW(self.parameters,lr=1e-5,betas=(0.9,0.95),weight_decay=0)
        if checkpoint:
            restored = torch.load(checkpoint/"state.pt",map_location="cpu",weights_only=False)
            self.optimizer.load_state_dict(restored["optimizer"])
            torch.set_rng_state(restored["torch_rng"])
            torch.cuda.set_rng_state(restored["cuda_rng"])
            random.setstate(restored["python_rng"])

    def logprobs(self, head, hidden, target):
        import torch
        from torch.utils.checkpoint import checkpoint

        def output(chunk, ids):
            logp = head(chunk).float().log_softmax(-1)
            chosen = logp.gather(-1,ids[:,None]).squeeze(-1)
            with torch.no_grad():
                entropy = -(logp.exp()*logp).sum(-1)
            return chosen, entropy
        projected = [checkpoint(output,h,y,use_reentrant=False) if torch.is_grad_enabled() else output(h,y)
                     for h,y in zip(hidden.split(96),target.split(96),strict=True)]
        return tuple(torch.cat(t) for t in zip(*projected,strict=True))

    def forward(self, prompt, completion):
        import torch
        ids = torch.tensor(prompt+completion,device="cuda")[None,:]
        hidden = self.base.model(input_ids=ids,use_cache=False).last_hidden_state[0]
        start = len(prompt)-1
        selected = hidden[start:start+len(completion)]
        return self.logprobs(self.base.lm_head, selected, ids[0,len(prompt):])

    def advance(self, groups, engine, audit_probabilities):
        import torch
        from loss import advantages, objective

        from ratio_diagnostics import EDGES, count_ratios, summarize
        device = self.parameters[0].device
        ratio_counts = torch.zeros(len(EDGES)+5,device=device,dtype=torch.long)
        tick = time.monotonic()
        valid = [group for group in groups if all(row["score"]["reward"] is not None for row in group)]
        mixed = [group for group in valid if 0 < sum(row["score"]["reward"] for row in group) < GROUP]
        denominator = len(valid)*GROUP*MAX_COMPLETION
        metrics = torch.zeros(5,device=device)
        entropy_total = torch.zeros((),device=device)
        sampled_entropy = [-p for group in valid for row in group for p in row["logprobs"]]
        reference_drift = None
        n = tokens = 0
        loss_total = torch.zeros((),device=device)
        self.optimizer.zero_grad(set_to_none=True)
        measured = valid if audit_probabilities else mixed
        for group in measured:
            rewards = torch.tensor([row["score"]["reward"] for row in group],device=device)
            adv = advantages(rewards.float())
            for i, row in enumerate(group):
                completion = row["token_ids"]
                if not completion:
                    continue
                prompt = engine.encode(row["problem"],MAX_COMPLETION)
                require(row["prompt_token_sha256"]==digest(prompt) and len(completion)<=MAX_COMPLETION,
                        "prompt mismatch during optimizer input")
                active = bool(adv[i] != 0)
                with torch.set_grad_enabled(active):
                    current, entropy = self.forward(prompt,completion)
                    behavior = torch.tensor(row["logprobs"],device=device)
                    loss, measurements = objective(current,behavior,adv[i],denominator)
                    require(bool(torch.isfinite(loss)) and bool(torch.isfinite(measurements).all()),
                            "non-finite Dr. GRPO loss or importance ratio")
                    if active:
                        loss.backward()
                        tokens += len(completion)
                    ratio_counts += count_ratios(current,behavior,adv[i])
                    metrics += measurements
                    n += len(completion)
                    loss_total += loss.detach()
                    entropy_total += entropy.detach().sum()
                if reference_drift is None:
                    with torch.no_grad(), self.model.disable_adapter():
                        reference, _ = self.forward(prompt,completion)
                        gap = reference - behavior
                        reference_drift = dict(tokens=len(completion), question_id=row["question_id"],
                            sampled_kl_k3=float((gap.exp()-1-gap).mean()),
                            mean_log_ratio=float(-gap.mean()))
                    require(all(math.isfinite(reference_drift[k]) for k in ("sampled_kl_k3","mean_log_ratio")),
                            "non-finite sampled KL to R0")
        r, clipped, kl, abs_gap, sq_gap = metrics.tolist()
        absolute_gap = abs_gap/n if n else None
        rmse = math.sqrt(sq_gap/n) if n else None
        if n:
            require(absolute_gap<0.12 and rmse<0.5,"vLLM vs trainer log probabilities diverge")
        grad = None
        if mixed:
            require(tokens > 0, "mixed rewards contained no usable completion tokens")
            grad = float(torch.nn.utils.clip_grad_norm_(self.parameters,1.0,error_if_nonfinite=True))
            self.optimizer.step()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        return dict(ratio_diagnostics=summarize(ratio_counts),loss=float(loss_total),norm=grad,training_tokens=tokens,reliable_groups=len(valid),
                    mixed_groups=len(mixed),all_correct=sum(all(r["score"]["reward"]==1 for r in g) for g in valid),
                    all_wrong=sum(all(r["score"]["reward"]==0 for r in g) for g in valid),
                    isolated_groups=len(groups)-len(valid),denominator=denominator,
                    entropy=float(entropy_total)/n if n else None,
                    on_policy_sampled_entropy=sum(sampled_entropy)/len(sampled_entropy) if sampled_entropy else None,
                    reference_drift=reference_drift, ratio=r/n if n else None,
                    clip_fraction=clipped/n if n else None,behavior_kl=kl/n if n else None,
                    logprob_abs_gap=absolute_gap,logprob_rmse=rmse,
                    seconds=time.monotonic()-tick)

    def save(self, directory):
        import torch
        self.model.save_pretrained(directory/"adapter",safe_serialization=True)
        torch.save(dict(optimizer=self.optimizer.state_dict(),torch_rng=torch.get_rng_state(),
                        cuda_rng=torch.cuda.get_rng_state(),python_rng=random.getstate()),directory/"state.pt")


def keep_checkpoint(out, trainer, state, permanent=False):
    position = state["step"]
    zone = out/("generations" if permanent else "resume")
    zone.mkdir(parents=True,exist_ok=True)
    final = zone/(f"R{state['generation']:02d}" if permanent else f"step-{position:07d}-{uuid.uuid4().hex[:8]}")
    if final.is_dir():
        manifest = final/"SHA256.json"
        require(read(final/"progress.json")==state and all(
            sha(final/name)==checksum for name,checksum in read(manifest).items()),
            "existing generation checkpoint conflicts with current state")
        write(out/"LATEST.json",dict(path=str(final.relative_to(out)),hash=sha(manifest)))
        return final
    with tempfile.TemporaryDirectory(dir=zone,prefix=".stage-") as staging:
        temp = Path(staging)/"snapshot"
        temp.mkdir()
        trainer.save(temp)
        write(temp/"progress.json",state)
        hashes = files(temp)
        write(temp/"SHA256.json",hashes)
        os.rename(temp,final)
    write(out/"LATEST.json",dict(path=str(final.relative_to(out)),hash=sha(final/"SHA256.json")))
    if not permanent:
        for p in zone.glob("step-*"):
            if p != final:
                shutil.rmtree(p)
    return final


def read_checkpoint(out):
    if not (out/"LATEST.json").is_file():
        return None,None
    current = read(out/"LATEST.json")
    path = out/current["path"]
    require(sha(path/"SHA256.json")==current["hash"], "checkpoint manifest changed")
    for name, checksum in read(path/"SHA256.json").items():
        require(sha(path/name)==checksum, f"checkpoint digest mismatch {name}")
    return path,read(path/"progress.json")


def apply_disposition(out, checkpoint, state, approval):
    hold = out/"HOLD.json"
    decision = (state or {}).get("decision") or {}
    if not hold.is_file() and not decision.get("pause"):
        require(approval is None,"disposition requires a paused run")
        return
    manifest = sha(checkpoint/"SHA256.json") if checkpoint else None
    incident = sha(hold) if hold.is_file() else digest(decision)
    require(approval and approval.is_file(), "paused lineage needs explicit human disposition")
    authorization = read(approval)
    require(authorization.get("authorize")=="resume_paused_rsi_formal" and
            authorization.get("checkpoint_manifest_sha256")==manifest and
            authorization.get("incident_sha256")==incident and
            isinstance(authorization.get("reason"),str) and authorization["reason"].strip(),
            "human disposition does not match checkpoint and incident")
    archive=out/"dispositions"/(digest(authorization)+".json")
    write(archive,dict(authorization=authorization,decision=decision,
                       hold=read(hold) if hold.is_file() else None))
    if state and decision.get("pause"):
        if decision["level"]=="engineering_stop" and not state["evaluated"]:
            failed_eval=out/"evaluation"/f"R{state['generation']:02d}"
            if failed_eval.is_dir():
                failed_eval.rename(out/"dispositions"/(incident+".incomplete-evaluation"))
            state["decision"]=decision.get("prior_decision")
        else:
            state["decision"]=dict(decision,pause=False,human_resume=sha(archive))
    if hold.is_file():
        hold.rename(out/"dispositions"/(incident+".hold.json"))


def train_inputs():
    inp = STUDY/"inputs"
    by_family = unique(jsonl(inp/"train_prompts.jsonl.gz"),"family")
    golds = unique(jsonl(inp/"train_gold.jsonl.gz"),"id")
    require({row["id"] for row in by_family.values()} == set(golds), "train Gold dataset mismatch")
    return by_family, golds


def scored_groups(rollouts, selected, golds, version, generation, step, bad):
    indexed = unique(selected,"id")
    grouped = collections.defaultdict(list)
    payloads = []
    for row in rollouts:
        q = indexed[row["question_id"]]
        d = row["draw"]
        require(0<=d<GROUP and row["id"]==f"{q['id']}::{generation}:{step}:train:{d}"
                and row["policy_version"]==version, "stale or unmatched rollout")
        gold = golds[q["id"]]
        require(q["family"]==gold["family"] and gold["problem_sha"]==digest(q["problem"]),
                "Train reward identity mismatch")
        if q["id"] not in bad:
            payloads.append(dict(id=row["id"],problem=q["problem"],answer=gold["answer"],
                                 kind=gold["kind"],generation=row["generation"],
                                 finish_reason=row["finish_reason"]))
        grouped[q["id"]].append(dict(row,family=q["family"],problem=q["problem"]))
    require(set(grouped)==set(indexed) and len(rollouts)==GROUP*len(selected),"rollout grouping mismatch")
    require(all(sorted(row["draw"] for row in g)==list(range(GROUP)) for g in grouped.values()), "incomplete group")
    verdicts,events = evaluate(payloads) if payloads else ([],[])
    verdicts = unique(verdicts,"id")
    for group in grouped.values():
        for row in group:
            row["score"] = verdicts.get(row["id"]) if row["question_id"] not in bad else dict(
                id=row["id"],status="system_fault",reward=None,reason="known_unreliable_gold")
            require(row["score"] and row["score"]["id"]==row["id"], "missing or wrong reward")
    return [grouped[q["id"]] for q in selected],events


def evaluate_generation(engine, out, generation, step, *, adapter=True):
    inp = STUDY/"inputs"
    prompts = unique(jsonl(inp/"audit_prompts.jsonl.gz"),"id")
    gold = unique(jsonl(inp/"audit_gold.jsonl.gz"),"id")
    mapping = unique(jsonl(inp/"audit_mapping.jsonl.gz"),"id")
    require(set(prompts)==set(gold)==set(mapping), "Unified Audit dataset binding mismatch")
    rows,elapsed = generate_unified(engine,prompts,generation,step,use_adapter=adapter,progress=True)
    scored,events = score_outputs(rows,prompts,gold)
    prior_folder = STUDY/"r0" if generation==1 else out.parent/f"R{generation-1:02d}"
    prior = {x["question_id"]:x["score"]["reward"] for x in jsonl(prior_folder/"scored.jsonl.gz")}
    seen = {key for key,v in prior.items() if v==1}
    for j in range(generation-1):
        folder = STUDY/"r0" if j==0 else out.parent/f"R{j:02d}"
        seen.update(x["question_id"] for x in jsonl(folder/"scored.jsonl.gz") if x["score"]["reward"]==1)
    save_eval(out,scored,mapping,dict(mode="online_eval",gpu_seconds=elapsed,events=events,
              root_model=ROOT_MODEL, step=step, max_completion=MAX_COMPLETION),prior,seen)
    measure_passk(engine,out,prompts,gold,generation,step,use_adapter=adapter)


def update_states(states, groups, generation, version, updated):
    moment = time.time()
    for group in groups:
        family = group[0]["family"]
        state = states[family]
        if any(row["score"]["reward"] is None for row in group):
            continue
        k = sum(row["score"]["reward"] for row in group)
        ever = state["ever"] or k>0
        states[family] = dict(source="online_rl", generation=generation, model=f"{ROOT_MODEL}:{version}",
                             observation_time=moment, correct=k, draws=GROUP,reliable_rewards=GROUP,
                             ever=ever, observations=state["observations"]+1,
                             sft_exposure=state["sft_exposure"],
                             rl_exposure=state["rl_exposure"]+int(0<k<GROUP and updated),
                             eligible=eligibility(k,GROUP,ever))


def finish_generation(out, trainer, state, engine, frozen):
    if not state["evaluated"]:
        generation = state["generation"]
        target = out/"evaluation"/f"R{generation:02d}"
        b0 = read(STUDY/"r0/summary.json")
        evaluate_generation(engine,target,generation,state["step"])
        summary = read(target/"summary.json")
        require(summary["n"] == b0["n"] == frozen["denominator"], "Unified Audit denominator drift")
        decision = assess(b0["correct"], b0["n"], state["scores"], summary["correct"],
                          summary["unknown"], state["decision"])
        if decision["performance_alarm"]:
            print(f"PERFORMANCE_ALARM generation={generation} range={decision['correct_range']} levels={decision['performance_level_range']}", flush=True)
        if decision["level"] == "engineering_stop":
            decision["prior_decision"] = state["decision"]
            write(target/"EARLY_STOP.json", decision)
            state["decision"] = decision
            keep_checkpoint(out, trainer, state)
            return
        write(target/"EARLY_STOP.json", decision)
        state["decision"] = decision
        state["scores"].append(decision["correct_range"])
        state["evaluated"] = True
    keep_checkpoint(out,trainer,state,permanent=True)


def execute(args, frozen):
    import torch

    smoke = args.mode == "smoke"
    out = STUDY/"runs"/("acceptance_smoke" if smoke else "formal")
    width = SMOKE_FAMILIES if smoke else 2000
    schedule = read(STUDY/"inputs/historical_course.json")
    spec = frozen["reward_assignment"]
    with lock(out), Occupancy(out,args.gpu) as occupancy:
        binding = digest([frozen,read(STUDY/"runtime.json"),args.mode,
                          {p.name:sha(p) for p in STUDY.glob("*.py")}])
        checkpoint,state = read_checkpoint(out)
        require(bool(checkpoint) == args.resume, "use --resume exactly when a checkpoint exists")
        if checkpoint:
            require(state["binding"]==binding,"run binding changed")
        if state is not None:
            validate_position(state,schedule)
        apply_disposition(out,checkpoint,state,args.disposition)
        if state and state["step"]:
            first_receipt = out/"FIRST_BATCH_GPU_ACCEPTANCE.json"
            if state["step"] == 1 and not first_receipt.is_file():
                verify_first_batch(out,state,checkpoint,schedule,spec,args.gpu)
            first = read(first_receipt)
            require(first["status"]=="PASS" and first["binding"]==binding and first["gpu"]==args.gpu
                    and first["receipt_sha256"]==sha(out/"updates/0000000/receipt.json"), "first GPU acceptance differs")
        occupancy.begin(state["generation"] if state else 1)
        engine = GenerationEngine(args.gpu,allow_lora=True)
        by_family,golds = train_inputs()
        if state is None:
            prior = read(STUDY/"inputs/prior_state.json")
            first = frozen_course(schedule,prior,1)[:width]
            if smoke:
                longest = max(by_family,key=lambda family:len(engine.encode(by_family[family]["problem"],MAX_COMPLETION)))
                if longest not in {r["family"] for r in first}:
                    first[-1] = dict(family=longest,role="context_control",actual_role="context_control",state=prior[longest])
            state = dict(step=0,offset=0,generation=1,version=0,course=first,
                         family_states=prior,scores=[],decision=None,evaluated=False,binding=binding,
                         train_quarantine={})
        trainer = Trainer(checkpoint)
        original_base = base_fingerprint(trainer.model) if smoke else None
        original_adapter = adapter_digest(trainer.model) if smoke else None
        require(checkpoint is None or state["adapter_digest"]==adapter_digest(trainer.model),
                "loaded adapter does not match saved state")
        if smoke and checkpoint:
            require(trainer.optimizer.state and max(float(v["step"]) for v in trainer.optimizer.state.values())==state["version"],
                    "AdamW step does not match restored policy")
        write(out/f"start-{state['step']:07d}.json",dict(resume=bool(checkpoint), step=state["step"],
              version=state["version"],adapter=original_adapter,base=original_base,
              engine_init_seconds=engine.init_seconds,uuid=args.gpu,
              adam_step=max((int(v["step"]) for v in trainer.optimizer.state.values()),default=0)))
        initial_step = state["step"]
        with tempfile.TemporaryDirectory(prefix="rsi-rollout-adapter-",dir=os.environ.get("TMPDIR")) as scratch:
            adapter_dir = Path(scratch)
            loaded = None
            while state["generation"] <= (1 if smoke else args.generations):
                generation = state["generation"]
                if state["offset"]==width:
                    if smoke:
                        require(base_fingerprint(trainer.model)==original_base,"frozen base weights changed")
                        write(out/"COMPLETE.json",dict(root_model=ROOT_MODEL,groups=SMOKE_FAMILIES,
                              final_step=state["step"],final_version=state["version"],
                              final_adapter=adapter_digest(trainer.model),frozen_base=original_base,
                              checkpoint=read(out/"LATEST.json"),gpu_peak_bytes=torch.cuda.max_memory_allocated(),
                              gpu_reserved_peak_bytes=torch.cuda.max_memory_reserved()))
                        return
                    if loaded != state["version"]:
                        trainer.model.save_pretrained(adapter_dir,safe_serialization=True)
                        engine.load_adapter(state["version"],adapter_dir)
                        loaded = state["version"]
                    if not state["evaluated"]:
                        finish_generation(out,trainer,state,engine,frozen)
                    if state["decision"]["pause"] or generation==args.generations:
                        return
                    occupancy.begin(generation+1)
                    state.update(generation=generation+1,offset=0,evaluated=False,
                                 course=frozen_course(schedule,state["family_states"],generation+1))
                    continue
                if smoke and args.steps is not None and state["step"]-initial_step >= args.steps:
                    return
                t0 = time.monotonic()
                step = state["step"]
                segment = state["course"][state["offset"]:state["offset"]+FAMILIES_PER_STEP]
                prompts = [by_family[row["family"]] for row in segment]
                sync = 0.0
                if loaded != state["version"]:
                    begin = time.monotonic()
                    trainer.model.save_pretrained(adapter_dir,safe_serialization=True)
                    engine.load_adapter(state["version"],adapter_dir)
                    sync = time.monotonic()-begin
                    loaded = state["version"]
                if smoke and step==0:
                    a,_ = engine.generate(prompts[:1],1,generation=0,step=0,max_tokens=96,
                                         label="identity",temperature=0,use_adapter=True)
                    b,_ = engine.generate(prompts[:1],1,generation=0,step=0,max_tokens=96,
                                         label="identity",temperature=0,use_adapter=False)
                    require(a[0]["token_ids"]==b[0]["token_ids"],"zero-initialized LoRA changed greedy fixture")
                    write(out/"zero_adapter.json",dict(matched=True,tokens=len(a[0]["token_ids"]),
                                                     digest=digest(a[0]["token_ids"])))
                rollouts,rollout_time = engine.generate(prompts,GROUP,generation=generation,step=step,
                                                         label="train",logprobs=True)
                target = out/"updates"/f"{step:07d}"
                require(not (target/"receipt.json").exists() or state["step"]==step,"unexpected completed update")
                score_start = time.monotonic()
                groups,events = scored_groups(rollouts,prompts,golds,state["version"],generation,step,
                                              set(frozen["isolated_train_gold_ids"]) |
                                              {q["id"] for q in prompts if q["family"] in state["train_quarantine"]})
                permanent_quarantine = training_quarantine(groups, golds, generation, step)
                state["train_quarantine"].update(permanent_quarantine)
                seconds_score = time.monotonic()-score_start
                write_rows(target/"rollouts.jsonl.gz",
                           [{k:v for k,v in r.items() if k!="problem"} for group in groups for r in group])
                previous_adapter = adapter_digest(trainer.model) if smoke or step==0 else None
                optimizer_groups, assignments = assign(groups,generation,step,state["version"],spec)
                write_rows(target/"reward_assignment.jsonl.gz",assignments)
                stats = trainer.advance(optimizer_groups,engine,audit_probabilities=smoke)
                if stats["isolated_groups"] == len(groups) and not smoke:
                    raise RuntimeError("all groups isolated by verifier")
                updated = stats["mixed_groups"]>0
                current_adapter = adapter_digest(trainer.model)
                if smoke and updated:
                    require(stats["norm"]>0 and current_adapter!=previous_adapter,"nonzero update required")
                update_states(state["family_states"],groups,generation,state["version"],updated)
                write(target/"receipt.json",dict(generation=generation,step=step,policy_version=state["version"],
                      rollout_tokens=sum(len(r["token_ids"]) for r in rollouts),train=stats,
                      rollout_seconds=rollout_time,sync_seconds=sync,scoring_seconds=seconds_score,
                      wall_seconds=time.monotonic()-t0,scorer_events=events,
                      previous_adapter=previous_adapter,adapter=current_adapter,
                      peak_training_bytes=torch.cuda.max_memory_allocated(),
                      rollout_sha256=sha(target/"rollouts.jsonl.gz"),
                      assignment_sha256=sha(target/"reward_assignment.jsonl.gz"),
                      train_quarantine=permanent_quarantine, course=segment))
                state.update(step=step+1,offset=state["offset"]+len(segment),
                             version=state["version"]+int(updated),adapter_digest=current_adapter)
                committed = keep_checkpoint(out,trainer,state)
                if step == 0:
                    verify_first_batch(out,state,committed,schedule,spec,args.gpu)
                print(f"STEP {step} generation={generation} version={state['version']} mixed={stats['mixed_groups']} "
                      f"rollout={rollout_time:.1f}s train={stats['seconds']:.1f}s",flush=True)
