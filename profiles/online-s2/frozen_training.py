"""Verbatim training helpers from frozen Text train.py (5d19ef2f), without its top-level scorer import.
The action-specific update is implemented in online_trainer.py. See test_online_trainer.py.
"""
import random
import time
from prepare import eligibility
from rsi_common import GROUP, ROOT_MODEL, MODEL, ROOT, STUDY, TARGETS, digest, jsonl, require, unique
from training_seed import TRAINING_SEED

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

class FrozenTrainer:
    def __init__(self, checkpoint=None):
        import torch
        from transformers import AutoModelForCausalLM
        from peft import LoraConfig, PeftModel, get_peft_model
        torch.manual_seed(TRAINING_SEED)
        random.seed(TRAINING_SEED)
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

    def save(self, directory):
        import torch
        self.model.save_pretrained(directory/"adapter",safe_serialization=True)
        torch.save(dict(optimizer=self.optimizer.state_dict(),torch_rng=torch.get_rng_state(),
                        cuda_rng=torch.cuda.get_rng_state(),python_rng=random.getstate()),directory/"state.pt")

def train_inputs():
    inp = STUDY/"inputs"
    by_family = unique(jsonl(inp/"train_prompts.jsonl.gz"),"family")
    golds = unique(jsonl(inp/"train_gold.jsonl.gz"),"id")
    require({row["id"] for row in by_family.values()} == set(golds), "train Gold dataset mismatch")
    return by_family, golds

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
