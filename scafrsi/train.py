"""Train one action from its immutable parent with a new LoRA and optimizer."""
import argparse
import random
import shutil
import time
from pathlib import Path

from greedy_core import (
    ACTIONS, BASE, BATCH, EXAMPLES, MICROBATCH, PAD_LENGTH, SEED,
    assert_idle_gpu, candidate_dir, candidate_weights, digest, dump, protocol, read,
    round_dir, rows, sha, tokenizer, weight_manifest,
)


def initialization_digest(parameters):
    import hashlib
    checksum = hashlib.sha256()
    for name, parameter in sorted(parameters.items()):
        checksum.update(name.encode())
        checksum.update(parameter.detach().float().cpu().contiguous().numpy().tobytes())
    return checksum.hexdigest()


def batchify(records, pad):
    import torch

    width = max(row['encoded']['sequence_tokens'] for row in records)
    assert width <= PAD_LENGTH
    ids, labels = [], []
    for record in records:
        row = record["encoded"]
        padding = width - len(row["input_ids"])
        assert padding >= 0 and row["labels"][:row["prompt_tokens"]] == [-100] * row["prompt_tokens"]
        assert row["labels"][row["prompt_tokens"]:] == row["input_ids"][row["prompt_tokens"]:]
        assert row["labels"][-1] == 151643
        ids.append(row["input_ids"] + [pad] * padding)
        labels.append(row["labels"] + [-100] * padding)
    # Right padding cannot affect earlier tokens in causal attention. An omitted
    # padding attention mask is equivalent for the supervised positions.
    return {
        "input_ids": torch.tensor(ids, device="cuda", dtype=torch.long),
        "labels": torch.tensor(labels, device="cuda", dtype=torch.long),
    }


def train(number, action, smoke):
    report = candidate_dir(number, action)
    checkpoint = candidate_weights(number, action)
    done_path = report / ("smoke.json" if smoke else "train.json")
    if done_path.exists():
        return
    physical_gpu = assert_idle_gpu()
    import numpy as np
    import torch
    from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
    from transformers import AutoModelForCausalLM, get_linear_schedule_with_warmup

    spec = protocol()
    config = spec["training"]
    supply = read(round_dir(number) / "supply.json")
    assert action in supply["available_actions"]
    path = report / "training_data.jsonl.gz"
    data_sha = sha(path)
    assert data_sha == supply["actions"][action]["sha256"]
    records = rows(path)
    assert len(records) == EXAMPLES
    planned_tokens = sum(row["encoded"]["supervised_tokens"] for row in records)
    parent = read(round_dir(number - 1) / "lineage.json")
    assert weight_manifest(parent["model_path"]) == parent["weights"]
    seed = SEED + number
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True, warn_only=False)
    model = AutoModelForCausalLM.from_pretrained(
        parent["model_path"], local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).cuda()
    assert not hasattr(model, "peft_config")
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(
        task_type="CAUSAL_LM", r=config["r"], lora_alpha=config["alpha"],
        lora_dropout=config["dropout"], target_modules=config["target_modules"], bias="none",
    ))
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    parameters = {name: param for name, param in model.named_parameters() if param.requires_grad}
    assert parameters and all("lora_" in name and param.dtype == torch.float32 for name, param in parameters.items())
    assert all(torch.count_nonzero(param) == 0 for name, param in parameters.items() if "lora_B" in name)
    initial = initialization_digest(parameters)
    tok = tokenizer()
    opt = torch.optim.AdamW(
        list(parameters.values()), lr=config["lr"], weight_decay=config["weight_decay"],
        betas=tuple(config["betas"]), eps=config["eps"],
    )
    updates = 1 if smoke else config["optimizer_calls"]
    scheduler = get_linear_schedule_with_warmup(opt, 0 if smoke else config["warmup_steps"], updates)
    identity = digest([spec["sha256"], data_sha, parent["identity"], number, action])
    state_path = checkpoint / "training_state.pt"
    completed = []
    if state_path.exists() and not smoke:
        state = torch.load(state_path, map_location="cpu", weights_only=False)
        assert state["identity"] == identity
        set_peft_model_state_dict(model, state["adapter"])
        opt.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        torch.set_rng_state(state["rng_cpu"])
        torch.cuda.set_rng_state_all(state["rng_cuda"])
        completed = state["steps"]
        del state
    started = time.monotonic()
    model.train()
    for step in range(len(completed), updates):
        sample = records[:MICROBATCH] if smoke else records[step * BATCH:(step + 1) * BATCH]
        denominator = sum(row["encoded"]["supervised_tokens"] for row in sample)
        opt.zero_grad(set_to_none=True)
        loss_sum = 0.0
        dense_positions = 0
        tick = time.monotonic()
        for offset in range(0, len(sample), MICROBATCH):
            micro = sample[offset:offset + MICROBATCH]
            batch = batchify(micro, tok.pad_token_id)
            dense_positions += batch["input_ids"].numel()
            tokens = sum(row["encoded"]["supervised_tokens"] for row in micro)
            assert int((batch["labels"] != -100).sum()) == tokens
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model(**batch, use_cache=False).loss
            assert torch.isfinite(loss)
            (loss * tokens / denominator).backward()
            loss_sum += float(loss.detach()) * tokens / denominator
        grad = torch.nn.utils.clip_grad_norm_(list(parameters.values()), 1.0)
        assert torch.isfinite(grad) and float(grad) > 0
        assert all(param.grad is None for param in model.parameters() if not param.requires_grad)
        lr = opt.param_groups[0]["lr"]
        opt.step()
        scheduler.step()
        torch.cuda.synchronize()
        completed.append({
            "step": step + 1, "loss": loss_sum, "gradient_norm": float(grad), "lr": lr,
            "supervised_tokens": denominator, "rows": len(sample), "dense_positions": dense_positions,
            "seconds": time.monotonic() - tick, "gpu": physical_gpu,
        })
        if not smoke:
            checkpoint.mkdir(parents=True, exist_ok=True)
            state = {
                "identity": identity, "steps": completed,
                "adapter": {name: tensor.cpu() for name, tensor in get_peft_model_state_dict(model).items()},
                "optimizer": opt.state_dict(), "scheduler": scheduler.state_dict(),
                "rng_cpu": torch.get_rng_state(), "rng_cuda": torch.cuda.get_rng_state_all(),
            }
            temporary = state_path.with_suffix(".tmp")
            torch.save(state, temporary)
            temporary.replace(state_path)
        print("TRAIN", number, action, step + 1, "/", updates, flush=True)
    final = initialization_digest(parameters)
    assert final != initial
    result = {
        "all_passed": True, "smoke_only": smoke, "gpu": physical_gpu, "seed": seed,
        "parent": parent, "training_data_sha256": data_sha, "train_identity": identity,
        "initial_adapter_sha256": initial, "final_adapter_sha256": final,
        "optimizer_calls": len(completed), "nonzero_lr_calls": sum(row["lr"] > 0 for row in completed),
        "supervised_tokens": sum(row["supervised_tokens"] for row in completed),
        "rows": sum(row["rows"] for row in completed), "steps": completed,
        "dense_positions": sum(row["dense_positions"] for row in completed),
        "this_process_seconds": time.monotonic() - started,
        "optimizer_step_seconds": sum(row["seconds"] for row in completed),
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
    }
    if not smoke:
        assert result["supervised_tokens"] == planned_tokens and result["rows"] == EXAMPLES
        model.save_pretrained(checkpoint / "adapter", safe_serialization=True)
        result["state_sha256"] = sha(state_path)
    dump(done_path, result)


def export(number, action):
    report = candidate_dir(number, action)
    checkpoint = candidate_weights(number, action)
    if (report / "export.json").exists():
        return
    gpu = assert_idle_gpu()
    import torch
    from peft import PeftModel
    from safetensors import safe_open
    from transformers import AutoModelForCausalLM

    start = time.monotonic()
    training = read(report / "train.json")
    assert training["all_passed"] and not training["smoke_only"]
    parent = training["parent"]
    assert weight_manifest(parent["model_path"]) == parent["weights"]
    base = AutoModelForCausalLM.from_pretrained(
        parent["model_path"], local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).cuda()
    model = PeftModel.from_pretrained(base, checkpoint / "adapter").eval().float()
    records = rows(report / "training_data.jsonl.gz")[:2]
    ids = [torch.tensor([row["encoded"]["input_ids"]], device="cuda") for row in records]

    def logits(module):
        with torch.inference_mode():
            return [module(input_ids=seq, use_cache=False).logits[0, -16:].float().cpu() for seq in ids]

    before = logits(model)
    merged = model.merge_and_unload(safe_merge=True).eval()
    after = logits(merged)
    checks = []
    for left, right in zip(before, after, strict=True):
        diff = (left - right).abs()
        checks.append({"max": float(diff.max()), "mean": float(diff.mean()),
                       "top1": float((left.argmax(-1) == right.argmax(-1)).float().mean())})
    assert all(row["max"] < .005 and row["mean"] < 1e-4 and row["top1"] >= .999 for row in checks), checks
    merged.to(dtype=torch.bfloat16)
    merged.config.use_cache = True
    target = checkpoint / "merged"
    merged.save_pretrained(target, safe_serialization=True, max_shard_size="2GB")
    tokenizer().save_pretrained(target)
    shutil.copyfile(BASE / "generation_config.json", target / "generation_config.json")
    expected = merged.state_dict()
    saved_names = set()
    for file in sorted(target.glob("*.safetensors")):
        with safe_open(file, framework="pt", device="cpu") as stream:
            for name in stream.keys():
                assert name not in saved_names
                assert torch.equal(stream.get_tensor(name), expected[name].cpu()), name
                saved_names.add(name)
    # Qwen's tied embedding is serialized only once.
    omitted = set(expected) - saved_names
    assert omitted <= {"lm_head.weight"} and (
        not omitted or torch.equal(expected["lm_head.weight"], expected["model.embed_tokens.weight"])
    ), omitted
    weights = weight_manifest(target)
    dump(report / "export.json", {
        "all_passed": True, "gpu": gpu, "seconds": time.monotonic() - start,
        "fp32_merge_checks": checks, "exact_saved_tensors": len(saved_names),
        "tied_omissions": sorted(omitted), "model_path": str(target), "weights": weights,
        "identity": digest(weights), "parent_identity": parent["identity"],
        "adapter_sha256": sha(checkpoint / "adapter/adapter_model.safetensors"),
        "state_sha256": training["state_sha256"], "training_data_sha256": training["training_data_sha256"],
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["smoke", "train", "export"])
    parser.add_argument("round", type=int)
    parser.add_argument("action", choices=ACTIONS)
    args = parser.parse_args()
    if args.mode == "export":
        export(args.round, args.action)
    else:
        train(args.round, args.action, args.mode == "smoke")
