"""Bind a replicate's formal evaluation to its live adapter and frozen panels."""
import gzip
import hashlib
import json
import os
from pathlib import Path
import struct
import tempfile


SOURCE = "EVAL_SOURCE.json"
COMPLETE = "EVAL_COMPLETE.json"
ARTIFACTS = ("summary.json", "scored.jsonl.gz", "passk_results.json", "sampled.jsonl.gz")


def check(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            f.write((json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode())
            f.flush()
            os.fsync(f.fileno())
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    try:
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def rows(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def adapter_fingerprint(path):
    # Safetensors metadata key ordering and physical tensor ordering can vary between saves.
    # Compare the actual named tensor bytes, dtype, shape, and effective adapter configuration.
    weights = path / "adapter_model.safetensors"
    size = weights.stat().st_size
    tensors = {}
    with weights.open("rb") as stream:
        raw_length = stream.read(8)
        check(len(raw_length) == 8, "invalid adapter tensor header")
        header_length = struct.unpack("<Q", raw_length)[0]
        check(0 < header_length <= min(100_000_000, size-8), "invalid adapter tensor header size")
        header = json.loads(stream.read(header_length))
        start = stream.tell()
        for name, value in header.items():
            if name == "__metadata__":
                continue
            left, right = value["data_offsets"]
            check(0 <= left <= right <= size-start, "invalid adapter tensor data range")
            stream.seek(start+left)
            h = hashlib.sha256()
            remaining = right-left
            while remaining:
                part = stream.read(min(remaining, 1024*1024))
                check(part, "truncated adapter tensor")
                h.update(part)
                remaining -= len(part)
            tensors[name] = (value["dtype"], value["shape"], h.hexdigest())
    check(tensors, "empty adapter tensor file")
    config = read(path / "adapter_config.json")
    # PEFT serializes these membership sets as lists in process-dependent order.
    for key in ("target_modules", "exclude_modules", "modules_to_save"):
        if isinstance(config.get(key), list):
            config[key] = sorted(config[key])
    return digest([config, tensors])


def evaluation_identity(study, state, adapter_dir):
    return {
        "schema": 1, "study": study.name, "training_seed": state["training_seed"],
        "generation": state["generation"], "step": state["step"], "policy_version": state["version"],
        "adapter_digest": state["adapter_digest"], "adapter_fingerprint": adapter_fingerprint(adapter_dir),
        "run_binding": state["binding"], "acceptance_sha256": sha(study / "FINAL_ACCEPTANCE.json"),
        "frozen_sha256": sha(study / "inputs/FROZEN.json"), "passk_panel_sha256": sha(study / "inputs/passk.json"),
    }


def validate_row(row, identity, binding, spec, label, qids, k):
    qid, draw = row["question_id"], row["draw"]
    generation, step = identity["generation"], identity["step"]
    check(qid in qids and type(draw) is int and 0 <= draw < k, "unexpected evaluation panel or draw")
    check(row["id"] == f"{qid}::{generation}:{step}:{label}:{draw}" and
          row["policy_version"] == identity["policy_version"], "evaluation generation, step or policy mismatch")
    scope = [spec["sample_seed"], label] if label == "diagnostic" else [generation, step, label]
    check(row["seed"] == int(digest([*scope, qid])[:8], 16), "evaluation sampling seed mismatch")
    check(row.get("eval_binding_sha256") == binding, "evaluation row has wrong adapter or lineage")
    check(isinstance(row.get("generation"), str) and isinstance(row.get("token_ids"), list) and
          len(row["token_ids"]) <= row["max_completion_tokens"] and 0 < row["prompt_tokens"] and
          row["prompt_tokens"] + row["max_completion_tokens"] <= 4096 and
          isinstance(row.get("prompt_token_sha256"), str) and len(row["prompt_token_sha256"]) == 64,
          "invalid evaluation trajectory")
    return qid, draw


class BoundEvalEngine:
    def __init__(self, engine, identity, spec):
        self.engine = engine
        self.identity = identity
        self.binding_sha256 = digest(identity)
        self.spec = spec

    def validate_batch(self, batch, prompts, k, label):
        qids = {prompt["id"] for prompt in prompts}
        check(len(qids) == len(prompts), "duplicate evaluation request")
        found = {validate_row(row, self.identity, self.binding_sha256, self.spec, label, qids, k)
                 for row in batch}
        check(len(batch) == len(found) == len(qids)*k, "evaluation batch positions are incomplete or duplicated")

    def generate(self, prompts, samples, **kwargs):
        identity = self.identity
        check(kwargs["label"] in ("unified", "diagnostic") and kwargs.get("use_adapter", True) and
              (kwargs["generation"], kwargs["step"]) == (identity["generation"], identity["step"]) and
              self.engine.adapter.lora_int_id-1 == identity["policy_version"], "wrong active evaluation request")
        batch, seconds = self.engine.generate(prompts, samples, **kwargs)
        for row in batch:
            row["eval_binding_sha256"] = self.binding_sha256
        self.validate_batch(batch, prompts, samples, kwargs["label"])
        return batch, seconds


def begin_evaluation(study, directory, state, engine, live_trainer_digest):
    check(live_trainer_digest == state["adapter_digest"] and engine.adapter is not None and
          engine.adapter.lora_int_id-1 == state["version"], "active evaluation adapter does not match checkpoint")
    identity = evaluation_identity(study, state, Path(engine.adapter.lora_path))
    source = directory / SOURCE
    if source.exists():
        check(read(source) == identity, "existing evaluation belongs to a different policy")
    else:
        check(not any((directory / name).exists() for name in (*ARTIFACTS, COMPLETE, "passk_batches")),
              "evaluation directory has unbound artifacts")
        write(source, identity)
    return BoundEvalEngine(engine, identity, read(study / "inputs/passk.json"))


def check_outputs(study, directory, identity):
    spec = read(study / "inputs/passk.json")
    frozen = read(study / "inputs/FROZEN.json")
    check(sha(study / "inputs/audit_prompts.jsonl.gz") == frozen["files"]["audit_prompts.jsonl.gz"] and
          sha(study / "inputs/passk.json") == frozen["files"]["passk.json"], "frozen evaluation panels changed")
    unified_ids = {row["id"] for row in rows(study / "inputs/audit_prompts.jsonl.gz")}
    panel = set(spec["ids"])
    check(len(panel) == len(spec["ids"]) == 48 and panel <= unified_ids and len(unified_ids) == frozen["denominator"],
          "invalid frozen evaluation panels")
    binding = digest(identity)
    def collect(filename, summary_file, label, qids, count):
        result = {}
        report = read(directory / summary_file)
        check(sha(directory / filename) == report["scored_sha256"], "evaluation trajectory checksum differs")
        for row in rows(directory / filename):
            pos = validate_row(row, identity, binding, spec, label, qids, count)
            score = row["score"]
            ev = frozen["evaluation"]
            check(row["max_completion_tokens"] == ev["completion_limits"].get(pos[0], ev["max_completion"]),
                  "evaluation completion budget differs")
            check(pos not in result and score["id"] == row["id"] and score["reward"] in (0, 1, None),
                  "duplicate position or unmatched evaluation score")
            result[pos] = score["reward"]
        check(len(result) == len(qids)*count, "missing evaluation positions")
        return report, result

    audit, rewards = collect("scored.jsonl.gz", "summary.json", "unified", unified_ids, 1)
    check(audit["n"] == len(rewards) and audit["correct"] == sum(s == 1 for s in rewards.values()) and
          audit["unknown"] == sum(s is None for s in rewards.values()), "Unified Audit totals differ from rows")
    k = max(spec["k"]) if identity["generation"] in spec["full_k_generations"] else spec["first_k"]
    report, rewards = collect("sampled.jsonl.gz", "passk_results.json", "diagnostic", panel, k)
    check(report["k"] == k, "wrong number of Pass@K draws")
    for limit in spec["k"]:
        if limit > k:
            continue
        groups = [[rewards[(qid, draw)] for draw in range(limit)] for qid in panel]
        correct = sum(1 in group for group in groups)
        unknown = sum(1 not in group and None in group for group in groups)
        n = len(groups)
        expected = dict(n=n, correct=correct, unknown=unknown, lower=correct/n, upper=(correct+unknown)/n)
        check(report["measurements"][f"pass_at_{limit}"] == expected, "Pass@K totals differ from rows")
    check(report["measurements"]["sampling_pass_at_1"] == sum(s == 1 for s in rewards.values())/len(rewards),
          "sample-weighted Pass@1 differs from rows")
    return {"source_sha256": sha(directory / SOURCE), "artifacts": {name: sha(directory / name) for name in ARTIFACTS}}


def finish_evaluation(study, directory, identity):
    check(read(directory / SOURCE) == identity, "evaluation source changed during sampling")
    write(directory / COMPLETE, check_outputs(study, directory, identity))


def verify_evaluation(study, directory, state, checkpoint):
    identity = evaluation_identity(study, state, checkpoint / "adapter")
    check((directory / SOURCE).is_file() and read(directory / SOURCE) == identity,
          "evaluation source does not match the parent checkpoint")
    check((directory / COMPLETE).is_file() and read(directory / COMPLETE) == check_outputs(study, directory, identity),
          "evaluation completion receipt differs")
    return sha(directory / COMPLETE)
