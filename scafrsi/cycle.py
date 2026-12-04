"""Generation loop with the archived selection and scoring rules. Jobs share one assigned GPU sequentially."""
import collections
import fcntl
import os
import subprocess
import sys
import time
from greedy_core import (ACTIONS, BASE, DRAWS, EXAMPLES, POOL_SIZE, REPORT, ROUNDS, SRC, UPDATES, candidate_dir, digest, dump, order, protocol, read, round_dir, rows, score_rows, sha, train_pool, weight_manifest, write_rows)
from select_data import construct

def gpu_jobs(jobs, stage):
    for label, script, args in jobs:
        subprocess.run([sys.executable, str(SRC/script), *map(str,args)],check=True)

def make_work(path, records):
    if path.exists():
        assert rows(path) == records
    else:
        write_rows(path, records)

def train_pool_work(number):
    result = []
    for entry in train_pool(number):
        question = entry["question"]
        for draw in range(DRAWS):
            seed = int(order("fresh_sample", [number, question["id"], draw])[:8], 16) % (2**31)
            result.append(dict(
                question, id=f"{question['id']}::draw{draw}", problem_id=question["id"],
                sample_index=draw, sampling_seed=seed, panel="pool",
                domain=question["metadata"]["problem_type"],
            ))
    assert len(result) == POOL_SIZE * DRAWS
    return result

def jobs_for_inference(prefix, model, work, dest, count, control=False):
    jobs = []
    for shard in range(count):
        path = dest / "shards" / str(shard)
        if (path / "COMPLETE.json").exists():
            continue
        args = [
            "--model", model["model_path"], "--identity", model["identity"],
            "--work", str(work), "--output", str(path), "--shard", str(shard), "--shards", str(count),
        ]
        if control and shard == 0:
            args.append("--control")
        jobs.append((f"{prefix}_{shard}", "generate.py", args))
    return jobs

def score_inference(work_path, dest, model, shards):
    done = dest / "SCORED.json"
    if done.exists():
        status = read(done)
        assert status["model_identity"] == model["identity"] and status["work_sha256"] == sha(work_path)
        assert all(sha(dest / f"{panel}.scored.jsonl.gz") == info["sha256"]
                   for panel, info in status["panels"].items())
        return status
    wanted = {row["id"]: row for row in rows(work_path)}
    raw = {}
    costs = []
    for shard in range(shards):
        directory = dest / "shards" / str(shard)
        info = read(directory / "COMPLETE.json")
        source = directory / "generations.jsonl.gz"
        assert info["model_identity"] == model["identity"]
        assert info["work_sha256"] == sha(work_path) and info["sha256"] == sha(source)
        for row in rows(source):
            assert row["id"] not in raw and row["panel"] == wanted[row["id"]]["panel"]
            raw[row["id"]] = row
        costs.append(info)
    assert set(wanted) == set(raw)
    keys = sorted(wanted)
    requests = [dict(wanted[key], generation=raw[key]["generation"],
                     finish_reason=raw[key]["finish_reason"]) for key in keys]
    begin = time.monotonic()
    grades, events = score_rows(requests)
    panels = collections.defaultdict(list)
    for key, grade in zip(keys, grades, strict=True):
        row = wanted[key]
        panels[row["panel"]].append(dict(
            raw[key], score=grade, domain=row["domain"],
            problem_id=row.get("problem_id", row["id"]),
            sample_index=row.get("sample_index"),
        ))
    status = {
        "model_identity": model["identity"], "work_sha256": sha(work_path), "panels": {},
        "inference_cost": costs, "scoring_seconds": time.monotonic() - begin, "scoring_events": events,
    }
    for panel, results in panels.items():
        path = dest / f"{panel}.scored.jsonl.gz"
        write_rows(path, results)
        status["panels"][panel] = {
            "n": len(results), "correct": sum(row["score"]["correct"] for row in results),
            "tokens": sum(row["completion_tokens"] for row in results), "sha256": sha(path),
        }
    dump(done, status)
    print("SCORED", dest, {key: val["correct"] for key, val in status["panels"].items()}, flush=True)
    return status

def evaluate_parent(number):
    lineage = read(round_dir(number) / "lineage.json")
    assert weight_manifest(lineage["model_path"]) == lineage["weights"]
    dest = round_dir(number) / "parent_eval"
    if number:
        # Only the selected model reaches this function. Audit cannot enter decision().
        assert read(round_dir(number) / "decision.json")["winner_identity"] == lineage["identity"]
    work_path = dest / "work.jsonl.gz"
    panels = ("policy", "audit", "monitor") if number == 0 else ("audit", "monitor")
    work = [dict(row, panel=panel) for panel in panels
            for row in rows(REPORT / "inputs" / f"{panel}.jsonl.gz")]
    if number < ROUNDS:
        work.extend(train_pool_work(number + 1))
    make_work(work_path, work)
    gpu_jobs(jobs_for_inference(f"M{number}_parent", lineage, work_path, dest, 8, number == 0),
             f"M{number}_audit_monitor_and_fresh_pool")
    status = score_inference(work_path, dest, lineage, 8)
    if number == 0:
        assert read(dest / "shards/0/reproducibility.json")["passed"]
    return status

def parent_policy(number):
    if number == 0:
        path = round_dir(0) / "parent_eval/policy.scored.jsonl.gz"
    else:
        decision = read(round_dir(number) / "decision.json")
        path = candidate_dir(number, decision["winner"]) / "policy_eval/policy.scored.jsonl.gz"
    return rows(path)

def select_winner(counts):
    """Select the highest Policy481 count using the frozen order for ties."""
    if not counts or not set(counts).issubset(ACTIONS):
        raise ValueError("Invalid action set")
    return max((a for a in ACTIONS if a in counts), key=counts.__getitem__)


def decide(number, actions):
    """Read only training artifacts and Policy results."""
    parent = read(round_dir(number - 1) / "lineage.json")
    baseline = {row["id"]: row["score"]["correct"] for row in parent_policy(number - 1)}
    assert len(baseline) == 481
    counts, deltas, candidates, datasets, starts, score_hashes = {}, {}, {}, {}, set(), {}
    for action in actions:
        directory = candidate_dir(number, action)
        train = read(directory / "train.json")
        exported = read(directory / "export.json")
        assert train["all_passed"] and exported["all_passed"]
        assert train["parent"]["identity"] == exported["parent_identity"] == parent["identity"]
        assert train["rows"] == EXAMPLES and train["optimizer_calls"] == UPDATES
        assert train["training_data_sha256"] == sha(directory / "training_data.jsonl.gz")
        starts.add(train["initial_adapter_sha256"])
        path = directory / "policy_eval/policy.scored.jsonl.gz"
        done = read(directory / "policy_eval/SCORED.json")
        assert set(done["panels"]) == {"policy"}
        assert done["model_identity"] == exported["identity"] and done["panels"]["policy"]["sha256"] == sha(path)
        current = {row["id"]: row["score"]["correct"] for row in rows(path)}
        assert set(current) == set(baseline)
        correct = sum(current.values())
        gain = sum(current[q] and not baseline[q] for q in baseline)
        loss = sum(baseline[q] and not current[q] for q in baseline)
        counts[action] = correct
        deltas[action] = {
            "new_correct": gain, "forgotten": loss, "gain_count": correct - sum(baseline.values()),
            "gain_pp": 100 * (correct - sum(baseline.values())) / 481,
        }
        candidates[action] = exported
        datasets[action] = train["training_data_sha256"]
        score_hashes[action] = sha(path)
    assert len(starts) == 1
    winner = select_winner(counts)
    result = {
        "round": number, "parent_identity": parent["identity"], "parent_policy_correct": sum(baseline.values()),
        "policy_n": 481, "policy_correct": counts, "policy_gains": deltas, "candidate_data_sha256": datasets,
        "candidate_policy_sha256": score_hashes,
        "candidate_weights": {action: item["weights"] for action, item in candidates.items()},
        "winner": winner, "winner_identity": candidates[winner]["identity"],
        "tie_order": list(ACTIONS), "unavailable_actions": [action for action in ACTIONS if action not in actions], "same_initial_adapter_sha256": next(iter(starts)),
        "selection_uses_only_policy": True,
    }
    path = round_dir(number) / "decision.json"
    if path.exists():
        assert read(path) == result
    else:
        dump(path, result)
    model = candidates[winner]
    lineage = {key: model[key] for key in ("model_path", "weights", "identity")}
    lineage.update(winner=winner, parent_identity=parent["identity"])
    dump(round_dir(number) / "lineage.json", lineage)
    print("DECISION", number, counts, winner, flush=True)
    return result

def evaluate_candidates(number, actions):
    work = round_dir(number) / "policy_work.jsonl.gz"
    make_work(work, [dict(row, panel="policy") for row in rows(REPORT / "inputs/policy.jsonl.gz")])
    jobs = []
    for action in actions:
        directory = candidate_dir(number, action)
        model = read(directory / "export.json")
        jobs += jobs_for_inference(f"M{number}_{action}_policy", model, work, directory / "policy_eval", 1)
    gpu_jobs(jobs, f"M{number}_policy_all_actions")
    for action in actions:
        directory = candidate_dir(number, action)
        score_inference(work, directory / "policy_eval", read(directory / "export.json"), 1)

def main():
    REPORT.mkdir(parents=True, exist_ok=True)
    with (REPORT / "controller.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (REPORT / "COMPLETE.json").exists():
            return
        spec = protocol()
        assert (REPORT / "reference_check.json").exists()
        weights = weight_manifest(BASE)
        assert weights == spec["base_weight_sha256"]
        dump(round_dir(0) / "lineage.json", {"model_path": str(BASE), "weights": weights, "identity": digest(weights)})
        latest = 0
        evaluate_parent(0)
        for number in range(1, ROUNDS + 1):
            supply = construct(number)
            actions = supply["available_actions"]
            if not actions:
                dump(REPORT / "HALTED.json", {"kind": "frozen_supply_infeasible", "round": number,
                                             "completed_through": latest, "details": supply})
                return
            if number == 1:
                smoke = [(f"M1_{action}_smoke", "train.py", ["smoke", 1, action])
                         for action in actions if not (candidate_dir(1, action) / "smoke.json").exists()]
                gpu_jobs(smoke, "M1_preflight")
                checks = [read(candidate_dir(1, action) / "smoke.json") for action in actions]
                assert all(row["all_passed"] and row["nonzero_lr_calls"] == 1 for row in checks)
                assert len({row["initial_adapter_sha256"] for row in checks}) == 1
                dump(REPORT / "PREFLIGHT_PASS.json", {"all_passed": True, "actions": actions,
                                                     "supply_sha256": sha(round_dir(1) / "supply.json")})
            for mode, marker in (("train", "train.json"), ("export", "export.json")):
                jobs = [(f"M{number}_{action}_{mode}", "train.py", [mode, number, action])
                        for action in actions if not (candidate_dir(number, action) / marker).exists()]
                gpu_jobs(jobs, f"M{number}_{mode}_all_actions")
            evaluate_candidates(number, actions)
            decide(number, actions)
            evaluate_parent(number)
            latest = number
        dump(REPORT / "COMPLETE.json", {"completed_through": ROUNDS, "protocol_sha256": spec["sha256"]})
