"""Build independent fixed-size action datasets from the shared training generations."""
import collections

from greedy_core import (
    ACTIONS, DRAWS, EXAMPLES, HISTORY_REPORT, INPUTS, PAD_LENGTH, POOL_SIZE,
    candidate_dir, digest, dump, encode, load_guard, order, pool_eval_dir, pool_manifest, protocol, read, round_dir,
    rows, sha, tokenizer, train_pool, write_rows,
)


def quotas(number):
    return {
        "self_uniform": {"SELF": 2000},
        "self_boundary": {"BOUNDARY": 2000},
        "ref_failure": {"REF": 2000},
        "mixed_replay": {"SELF": 1000, "REF": 1000} if number == 1 else
                        {"SELF": 1000, "REF": 500, "REPLAY": 500},
    }


def family(row):
    return row["question"]["problem_family_id"]


def choose(pools, number, action):
    picked, used, evidence = [], set(), {}
    for source, count in quotas(number)[action].items():
        eligible = [row for row in pools[source] if family(row) not in used]
        evidence[source] = {"available": len(eligible), "required": count}
        if len(eligible) < count:
            return [], evidence
        group = sorted(eligible, key=lambda row: order(f"M{number}/{action}/{source}", family(row)))[:count]
        used.update(map(family, group))
        picked.extend(dict(row, replay=source == "REPLAY") for row in group)
    assert len(picked) == len(used) == EXAMPLES
    return sorted(picked, key=lambda row: order(f"training_order_{number}", family(row))), evidence


def winning_history(number):
    latest, text_hashes = {}, set()
    for earlier in range(1, number):
        decision = read(round_dir(earlier) / "decision.json")
        selected = candidate_dir(earlier, decision["winner"]) / "training_data.jsonl.gz"
        assert sha(selected) == decision["candidate_data_sha256"][decision["winner"]]
        for row in rows(selected):
            latest[family(row)] = row
            text_hashes.add((family(row), digest(row["target"])))
    return latest, text_hashes


def construct(number):
    out = round_dir(number) / "supply.json"
    if out.exists():
        return read(out)
    spec = protocol()
    inputs = train_pool(number)
    by_id = {entry["question"]["id"]: entry for entry in inputs}
    grades = rows(pool_eval_dir(number - 1) / "pool.scored.jsonl.gz")
    by_problem = collections.defaultdict(list)
    for grade in grades:
        assert grade["problem_id"] in by_id
        by_problem[grade["problem_id"]].append(grade)
    assert set(by_problem) == set(by_id)
    assert all(sorted(row["sample_index"] for row in group) == list(range(DRAWS))
               for group in by_problem.values())
    ref_file = INPUTS / "reference_scores.jsonl.gz"
    assert sha(ref_file) == read(HISTORY_REPORT / "reference_check.json")["sha256"]
    ref_scores = {row["id"]: row["score"] for row in rows(ref_file)}
    tok = tokenizer()
    guard = load_guard()
    protected = set(read(INPUTS / "protected_families.json"))
    self_pool, boundary, reference = [], [], []
    by_domain = collections.defaultdict(collections.Counter)
    histogram = collections.Counter()
    distinct_outputs = 0

    for identity, group in by_problem.items():
        entry = by_id[identity]
        question = entry["question"]
        guard.assert_allowed(question)
        assert question["problem_family_id"] not in protected
        distinct_outputs += group[0]["completion_token_ids"] != group[1]["completion_token_ids"]
        correct = [row for row in group if row["score"]["correct"]]
        count = len(correct)
        histogram[count] += 1
        stats = by_domain[question["metadata"]["problem_type"]]
        stats["families"] += 1
        stats["score_correct_draws"] += count
        stats["zero_success"] += count == 0
        stats["one_success"] += count == 1
        for draw in sorted(correct, key=lambda row: order("trajectory_choice", row["id"])):
            target = draw["generation"]
            encoded = encode(tok, spec, question, target)
            if encoded is None:
                continue
            row = {"question": question, "target": target, "encoded": encoded, "source": "SELF",
                   "origin_round": number, "source_id": draw["id"], "score": draw["score"],
                   "correct_draws": count}
            self_pool.append(row)
            stats["usable_self"] += 1
            if count == 1:
                boundary.append(row)
                stats["usable_boundary_self"] += 1
            break
        if count == 0 and ref_scores.get(identity, {}).get("correct"):
            target = entry["reference"]
            encoded = encode(tok, spec, question, target)
            assert encoded is not None
            reference.append({"question": question, "target": target, "encoded": encoded,
                              "source": "REF", "origin_round": number, "source_id": identity,
                              "score": ref_scores[identity], "correct_draws": 0})
            stats["usable_failed_ref"] += 1

    prior, prior_texts = winning_history(number)
    previous_pool = set()
    for earlier in range(1, number):
        previous_pool.update(read(pool_manifest(earlier)))
    pools = {"SELF": self_pool, "BOUNDARY": boundary, "REF": reference, "REPLAY": list(prior.values())}
    report = {
        "round": number, "training_pool": POOL_SIZE, "draws_per_family": DRAWS,
        "generated_trajectories": len(grades), "score_correct_draws": sum(k * v for k, v in histogram.items()),
        "success_histogram": dict(histogram), "per_domain": dict(by_domain),
        "distinct_draw_token_sequences_families": distinct_outputs,
        "pool_ids_seen_in_prior_pools": len(set(by_id) & previous_pool),
        "pool_families_seen_in_prior_winner_training": sum(family(entry) in prior for entry in inputs),
        "available": {key: len(value) for key, value in pools.items()},
        "actions": {},
    }
    for action in ACTIONS:
        picked, details = choose(pools, number, action)
        info = {"available": bool(picked), "quotas": details}
        report["actions"][action] = info
        if not picked:
            continue
        for row in picked:
            guard.assert_allowed(row["question"])
            assert family(row) not in protected and row["score"]["correct"]
            assert row["encoded"]["sequence_tokens"] <= PAD_LENGTH
        path = candidate_dir(number, action) / "training_data.jsonl.gz"
        write_rows(path, picked)
        info.update({
            "sha256": sha(path), "n": len(picked),
            "supervised_tokens": sum(row["encoded"]["supervised_tokens"] for row in picked),
            "real_sequence_tokens": sum(row["encoded"]["sequence_tokens"] for row in picked),
            "source_counts": dict(collections.Counter(row["source"] for row in picked)),
            "replay_count": sum(row["replay"] for row in picked),
            "within_action_family_duplicates": 0,
            "prior_selected_family_rate": sum(family(row) in prior for row in picked) / len(picked),
            "prior_selected_exact_target_rate": sum(
                (family(row), digest(row["target"])) in prior_texts for row in picked) / len(picked),
            "domain_counts": dict(collections.Counter(row["question"]["metadata"]["problem_type"] for row in picked)),
            "supervised_lengths": [row["encoded"]["supervised_tokens"] for row in picked],
        })
    report["available_actions"] = [action for action in ACTIONS if report["actions"][action]["available"]]
    dump(out, report)
    print("SUPPLY", number, report["available"], report["available_actions"], flush=True)
    return report
