"""Unified Audit evaluation and equivalence-checked archived R0 replay."""
from collections import Counter, defaultdict
from statistics import mean, median

from rsi_common import MAX_COMPLETION, STUDY, digest, jsonl, read, require, sha, write, write_rows
from reward import evaluate


def loop_flag(ids, order=6, repetitions=4):
    span = order * repetitions
    return any(ids[end-span:end] == ids[end-order:end]*repetitions
               for end in range(span,len(ids)+1))


def score_outputs(outputs, prompts, golds):
    payloads = []
    for row in outputs:
        item = prompts[row["question_id"]]
        gold = golds[row["question_id"]]
        require(gold["problem_sha"] == digest(item["problem"]), "Gold/request prompt identity mismatch")
        payloads.append(dict(gold, problem=item["problem"], id=row["id"],
                             generation=row["generation"], finish_reason=row["finish_reason"]))
    values, events = evaluate(payloads)
    return [dict(out, score=value) for out,value in zip(outputs,values,strict=True)],events


def counts(rows):
    n = len(rows)
    correct = sum(row["score"]["reward"] == 1 for row in rows)
    statuses = Counter(row["score"]["status"] for row in rows)
    lengths = [len(row["token_ids"]) for row in rows]
    subset_lengths = {str(label): [len(row["token_ids"]) for row in rows
                                  if row["score"]["reward"]==label] for label in (0,1)}
    def describe(values):
        values = sorted(values)
        return dict(n=len(values),mean=mean(values),median=median(values),
                    p90=values[int((len(values)-1)*0.9)],max=values[-1]) if values else dict(n=0)
    return dict(n=n,correct=correct,accuracy=correct/n if n else None,statuses=dict(statuses),
                unknown=statuses["system_fault"], accuracy_lower=correct/n if n else None,
                accuracy_upper=(correct+statuses["system_fault"])/n if n else None, length=describe(lengths),
                correct_length=describe(subset_lengths["1"]), incorrect_length=describe(subset_lengths["0"]),
                repeated_cycles=sum(loop_flag(row["token_ids"]) for row in rows))


def by_strata(rows, mapping):
    result = {}
    for field in ("panel", "domain", "difficulty", "question_type"):
        groups = defaultdict(list)
        for row in rows:
            m = mapping[row["question_id"]]
            values = {item["panel"] for item in m["origins"]} if field == "panel" else {str(m[field])}
            for value in values:
                groups[value].append(row)
        result[field] = {value:counts(subset) for value,subset in sorted(groups.items())}
    return result


def save_eval(out, scored, mapping, provenance, prior=None, seen=None):
    summary = counts(scored)
    summary["strata"] = by_strata(scored,mapping)
    summary["provenance"] = provenance
    if scored and "old_correct" in scored[0]:
        summary["scorer_deltas"] = dict(Counter(
            f"{int(r['old_correct'])}->{r['score']['reward']}" for r in scored))
    if prior is not None:
        require(set(prior)==set(mapping), "prior audit denominator mismatch")
        changes = []
        for row in scored:
            key = row["question_id"]
            a, b = prior[key], row["score"]["reward"]
            transition = ("unknown" if a is None or b is None else "retained" if a==b else
                          "recovered" if b==1 and key in seen else "new_correct" if b==1 else "forgotten")
            changes.append(dict(id=key, prior=a,current=b,transition=transition))
        summary["dynamics"] = dict(Counter(row["transition"] for row in changes))
        write_rows(out/"changes.jsonl.gz",changes)
    write_rows(out/"scored.jsonl.gz",scored)
    summary["scored_sha256"] = sha(out/"scored.jsonl.gz")
    write(out/"summary.json",summary)
    return summary


def generate_unified(engine, prompts, generation, step, use_adapter=True, progress=False):
    limits = read(STUDY/"inputs/FROZEN.json")["evaluation"]["completion_limits"]
    all_prompts = list(prompts.values())
    rows = []
    elapsed = 0
    for offset in range(0,len(all_prompts),128):
        batch, seconds = engine.generate(all_prompts[offset:offset+128],1,generation=generation,
             step=step,label="unified",max_tokens=MAX_COMPLETION,temperature=0,use_adapter=use_adapter,
             completion_limits=limits)
        rows.extend(batch)
        elapsed += seconds
        if progress:
            print(f"UNIFIED batch={offset//128} completed={len(rows)} seconds={seconds:.2f}",flush=True)
    return rows, elapsed


def measure_passk(engine, out, prompts, golds, generation, step, use_adapter=True):
    spec = read(STUDY/"inputs/passk.json")
    chosen = [prompts[qid] for qid in spec["ids"]]
    limits = read(STUDY/"inputs/FROZEN.json")["evaluation"]["completion_limits"]
    k = max(spec["k"]) if generation in spec["full_k_generations"] else spec["first_k"]
    batches = []
    elapsed = 0
    for i in range(0,len(chosen),4):
        target = out/"passk_batches"/f"{i:04d}.jsonl.gz"
        receipt = target.with_suffix(".receipt.json")
        binding = [engine.binding_sha256] if hasattr(engine, "binding_sha256") else []
        identity = digest([*binding, generation, step, k, spec["sample_seed"],
                           [(p["id"],limits.get(p["id"],MAX_COMPLETION)) for p in chosen[i:i+4]]])
        if receipt.is_file():
            manifest = read(receipt)
            require(manifest["identity"]==identity and manifest["raw_sha256"]==sha(target),
                    "Pass@K batch identity mismatch")
            batch, seconds = list(jsonl(target)), manifest["seconds"]
        else:
            batch, seconds = engine.generate(chosen[i:i+4],k,generation=generation,step=step,
                                             label="diagnostic",max_tokens=MAX_COMPLETION, use_adapter=use_adapter,
                                             completion_limits=limits,
                                             seed_scope=spec["sample_seed"])
            write_rows(target,batch)
            write(receipt,dict(identity=identity,raw_sha256=sha(target),seconds=seconds))
        elapsed += seconds
        if hasattr(engine, "validate_batch"):
            engine.validate_batch(batch, chosen[i:i+4], k, "diagnostic")
        batches.extend(batch)
        n_tokens = sum(len(r["token_ids"]) for r in batch)
        print(f"PASS_K batch={i//4} questions={len(chosen[i:i+4])} k={k} "
              f"tokens={n_tokens} seconds={seconds:.1f}",flush=True)
    scored,events = score_outputs(batches,prompts,golds)
    groups = defaultdict(list)
    for row in scored:
        groups[row["question_id"]].append(row)
    measurements={}
    for small in (x for x in spec["k"] if x <= k):
        prefix = [[row["score"]["reward"] for row in sorted(group,key=lambda row:row["draw"])[:small]]
                  for group in groups.values()]
        lower = sum(1 in group for group in prefix)
        unknown = sum(1 not in group and None in group for group in prefix)
        measurements[f"pass_at_{small}"] = dict(n=len(prefix),correct=lower,unknown=unknown,
                                                lower=lower/len(prefix),upper=(lower+unknown)/len(prefix))
    measurements["sampling_pass_at_1"] = sum(row["score"]["reward"]==1 for row in scored)/len(scored)
    write_rows(out/"sampled.jsonl.gz",scored)
    write(out/"passk_results.json",dict(k=k,measurements=measurements,gpu_seconds=elapsed,max_completion=MAX_COMPLETION,
                                       scorer_events=events,scored_sha256=sha(out/"sampled.jsonl.gz")))
