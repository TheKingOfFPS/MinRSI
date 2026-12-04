"""Paired analysis over frozen-verifier rewards. None represents an unresolved outcome."""
from collections import Counter, defaultdict
import math
from statistics import NormalDist


def bounds(outcomes):
    values = list(outcomes)
    if not values:
        return {"n": 0, "correct": 0, "unknown": 0, "rate_bounds": [None, None]}
    if any(v not in (0, 1, None) for v in values):
        raise ValueError("invalid binary outcome")
    n = len(values)
    n1 = values.count(1)
    unknown = values.count(None)
    return {"n": n, "correct": n1, "unknown": unknown, "rate_bounds": [n1/n, (n1+unknown)/n]}


def prefix_pass(draws, k):
    prefix = draws[:k]
    if 1 in prefix:
        return 1
    return None if None in prefix else 0


def summarize(rows, draws):
    by_question = defaultdict(dict)
    statuses, finish, tool_states = Counter(), Counter(), Counter()
    hit = multi = model_tokens = observations = truncations = 0
    for row in rows:
        qid = row["question_id"]
        draw = row["draw"]
        if draw in by_question[qid]:
            raise ValueError("duplicate question and draw")
        by_question[qid][draw] = row["reward"]
        statuses[row["status"]] += 1
        finish[row["finish"]] += 1
        tool_states.update(row["tool_statuses"])
        hit += row["calls"] > 0
        multi += row["calls"] >= 2
        observations += row["observation_tokens"]
        model_tokens += row["model_tokens"]
        truncations += row["output_truncated"]
    expected = set(range(draws))
    if not by_question or any(set(g) != expected for g in by_question.values()):
        raise ValueError("incomplete draw identities")
    per_q = {qid: [g[d] for d in range(draws)] for qid,g in by_question.items()}
    all_scores = [v for g in per_q.values() for v in g]
    n = len(all_scores)
    ks = [k for k in (1,8,32) if k <= draws]
    coverage = {str(k): {q:prefix_pass(g,k) for q,g in per_q.items()} for k in ks}
    distribution = Counter()
    for g in per_q.values():
        if 0 in g and 1 in g:
            key = "mixed"
        elif None in g:
            key = "unresolved"
        else:
            key = "all_correct" if 1 in g else "all_wrong"
        distribution[key] += 1
    n_calls = sum(tool_states.values()) - tool_states["session_closed"]
    summary = dict(questions=len(per_q), trajectories=n, trajectory_accuracy=bounds(all_scores),
                   pass_prefix={k:bounds(q.values()) for k,q in coverage.items()},
                   group_distribution={k:distribution[k] for k in ("all_wrong","mixed","all_correct","unresolved")},
                   score_statuses=dict(statuses), termination_counts=dict(finish),
                   extraction_failure_rate=statuses["extraction_failure"]/n, truncation_rate=statuses["truncated"]/n,
                   called_trajectories=hit, tool_trigger_rate=hit/n, multi_turn_trajectories=multi,
                   tool_call_statuses=dict(tool_states),executions=n_calls,closed_session_requests=tool_states["session_closed"],
                   tool_call_success_rate=tool_states["ok"]/n_calls if n_calls else None,
                   feedback_truncations=truncations, model_tokens=model_tokens, observation_tokens=observations)
    return summary, coverage


def compare(pairs, cluster_for=None):
    """Finite-panel sharp bounds; optional superpopulation interval on resolved pairs."""
    table = Counter()
    by_cluster = defaultdict(list)
    low = high = 0
    n = 0
    per_question = []
    for qid, a, b in pairs:
        n += 1
        low += (b if b is not None else 0) - (a if a is not None else 1)
        high += (b if b is not None else 1) - (a if a is not None else 0)
        if a is None or b is None:
            name = "unresolved"
        else:
            name = {(0,1):"wrong_to_right",(1,0):"right_to_wrong",(1,1):"both_correct",(0,0):"both_wrong"}[(a,b)]
            by_cluster[cluster_for[qid] if cluster_for else qid].append(b-a)
        table[name] += 1
        per_question.append({"id":qid,"text":a,"tir":b,"transition":name})
    if not n:
        raise ValueError("empty pair set")
    known = n-table["unresolved"]
    net = table["wrong_to_right"]-table["right_to_wrong"]
    clusters = len(by_cluster)
    ci = None
    if known and clusters > 1:
        mean = net/known
        variance = clusters/(clusters-1)*sum((sum(y)-len(y)*mean)**2 for y in by_cluster.values())/(known**2)
        half = NormalDist().inv_cdf(.975)*math.sqrt(variance)
        ci = [max(-1,mean-half), min(1,mean+half)]
    return ({"n":n,"known_pairs":known,"table":{k:table[k] for k in ("wrong_to_right","right_to_wrong","both_correct","both_wrong","unresolved")},
             "net_correct_resolved":net,"net_correct_full_bounds":[low,high],"full_difference_rate_bounds":[low/n,high/n],
             "resolved_pairs_approx_95pct_cluster_robust_rate_difference":ci, "independent_clusters_assumed":clusters},per_question)


def family_clusters(mapping):
    """Join questions sharing any known origin family, preserving multi-family dependence."""
    parents={q:q for q in mapping}
    owners={}
    def root(q):
        while parents[q]!=q:
            parents[q]=parents[parents[q]]
            q=parents[q]
        return q
    for q,m in mapping.items():
        for origin in m["origins"]:
            family=origin.get("family")
            if family:
                other=owners.setdefault(family,q)
                parents[root(q)]=root(other)
    return {q:root(q) for q in mapping}


def fork_costs(receipts):
    """Attribute full parent decode once physically and to each standalone deployment scenario."""
    totals={a:Counter() for a in ("text","tir")}
    eval_seconds={}
    sandbox={}
    for arm,records in receipts.items():
        for rec in records:
            totals[arm].update({k:v for k,v in rec["physical"].items() if v is not None})
        eval_seconds[arm]=sum(r["decode_including_sandbox_wall_s"] for r in records)
        sandbox[arm]=sum(r["sandbox_batch_wall_s"] for r in records)
    a,b=totals["text"],totals["tir"]
    if (a["parent_decode_tokens"]!=b["shared_accepted_tokens"]+b["text_suffix_tokens"]
            or b["parent_decode_tokens"]!=0 or a["fresh_draws"]!=b["fresh_draws"]
            or a["inherited_draws"]!=b["inherited_draws"]):
        raise ValueError("inconsistent shared-parent token or draw accounting")
    parent,extra=a["vllm_call_wall_s"],b["vllm_call_wall_s"]
    first,continued=a["parent_decode_tokens"],b["tir_continuation_sampled_tokens"]
    incremental=eval_seconds["tir"]+b["parent_projection_wall_s"]
    return {"fresh_draws_per_arm":a["fresh_draws"],"inherited_draws_per_arm":a["inherited_draws"],
            "physical_parent_tokens":first,"shared_prefix_tokens":b["shared_accepted_tokens"],
            "text_suffix_tokens":b["text_suffix_tokens"],"physical_continuation_tokens":continued,
            "continuation_discarded_shadow_tokens":b["tir_continuation_discarded_tokens"],
            "physical_paired_model_tokens":first+continued,"physical_parent_vllm_wall_s":parent,
            "physical_continuation_vllm_wall_s":extra,"sandbox_batch_wall_s":sandbox["tir"],
            "parent_projection_wall_s":b["parent_projection_wall_s"],
            "physical_paired_vllm_wall_s":parent+extra,"parent_vllm_calls":a["vllm_batch_calls"],
            "continuation_vllm_calls":b["vllm_batch_calls"],
            "standalone_text":{"model_tokens":first,"vllm_wall_s":parent,"generation_wall_s":eval_seconds["text"]},
            "standalone_tir":{"model_tokens":first+continued,"vllm_wall_s":parent+extra,
                "generation_wall_s":eval_seconds["text"]+incremental,"sandbox_batch_wall_s":sandbox["tir"]},
            "incremental_generation_wall_s":incremental,"prefix_suffix_wall_split":None,
            "scope":"Standalone scenarios reconstruct measured generation components for the actual full-first-response algorithm at the observed batch schedule. They exclude scoring, reporting and serialized parent I/O. Do not add the scenarios. No marker-boundary timer exists inside the initial vLLM call. Nested draws are charged only in their originating suite."}
