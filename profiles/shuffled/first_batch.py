"""Check the first committed GPU batch before the next sampling request."""
from collections import defaultdict
import math

from reward_assignment import assign
from rsi_common import GROUP, digest, jsonl, read, require, sha, write


def verify(out, state, checkpoint, schedule, spec, gpu):
    target = out/"updates/0000000"
    receipt = read(target/"receipt.json")
    raw = target/"rollouts.jsonl.gz"
    ledger = target/"reward_assignment.jsonl.gz"
    require(sha(raw) == receipt["rollout_sha256"] and sha(ledger) == receipt["assignment_sha256"],
            "first-batch raw artifact hashes differ")
    order = schedule["R01"][:16]
    require([r["family"] for r in receipt["course"]] == order and
            (receipt["generation"], receipt["step"], receipt["policy_version"]) == (1, 0, 0), "first course or policy differs")
    groups = defaultdict(list)
    for r in jsonl(raw):
        require(len(r["token_ids"]) <= 3000 and len(r["token_ids"]) == len(r["logprobs"]) and
                all(math.isfinite(lp) for lp in r["logprobs"]), "first batch token/logprob mismatch")
        groups[r["family"]].append(dict(r, problem=""))
    require(set(groups) == set(order) and len(order) == 16, "first batch families differ")
    _, audits = assign([groups[k] for k in order], 1, 0, 0, spec)
    require(audits == list(jsonl(ledger)), "first-batch optimizer assignments do not replay")
    valid = [a for a in audits if a["valid"]]
    mixed = [a for a in valid if 0 < sum(a["optimization_rewards"]) < GROUP]
    stats = receipt["train"]
    require((len(mixed),len(valid),len(valid)*GROUP*3000) ==
            (stats["mixed_groups"],stats["reliable_groups"],stats["denominator"]), "first-batch denominator differs")
    tokens = sum(len(r["token_ids"]) for a in mixed for r in groups[a["group_id"][2]])
    require(tokens == stats["training_tokens"] == stats["ratio_diagnostics"]["tokens"], "first-batch action count differs")
    require(state["step"] == 1 and state["version"] == int(bool(mixed)) and
            state["adapter_digest"] == receipt["adapter"], "first-batch checkpoint version differs")
    if mixed:
        require(all(math.isfinite(stats[k]) for k in ("norm","ratio","behavior_kl","clip_fraction","loss"))
                and stats["norm"] > 0 and receipt["previous_adapter"] != receipt["adapter"],
                "first mixed batch failed numerical/adapter checks")
    manifest = read(checkpoint/"SHA256.json")
    require(all(sha(checkpoint/k)==h for k,h in manifest.items()) and
            {"state.pt","progress.json","adapter/adapter_model.safetensors"} <= manifest.keys(),
            "first-batch state/weights incomplete")
    require(read(checkpoint/"progress.json") == state, "first checkpoint progress differs")
    write(out/"FIRST_BATCH_GPU_ACCEPTANCE.json",dict(status="PASS",gpu=gpu,binding=state["binding"],
          generation=1, step=1, policy_version=state["version"], groups=len(audits),draws=len(audits)*GROUP,
          mixed=len(mixed),effective_tokens=tokens, labels_changed=sum(x!=y for a in valid for x,y in zip(a["true_rewards"],a["optimization_rewards"])),
          assignment_sha256=sha(ledger),receipt_sha256=sha(target/"receipt.json"),checkpoint_sha256=sha(checkpoint/"SHA256.json"),
          metrics=stats))
