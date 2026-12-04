"""Keep retry failures nullable and retire only independently supported Gold failures."""
from rsi_common import digest, require


def training_quarantine(groups, golds, generation, step):
    findings = {}
    for group in groups:
        faults = [row for row in group if row["score"]["reward"] is None]
        if not faults:
            continue
        first = group[0]
        gold = golds[first["question_id"]]
        require(gold["family"] == first["family"] and gold["problem_sha"] == digest(first["problem"]),
                "training quarantine Gold identity mismatch")
        # This frozen scorer status requires every accepted Gold to fail parsing.
        # Candidate-specific failures and timeouts leave the family eligible.
        proof = [row["score"] for row in faults if row["score"]["reason"] == "gold_unparsed"
                 and row["score"].get("gold_failure")]
        if proof:
            family = first["family"]
            findings[family] = dict(family=family, id=first["question_id"], generation=generation,
                                    step=step, reason="gold_unparsed", scorer_evidence=proof)
    return findings
