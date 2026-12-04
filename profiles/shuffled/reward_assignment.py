"""Split verified text-rollout records into optimizer inputs and a separate audit stream."""
import random
from rsi_common import GROUP, digest, require

MODES = ("true", "within_group_shuffle")
VERSION = "uniform-within-group/v1"


def assign(groups, generation, step, policy_version, spec):
    mode, master = spec["mode"], spec["shuffle_seed"]
    require(mode in MODES and type(master) is int, "invalid reward assignment specification")
    optimizer, audit = [], []
    seen_families, seen_questions = set(), set()
    for group in groups:
        require(len(group) == GROUP, "partial reward group")
        ordered = sorted(group, key=lambda r: r["draw"])
        family, question = ordered[0]["family"], ordered[0]["question_id"]
        require(family not in seen_families and question not in seen_questions, "repeated group")
        seen_families.add(family)
        seen_questions.add(question)
        truth = []
        for draw, row in enumerate(ordered):
            identity = f"{question}::{generation}:{step}:train:{draw}"
            require((row["id"], row["draw"], row["policy_version"], row["question_id"], row["family"], row["score"]["id"])
                    == (identity,draw,policy_version,question,family,identity), "trajectory or verifier identity mismatch")
            reward = row["score"]["reward"]
            require(reward is None or type(reward) is int and reward in (0,1), "non-binary verifier output")
            truth.append(reward)
        group_id = [generation, step, family, question]
        seed_hex = digest([VERSION,master,*group_id])
        perm = list(range(GROUP))
        valid = None not in truth
        if valid and mode == "within_group_shuffle":
            random.Random(int(seed_hex,16)).shuffle(perm)
        assigned = [truth[j] for j in perm] if valid else [None]*GROUP
        # Preserve engine order and gradient accumulation order, even if caller's rows are unsorted.
        projected = []
        for row in group:
            item = {key:row[key] for key in ("id","question_id","problem","token_ids","prompt_token_sha256","logprobs")}
            item["score"] = {"reward":assigned[row["draw"]]}
            projected.append(item)
        optimizer.append(projected)
        audit.append(dict(group_id=group_id,policy_version=policy_version,mode=mode,master_seed=master,
                          permutation_seed_hex=seed_hex,trajectory_ids=[r["id"] for r in ordered],
                          source_draw_by_target=perm if valid else None,true_rewards=truth,
                          optimization_rewards=assigned,valid=valid))
    return optimizer, audit


def frozen_course(schedule, states, generation):
    order = schedule[f"R{generation:02}"]
    require(len(order)==len(set(order))==2000 and all(f in states for f in order), "invalid historical course")
    return [dict(family=f,role="global",actual_role="global",state=states[f]) for f in order]


def validate_position(state, schedule):
    generation, step, offset = (state[k] for k in ("generation","step","offset"))
    require(1 <= generation <= 5 and 0 <= offset <= 2000 and offset % 16 == 0 and
            step == (generation-1)*125 + offset//16 and 0 <= state["version"] <= step and
            [r["family"] for r in state["course"]] == schedule[f"R{generation:02}"], "checkpoint/course mismatch")

