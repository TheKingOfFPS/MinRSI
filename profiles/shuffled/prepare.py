"""Uniform Sampling curriculum ablation (100% uniform random over non-quarantined pool)."""
import random

from rsi_common import SEED, require

QUOTAS = {"global": 2000}


def course(states, generation, quotas=QUOTAS):
    rng = random.Random(SEED + generation)
    remaining = sorted(states)
    picks = []
    for role, count in quotas.items():
        require(role == "global", f"uniform ablation only permits global role, got {role}")
        require(len(remaining) >= count, f"insufficient families for uniform course: {len(remaining)} < {count}")
        chosen = rng.sample(remaining, count)
        chosen_set = set(chosen)
        remaining = [k for k in remaining if k not in chosen_set]
        picks.extend(dict(family=key, role="global", actual_role="global", state=states[key]) for key in chosen)
    rng.shuffle(picks)
    require(len(picks) == len({row["family"] for row in picks}) == sum(quotas.values()), "course quota mismatch")
    return picks


def eligibility(correct, draws, ever):
    return "boundary" if 0 < correct < draws else "challenge" if correct == 0 and ever else None
