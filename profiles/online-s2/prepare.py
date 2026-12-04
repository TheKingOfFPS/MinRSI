"""Frozen curriculum selection shared with the M22 experiment."""
import random

from rsi_common import require
from training_seed import course_seed

QUOTAS = {"global": 500, "boundary": 1000, "challenge": 500}


def course(states, generation, quotas=QUOTAS):
    rng = random.Random(course_seed(generation))
    remaining = set(states)
    picks = []
    for role, count in quotas.items():
        available = [key for key in sorted(remaining)
                     if role == "global" or states[key]["eligible"] == role]
        chosen = rng.sample(available, min(count, len(available)))
        remaining.difference_update(chosen)
        n_missing = count - len(chosen)
        fill = rng.sample(sorted(remaining), n_missing)
        remaining.difference_update(fill)
        picks.extend(dict(family=key, role=role, actual_role=role, state=states[key]) for key in chosen)
        picks.extend(dict(family=key, role=role, actual_role="random_fill", state=states[key]) for key in fill)
    rng.shuffle(picks)
    require(len(picks) == len({row["family"] for row in picks}) == sum(quotas.values()), "course quota mismatch")
    return picks


def eligibility(correct, draws, ever):
    return "boundary" if 0 < correct < draws else "challenge" if correct == 0 and ever else None
