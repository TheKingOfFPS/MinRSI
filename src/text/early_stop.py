"""Evaluate the frozen performance rules over unresolved-score intervals."""
from fractions import Fraction
from math import ceil
from statistics import median

from rsi_common import require

DROPS_PP = (Fraction(5, 2), 4, 5, 6)
MAX_UNRESOLVED = 5


def integer_drops(n):
    return [ceil(n * Fraction(pp) / 100) for pp in DROPS_PP]


def assess(b0, n, completed, correct, unknown, previous=None):
    current = (correct, correct + unknown)
    require(0 <= b0 <= n and unknown >= 0 and all(
        0 <= low <= high <= n for low, high in [*completed, current]), "invalid audit counts")
    require((previous is None) == (not completed) and not (previous and previous["pause"]),
            "invalid prior audit decision")
    if previous:
        require(previous["correct_range"] == list(completed[-1]), "prior interval mismatch")
    lows = [pair[0] for pair in completed]
    highs = [pair[1] for pair in completed]
    high_min = max([b0, *[median(lows[i:i+3]) for i in range(len(lows)-2)]])
    high_max = max([b0, *[median(highs[i:i+3]) for i in range(len(highs)-2)]])
    warning, sustained, hard_b0, hard_high = integer_drops(n)
    prior_min, prior_max = previous["streak_range"] if previous else (0, 0)

    def outcomes(historical, c, streak):
        drop = historical - c
        streak = streak + 1 if drop >= sustained else 0
        conditions = dict(warning=drop >= warning, sustained_threshold=drop >= sustained,
                          sustained_stop=streak >= 2, hard_vs_b0=b0-c >= hard_b0,
                          hard_vs_stable_high=drop >= hard_high)
        level = ("hard_stop" if conditions["hard_vs_b0"] or conditions["hard_vs_stable_high"] else
                 "sustained_stop" if conditions["sustained_stop"] else
                 "warning" if conditions["warning"] else "normal")
        return conditions, level, streak

    lower = outcomes(high_min, current[1], prior_min)
    upper = outcomes(high_max, current[0], prior_max)
    decisions_match = lower == upper
    proof = dict(best=dict(conditions=lower[0], level=lower[1], streak=lower[2]),
                 worst=dict(conditions=upper[0], level=upper[1], streak=upper[2]))
    level = upper[1]
    reason = None
    if unknown > MAX_UNRESOLVED or not decisions_match:
        level = "engineering_stop"
        reason = "Unified Audit exceeds the unresolved-score limit" if unknown > MAX_UNRESOLVED else (
            "Unified Audit score bounds change at least one Early Stop condition")
    pause = level in {"engineering_stop", "hard_stop", "sustained_stop"}
    return dict(correct=correct, correct_range=list(current), denominator=n, unresolved=unknown,
                accuracy_range=[c/n for c in current], baseline_correct=b0,
                previous_high_correct=high_max if high_min == high_max else None,
                previous_high_range=[high_min, high_max],
                drawdown_pp=100*(high_max-correct)/n if high_min == high_max and not unknown else None,
                drawdown_pp_range=[100*(high_min-current[1])/n, 100*(high_max-current[0])/n],
                baseline_drawdown_pp=100*(b0-correct)/n if not unknown else None,
                baseline_drawdown_pp_range=[100*(b0-current[1])/n, 100*(b0-current[0])/n],
                streak=upper[2] if decisions_match else None, streak_range=[lower[2], upper[2]],
                bounds_agree=decisions_match, proof=proof, level=level, pause=pause, reason=reason)
