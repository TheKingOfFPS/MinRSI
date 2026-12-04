"""Standalone versioned outcome scorer (rsi-external-outcome-v2.1) for external benchmarks.

Never modifies or monkey-patches any frozen training/evaluation module. Runs guarded
multiprocess evaluation with 20s per-item wall timeouts and automatic single retry on
worker faults, returning the exact same verdict schema as frozen reward.py.
"""
from __future__ import annotations

import collections
from decimal import Decimal
import multiprocessing as mp
from multiprocessing.connection import wait
import os
from pathlib import Path
import re
import sys
import time

import ext_outcome as ext
import shadow_score as shadow
from math_verify.errors import TimeoutException

SCORER_VERSION = "rsi-external-outcome-v2.1"

FINAL = re.compile(
    r"(?im)^[ \t]*(?:my\s+)?(?:the\s+)?final\s+(?:value|answer|result)"
    r"\s*(?::|=|\bis\b)[ \t]*(.*)$"
)
REVISION = re.compile(r"(?i)\b(?:actually|correction|corrected|instead|revise[ds]?)\b")
CONDITIONAL = ext.CONDITIONAL
NEGATED_BOX = ext.NEGATED_BOX_BEFORE
ROUNDING = re.compile(r"(?i)\b(?:round(?:ed|ing)?|approximately|decimal places?|significant figures?)\b|保留\s*\d+\s*位小数|精确到")
SUBPART = re.compile(r"(?im)(?:^|[\s;])\(?([a-d])\)[ \t]+")
DIMENSIONAL = re.compile(r"(?i)(?<![a-z])(mm|cm|dm|m|km|ft|in)(?:\s*\^\s*\{?([23])\}?|([²³]))?(?![a-z])")
ZH_DIMENSIONAL = re.compile(r"(平方|立方)?(毫米|厘米|分米|米|千米)")
DECIMAL_LITERAL = r"[+-]?(?:[0-9]+(?:\.[0-9]+)?|\.[0-9]+)"
PERCENT_LITERAL = re.compile(rf"({DECIMAL_LITERAL})\s*(?:\\?%|％|percent)", re.I)
PERCENT_REQUEST = re.compile(
    r"\bwhat\s+(?:(?:is|was)\s+the\s+)?percent(?:age)?\b"
    r"|\b(?:express|give|report|write|state)\b[^?!;。？\n]{0,60}?\bas\s+a\s+percentage\b"
    r"|百分之几|百分(?:比|率)(?:是|为)?多少", re.I
)

# Standard mathematical LaTeX commands (frozen ALLOWED_TEX + standard math notation).
ALLOWED_TEX = set(r"""
frac dfrac tfrac cfrac sqrt left right big Big bigg Bigg boxed fbox text mbox mathrm
mathbf mathit mathsf mathtt mathcal mathbb mathfrak mathscr boldsymbol bm operatorname
underline overline bar hat tilde vec overrightarrow dot ddot
begin end array matrix pmatrix bmatrix Bmatrix vmatrix Vmatrix smallmatrix cases aligned align split
displaystyle cdot cdotp times div pm mp leq geq le ge leqslant geqslant neq ne approx equiv sim simeq cong propto
infty infin infinity cup cap bigcup bigcap setminus emptyset varnothing oslash in notin subset subseteq
langle rangle lvert rvert lVert rVert vert Vert mid lfloor rfloor lceil rceil ldots cdots dots
sin cos tan cot sec csc arcsin arccos arctan sinh cosh tanh log ln lg exp arg deg det dim ker Pr sup inf
min max gcd lcm lim sum prod int iint oint binom dbinom tbinom choose circ degree ang angle perp parallel
pi theta alpha beta gamma delta epsilon varepsilon zeta eta lambda mu nu xi
rho sigma tau phi varphi chi psi omega Delta Gamma Theta Lambda Sigma Phi Omega
ell hbar bullet odot textcircled
quad qquad hspace phantom vphantom smallscriptstyle scriptstyle colon lbrace rbrace
to rightarrow longrightarrow leftrightarrow Rightarrow Leftarrow Leftrightarrow iff implies mapsto
therefore because forall exists mathop limits nolimits neg bmod pmod mod
percent rm bf it d partial prime
""".split())


def result(row: dict, status: str, reason: str | None, **detail) -> dict:
    return dict(
        id=row["id"],
        scorer=SCORER_VERSION,
        status=status,
        reward={"correct": 1, "incorrect": 0, "extraction_failure": 0, "truncated": 0, "ambiguous_output": 0}.get(status),
        reason=reason,
        **detail,
    )


def exact_number(left, right, question: str) -> bool:
    import sympy as sp

    def rationalize(expression):
        return expression.xreplace({value: sp.Rational(str(value)) for value in expression.atoms(sp.Float)})

    if sp.simplify(rationalize(left) - rationalize(right)) == 0:
        return True
    return bool(ROUNDING.search(question) and ext.scalar_equal(left, right))


def strict_nodes(left, right, question: str) -> bool:
    import sympy as sp
    from sympy.core.relational import Relational

    a, b = left[0], right[0]
    if a == b == "atom":
        x, y = left[1], right[1]
        if isinstance(x, Relational) or isinstance(y, Relational):
            if not isinstance(x, Relational) or not isinstance(y, Relational):
                return False
            if x == y:
                return True
            if x.free_symbols == y.free_symbols and len(x.free_symbols) == 1:
                return x.as_set() == y.as_set()
            return bool(x.rel_op == y.rel_op and sp.simplify((x.lhs - x.rhs) - (y.lhs - y.rhs)) == 0)
        if getattr(x, "is_number", False) and getattr(y, "is_number", False):
            if x == y:
                return True
            if not (getattr(x, "is_finite", False) and getattr(y, "is_finite", False)):
                return False
            return exact_number(x, y, question)
    if a == b == "mapping":
        x, y = dict(left[1]), dict(right[1])
        return x.keys() == y.keys() and all(strict_nodes(v, y[k], question) for k, v in x.items())
    if a == b == "tuple":
        return len(left[1]) == len(right[1]) and all(strict_nodes(x, y, question) for x, y in zip(left[1], right[1]))
    if a == b == "interval":
        x, y = left[1], right[1]
        return x[:2] == y[:2] and len(x[2]) == len(y[2]) == 2 and all(strict_nodes(u, v, question) for u, v in zip(x[2], y[2]))
    if a == b == "unit":
        lu, lv = left[1]
        ru, rv = right[1]
        if lu == ru:
            return strict_nodes(lv, rv, question)
        return ext.equal(left, right, question)
    if a == "unit" or b == "unit":
        return ext.equal(left, right, question) and strict_nodes(
            left[1][1] if a == "unit" else left, right[1][1] if b == "unit" else right, question
        )
    if a == "set" or b == "set":
        x = list(dict.fromkeys(left[1])) if a == "set" else [left]
        y = list(dict.fromkeys(right[1])) if b == "set" else [right]

        def exact_unique(values):
            uniques = []
            q = ROUNDING.sub("", question)
            for value in values:
                if not any(strict_nodes(value, other, q) for other in uniques):
                    uniques.append(value)
            return uniques

        x, y = exact_unique(x), exact_unique(y)
        if len(x) != len(y):
            return False
        edges = [[j for j, other in enumerate(y) if strict_nodes(value, other, question)] for value in x]
        matched = {}

        def augment(i, seen):
            for j in edges[i]:
                if j in seen:
                    continue
                seen.add(j)
                if j not in matched or augment(matched[j], seen):
                    matched[j] = i
                    return True
            return False

        return all(augment(i, set()) for i in range(len(x)))
    return ext.equal(left, right, question)


def guarded_candidate(extraction: dict, raw: str) -> tuple[str | None, str | None]:
    span = extraction.get("span") or {}
    answer = extraction.get("answer")
    if answer is None:
        return None, extraction.get("reason")
    masked = re.sub(r"```.*?(?:```|$)", lambda m: " " * len(m[0]), raw, flags=re.S)
    markers = list(FINAL.finditer(masked))
    for earlier, later in zip(markers, markers[1:]):
        if re.sub(r"\s+", "", earlier[1]) != re.sub(r"\s+", "", later[1]) and not REVISION.search(masked[earlier.end() : later.start()]):
            return None, "competing_final_assertions"
    if markers and markers[-1].start() > span.get("anchor", 0):
        answer, _ = ext.first_sentence(markers[-1][1].strip())
        span = dict(start=markers[-1].start(1), end=markers[-1].start(1) + len(answer), method="extended_final_marker")
    prefix = masked[max(0, span.get("start", 0) - 80) : span.get("start", 0)]
    following = masked[span.get("end", 0) :]
    method = span.get("method", "")
    if ("boxed" in method) and NEGATED_BOX.search(prefix):
        return None, "negated_final_box"
    if ext.NEGATED_BOX_AFTER.search(following):
        return None, "disclaimed_final_answer"
    # Veto negated/disclaimed boxed assertions retained inside an un-narrowed conclusion sentence.
    if r"\boxed" in answer or r"\fbox" in answer:
        bb, _ = ext.boxes(answer)
        for b in bb:
            if ext.NEGATED_BOX_BEFORE.search(answer[max(0, b.start - 80) : b.start]):
                return None, "negated_final_box"
            if ext.NEGATED_BOX_AFTER.search(answer[b.end :]):
                return None, "disclaimed_final_answer"
    if CONDITIONAL.search(answer):
        return None, "conditional_or_branching_final"
    if re.search(r"\d\s*$", answer) and following.startswith("!"):
        return None, "incomplete_factorial_boundary"
    try:
        final_value = ext.clean(answer)
    except ext.Invalid as error:
        return None, str(error)
    if set(re.findall(r"\\([A-Za-z]+)", final_value)) - ALLOWED_TEX:
        return None, "unknown_tex_in_final"
    return answer, None


def _split_dual_notation_gold(gold: str) -> list[str]:
    """Handle college_math-style dual-notation Gold strings such as '$-1<x \\leqslant 1:(-1,1]$'
    or 'No solution : $\\oslash$'. Strictly Gold-side; never inspects predictions."""
    if gold.count(":") != 1:
        return [gold]
    left, right = [x.strip() for x in gold.split(":", 1)]
    if not left or not right:
        return [gold]
    # Dual notation only when one side is an inequality/prose ("No solution", "All real")
    # and the other side is an interval/set/empty-set/R notation.
    left_is_ineq_or_prose = bool(re.search(r"[<>]|\\(?:le|ge|leqslant|geqslant)\b|no\s+solution|all\s+real", left, re.I))
    right_is_interval_or_set = bool(re.search(r"[\[(].*,.*[\])]|\\(?:cup|bigcup|oslash|emptyset|varnothing|mathbb\s*\{R\})", right))
    if left_is_ineq_or_prose and right_is_interval_or_set:
        out = [right]
        if not re.search(r"(?i)no\s+solution|all\s+real", left):
            out.append(left)
        return out
    return [gold]


def _check_dimensional_consistency(prediction: str, question: str) -> bool:
    en_dim = re.search(r"(?i)\b(?:find|compute|determine|what is)\s+(?:the\s+)?(area|volume)\b", question)
    cmatch = DIMENSIONAL.search(prediction)
    if en_dim and cmatch and any(q[1].lower() == cmatch[1].lower() for q in DIMENSIONAL.finditer(question)):
        actual = cmatch[2] or {"²": "2", "³": "3"}.get(cmatch[3], "1")
        if actual != ("2" if en_dim[1].lower() == "area" else "3"):
            return False
    zh_dim = re.search(r"(面积|体积|容积)", question)
    zmatch = ZH_DIMENSIONAL.search(prediction)
    if zh_dim and zmatch and zmatch[2] in question:
        actual = {"平方": "2", "立方": "3"}.get(zmatch[1], "1")
        expected = "2" if zh_dim[1] == "面积" else "3"
        if actual != expected:
            return False
    return True


def compare_one(gold: str, candidate: str, question: str, use_shadow: bool) -> bool:
    if use_shadow:
        expected_matrix = shadow.matrix(gold)
        if expected_matrix is not None:
            predicted_matrix = shadow.matrix(candidate)
            if predicted_matrix is None or list(map(len, expected_matrix)) != list(map(len, predicted_matrix)):
                return False
            return all(
                compare_one(x, y, question, False)
                for a, b in zip(expected_matrix, predicted_matrix, strict=True)
                for x, y in zip(a, b, strict=True)
            )
        special = shadow.special(gold, candidate, question)
        if special is not None:
            return special[0]
    prediction = ext.clean(candidate)
    expected = ext.clean(gold)
    # Source keys such as GSM8K's '60' name percentage points only when the
    # question asks for them. Other questions use the existing quantity comparison.
    if re.fullmatch(DECIMAL_LITERAL, gold.strip()):
        percent = PERCENT_LITERAL.fullmatch(prediction)
        if percent:
            question_end = question.rstrip().rstrip("?.!？。！").rstrip()
            request = re.split(r"[?？!！;；。]|\.(?=\s|$)", question_end)[-1]
            if PERCENT_REQUEST.search(request) and not re.search(
                r"\bas\s+(?:an?\s+)?(?:decimal|fraction|ratio)\b|用(?:小数|分数)表示", request, re.I
            ):
                return Decimal(percent[1]) == Decimal(gold.strip())
    exp_parts = ext.split_top(expected)
    pred_parts = ext.split_top(prediction)
    if len(set(SUBPART.findall(question))) >= 2 and len(exp_parts) > 1:
        return len(exp_parts) == len(pred_parts) and all(compare_one(x, y, question, False) for x, y in zip(exp_parts, pred_parts))
    if (
        re.search(r"(?i)\b(?:how many|number of|integer|exact(?:ly)?)\b", question)
        and re.search(r"(?i)\b(?:approximately|about)\b", candidate)
        and not ROUNDING.search(question)
    ):
        return False
    if not _check_dimensional_consistency(prediction, question):
        return False
    assignee = re.compile(r"^\s*([a-z])\s*=")
    lvar, rvar = assignee.match(expected), assignee.match(prediction)
    if lvar and rvar and lvar[1] != rvar[1]:
        return False
    if re.search(r"(?i)\b(?:same domain|domain|all real|for all)\b", question):
        denominator = re.compile(r"\\frac\{[^{}]+\}\{([^{}]+)\}|/\s*(\([^()]+\)|[a-zA-Z])")

        def variable_denoms(text):
            return {re.sub(r"\s+", "", x or y).strip("()") for x, y in denominator.findall(text) if re.search("[a-zA-Z]", x or y)}

        if variable_denoms(expected) != variable_denoms(prediction):
            return False
    return strict_nodes(ext.node(gold, question, True), ext.node(candidate, question), question)


def score(row: dict) -> dict:
    finish = row["finish_reason"]
    if finish == "length":
        return result(row, "truncated", "completion_cap")
    if finish != "stop":
        return result(row, "system_fault", "unknown_finish_reason")
    kind = row.get("kind", "math")
    evidence = ext.extract(row["generation"], kind)
    candidate, reason = guarded_candidate(evidence, row["generation"])
    if candidate is None:
        status = "extraction_failure" if evidence.get("answer") is None else "ambiguous_output"
        return result(row, status, reason, extraction=evidence)
    try:
        if kind == "mcq":
            try:
                label = ext.choice(candidate, row["problem"])
            except ext.Invalid as error:
                return result(row, "extraction_failure", str(error), extraction=evidence, final=candidate)
            ok = label == str(row["answer"]).strip().upper()
            return result(row, "correct" if ok else "incorrect", None if ok else "wrong_choice", extraction=evidence, final=candidate, choice=label)
        else:
            raw_golds = row.get("accepted_answers") or [row["answer"]]
            if not (raw_golds and all(isinstance(g, str) and g.strip() for g in raw_golds)):
                return result(row, "system_fault", "missing_gold")
            golds = []
            for g in raw_golds:
                golds.extend(_split_dual_notation_gold(g))
            ok = False
            reasons = []
            invalid_gold = []
            for gold in golds:
                use_shadow = row.get("shadow_compatibility", False)
                try:
                    if not (
                        use_shadow
                        and (
                            shadow.matrix(gold) is not None
                            or shadow.USD_MARKER.search(gold)
                            or shadow.EXPLICIT_LABEL.fullmatch(gold)
                        )
                    ):
                        ext.node(gold, row["problem"], True)
                except ext.Invalid as error:
                    invalid_gold.append(str(error))
                    continue
                try:
                    if compare_one(gold, candidate, row["problem"], use_shadow):
                        ok = True
                        break
                except ext.Invalid as error:
                    reasons.append(str(error))
            if not ok and len(invalid_gold) == len(golds):
                return result(row, "system_fault", "gold_unparsed", gold_failure=invalid_gold, extraction=evidence, final=candidate)
            if not ok and reasons:
                return result(row, "extraction_failure", reasons[0], extraction=evidence, final=candidate)
    except (Exception, TimeoutException) as error:
        return result(row, "system_fault", type(error).__name__, detail=str(error)[:200])
    return result(row, "correct" if ok else "incorrect", None if ok else "answer_mismatch", extraction=evidence, final=candidate)


def _worker(conn):
    conn.send(("READY", os.getpid()))
    while (item := conn.recv()) is not None:
        index, row = item
        try:
            verdict = score(row)
        except (Exception, TimeoutException) as error:
            verdict = result(row, "system_fault", type(error).__name__, detail=str(error)[:200])
        conn.send(("RESULT", index, verdict))


def _guarded(payloads: list[dict], events: list[dict], max_workers: int = 8, timeout_s: float = 20.0):
    ctx = mp.get_context("spawn")
    queue = collections.deque((i, x, 0) for i, x in enumerate(payloads))
    slots = []

    def create():
        a, b = ctx.Pipe()
        p = ctx.Process(target=_worker, args=(b,))
        p.start()
        b.close()
        return dict(p=p, c=a, ready=False, start=time.monotonic(), job=None)

    def retire(s):
        if s["p"].is_alive():
            s["p"].terminate()
        s["p"].join(2)
        if s["p"].is_alive():
            s["p"].kill()
            s["p"].join(2)
        s["c"].close()

    try:
        slots = [create() for _ in range(min(max_workers, len(payloads)))]
        while slots:
            for s in slots:
                if s["ready"] and s["job"] is None and queue:
                    job = queue.popleft()
                    s["c"].send(job[:2])
                    s["job"] = job
                    s["start"] = time.monotonic()
            available = wait([s["c"] for s in slots], timeout=0.05)
            for s in list(slots):
                replace = False
                if s["c"] in available:
                    try:
                        msg = s["c"].recv()
                    except (EOFError, OSError):
                        msg = None
                    if msg and msg[0] == "READY":
                        s["ready"] = True
                    elif msg and msg[0] == "RESULT":
                        assert msg[1] == s["job"][0]
                        yield msg[1], msg[2]
                        s["job"] = None
                    else:
                        replace = True
                if s["job"] is not None and time.monotonic() - s["start"] > timeout_s:
                    replace = True
                if not s["ready"] and time.monotonic() - s["start"] > 60:
                    raise RuntimeError("CPU scoring worker startup timeout")
                if replace:
                    job = s["job"]
                    if job is None:
                        raise RuntimeError("CPU scoring worker exited before READY")
                    i, row, attempt = job
                    events.append(dict(id=row["id"], attempt=attempt + 1, kind="external_wall_timeout_or_worker_exit"))
                    if attempt == 0:
                        queue.appendleft((i, row, 1))
                    else:
                        yield i, result(row, "system_fault", "external_wall_timeout_after_retry")
                    retire(s)
                    slots.remove(s)
                    if queue:
                        slots.append(create())
                elif s["ready"] and s["job"] is None and not queue:
                    retire(s)
                    slots.remove(s)
    finally:
        for s in slots:
            retire(s)


def evaluate(rows: list[dict], max_workers: int = 8) -> tuple[list[dict], list[dict]]:
    if not rows:
        return [], []
    events = []
    returned = dict(_guarded(rows, events, max_workers=max_workers))
    if set(returned) != set(range(len(rows))):
        raise RuntimeError("external reward worker returned incomplete rows")
    values = [returned[i] for i in range(len(rows))]
    retry = [i for i, v in enumerate(values) if v["reward"] is None and v["reason"] != "gold_unparsed"]
    if retry:
        retried = dict(_guarded([rows[i] for i in retry], events, max_workers=min(max_workers, len(retry))))
        for j, i in enumerate(retry):
            v = retried[j]
            events.append(dict(id=rows[i]["id"], kind="system_fault_retry", first=values[i]["reason"], second=v["reason"]))
            values[i] = v
    return values, events
