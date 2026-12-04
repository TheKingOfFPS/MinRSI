"""Versioned outcome scorer. Reuse frozen extraction/math and veto demonstrated false positives."""
import os
import re
import sys

from rsi_common import ROOT, SCORER_VERSION, require

import outcome as legacy
import shadow_score as shadow
from math_verify.errors import TimeoutException

FINAL = re.compile(
    r"(?im)^[ \t]*(?:my\s+)?(?:the\s+)?final\s+(?:value|answer|result)"
    r"\s*(?::|=|\bis\b)[ \t]*(.*)$")
REVISION = re.compile(r"(?i)\b(?:actually|correction|corrected|instead|revise[ds]?)\b")
CONDITIONAL = re.compile(r"(?i)\b(?:otherwise|unless|if and only if|which holds when|only if)\b")
NEGATED_BOX = re.compile(
    r"(?i)\b(?:cannot\s+be|is\s+not|isn't|not\s+equal\s+to|not|reject|discard)"
    r"\s*(?:an?\s+)?[$ \t]*$")
ALLOWED_TEX = set(r"""
frac dfrac tfrac sqrt left right big Big bigg Bigg boxed fbox text mbox mathrm
mathbf mathbf mathit mathsf mathtt mathcal mathbb operatorname underline overline
begin end array matrix pmatrix bmatrix vmatrix Vmatrix smallmatrix
displaystyle cdot times div pm mp leq geq le ge neq ne approx equiv sim propto
infty infinity cup cap setminus emptyset varnothing in notin subset subseteq
langle rangle lvert rvert lVert rVert vert Vert mid ldots cdots dots
sin cos tan cot sec csc arcsin arccos arctan sinh cosh tanh log ln exp
min max gcd lcm lim sum prod binom dbinom tbinom circ degree ang
pi theta alpha beta gamma delta epsilon varepsilon zeta eta lambda mu nu xi
rho sigma tau phi varphi chi psi omega Delta Gamma Theta Lambda Sigma Phi Omega
quad qquad hspace phantom vphantom smallscriptstyle scriptstyle colon lbrace rbrace
to rightarrow longrightarrow mapsto mathop limits neg bmod pmod mod
percent rm bf it d partial prime
""".split())
ROUNDING = re.compile(r"(?i)\b(?:round(?:ed|ing)?|approximately|decimal places?|significant figures?)\b")
SUBPART = re.compile(r"(?im)(?:^|[\s;])\(?([a-d])\)[ \t]+")
DIMENSIONAL = re.compile(r"(?i)(?<![a-z])(mm|cm|m|km|ft|in)(?:\s*\^\s*\{?([23])\}?|([²³]))?(?![a-z])")


def result(row, status, reason, **detail):
    return dict(id=row["id"], scorer=SCORER_VERSION, status=status,
                reward={"correct": 1, "incorrect": 0, "extraction_failure": 0,
                        "truncated": 0, "ambiguous_output": 0}.get(status),
                reason=reason, **detail)


def exact_number(left, right, question):
    import sympy as sp
    def rationalize(expression):
        return expression.xreplace({value: sp.Rational(str(value)) for value in expression.atoms(sp.Float)})
    if sp.simplify(rationalize(left) - rationalize(right)) == 0:
        return True
    return bool(ROUNDING.search(question) and legacy.scalar_equal(left, right))


def strict_nodes(left, right, question):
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
            return bool(x.rel_op == y.rel_op and sp.simplify((x.lhs-x.rhs)-(y.lhs-y.rhs)) == 0)
        if getattr(x, "is_number", False) and getattr(y, "is_number", False):
            if x == y:
                return True
            if not (getattr(x, "is_finite", False) and getattr(y, "is_finite", False)):
                return False
            return exact_number(x, y, question)
    if a == b == "mapping":
        x, y = dict(left[1]), dict(right[1])
        return x.keys() == y.keys() and all(strict_nodes(v, y[k], question) for k,v in x.items())
    if a == b == "tuple":
        return len(left[1]) == len(right[1]) and all(
            strict_nodes(x, y, question) for x, y in zip(left[1], right[1]))
    if a == b == "interval":
        x, y = left[1], right[1]
        return x[:2] == y[:2] and len(x[2]) == len(y[2]) == 2 and all(
            strict_nodes(u, v, question) for u, v in zip(x[2], y[2]))
    if a == b == "unit":
        lu, lv = left[1]
        ru, rv = right[1]
        if lu == ru:
            return strict_nodes(lv, rv, question)
        return legacy.equal(left, right, question)
    if a == "unit" or b == "unit":
        return legacy.equal(left, right, question) and strict_nodes(
            left[1][1] if a == "unit" else left, right[1][1] if b == "unit" else right, question)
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
    return legacy.equal(left, right, question)


def guarded_candidate(extraction, raw):
    span = extraction.get("span") or {}
    answer = extraction.get("answer")
    if answer is None:
        return None, extraction.get("reason")
    masked = re.sub(r"```.*?(?:```|$)", lambda m: " " * len(m[0]), raw, flags=re.S)
    markers = list(FINAL.finditer(masked))
    for earlier, later in zip(markers, markers[1:]):
        if (re.sub(r"\s+", "", earlier[1]) != re.sub(r"\s+", "", later[1])
                and not REVISION.search(masked[earlier.end():later.start()])):
            return None, "competing_final_assertions"
    if markers and markers[-1].start() > span.get("anchor", 0):
        answer, _ = legacy.first_sentence(markers[-1][1].strip())
        span = dict(start=markers[-1].start(1), end=markers[-1].start(1)+len(answer),
                    method="extended_final_marker")
    prefix = masked[max(0, span.get("start", 0)-80):span.get("start", 0)]
    following = masked[span.get("end", 0):]
    if span.get("method") == "boxed" and NEGATED_BOX.search(prefix):
        return None, "negated_final_box"
    if re.search(r"(?i)^\s*(?:[.!?]\s*)?(?:but|however)\s+(?:this|that|it)\s+"
                 r"(?:is\s+not|isn't|cannot\s+be)", following):
        return None, "disclaimed_final_answer"
    if CONDITIONAL.search(answer):
        return None, "conditional_or_branching_final"
    if re.search(r"\d\s*$", answer) and following.startswith("!"):
        return None, "incomplete_factorial_boundary"
    # Inspect the extracted value after the frozen Gold-blind reduction of a prose subject.
    try:
        final_value = legacy.clean(answer)
    except legacy.Invalid as error:
        return None, str(error)
    if set(re.findall(r"\\([A-Za-z]+)", final_value)) - ALLOWED_TEX:
        return None, "unknown_tex_in_final"
    return answer, None


def compare_one(gold, candidate, question, use_shadow):
    if use_shadow:
        expected_matrix = shadow.matrix(gold)
        if expected_matrix is not None:
            predicted_matrix = shadow.matrix(candidate)
            if predicted_matrix is None or list(map(len, expected_matrix)) != list(map(len, predicted_matrix)):
                return False
            return all(compare_one(x, y, question, False)
                       for a, b in zip(expected_matrix, predicted_matrix, strict=True)
                       for x, y in zip(a, b, strict=True))
        special = shadow.special(gold, candidate, question)
        if special is not None:
            return special[0]
    prediction = legacy.clean(candidate)
    expected = legacy.clean(gold)
    exp_parts = legacy.split_top(expected)
    pred_parts = legacy.split_top(prediction)
    if len(set(SUBPART.findall(question))) >= 2 and len(exp_parts) > 1:
        return len(exp_parts) == len(pred_parts) and all(
            compare_one(x, y, question, False) for x, y in zip(exp_parts, pred_parts))
    if (re.search(r"(?i)\b(?:how many|number of|integer|exact(?:ly)?)\b", question)
            and re.search(r"(?i)\b(?:approximately|about)\b", candidate)
            and not ROUNDING.search(question)):
        return False
    dimension = re.search(r"(?i)\b(?:find|compute|determine|what is)\s+(?:the\s+)?(area|volume)\b", question)
    cmatch = DIMENSIONAL.search(prediction)
    if dimension and cmatch and any(q[1] == cmatch[1] for q in DIMENSIONAL.finditer(question)):
        actual = cmatch[2] or {"²":"2", "³":"3"}.get(cmatch[3], "1")
        if actual != ("2" if dimension[1].lower() == "area" else "3"):
            return False
    assignee = re.compile(r"^\s*([a-z])\s*=")
    lvar, rvar = assignee.match(expected), assignee.match(prediction)
    if lvar and rvar and lvar[1] != rvar[1]:
        return False
    if re.search(r"(?i)\b(?:same domain|domain|all real|for all)\b", question):
        denominator = re.compile(r"\\frac\{[^{}]+\}\{([^{}]+)\}|/\s*(\([^()]+\)|[a-zA-Z])")
        def variable_denoms(text):
            return {re.sub(r"\s+", "", x or y).strip("()") for x,y in denominator.findall(text)
                    if re.search("[a-zA-Z]", x or y)}
        if variable_denoms(expected) != variable_denoms(prediction):
            return False
    return strict_nodes(legacy.node(gold, question, True), legacy.node(candidate, question), question)


def score(row):
    finish = row["finish_reason"]
    if finish == "length":
        return result(row, "truncated", "completion_cap")
    if finish != "stop":
        return result(row, "system_fault", "unknown_finish_reason")
    evidence = legacy.extract(row["generation"], row.get("kind", "math"))
    candidate, reason = guarded_candidate(evidence, row["generation"])
    if candidate is None:
        status = "extraction_failure" if evidence.get("answer") is None else "ambiguous_output"
        return result(row, status, reason, extraction=evidence)
    try:
        if row.get("kind") == "mcq":
            old = legacy.score(dict(row, generation="Answer: " + candidate))
            if old.get("grading_exception"):
                return result(row, "system_fault", old["grading_exception"], extraction=evidence)
            ok = old["correct"]
        else:
            golds = row.get("accepted_answers") or [row["answer"]]
            require(golds and all(isinstance(gold, str) and gold.strip() for gold in golds), "missing Gold")
            ok = False
            reasons = []
            invalid_gold = []
            for gold in golds:
                try:
                    use_shadow = row.get("shadow_compatibility", False)
                    if not (use_shadow and (shadow.matrix(gold) is not None or
                            shadow.USD_MARKER.search(gold) or shadow.EXPLICIT_LABEL.fullmatch(gold))):
                        legacy.node(gold, row["problem"], True)
                except legacy.Invalid as error:
                    invalid_gold.append(str(error))
                    continue
                try:
                    if compare_one(gold, candidate, row["problem"], use_shadow):
                        ok = True
                        break
                except legacy.Invalid as error:
                    reasons.append(str(error))
            if not ok and len(invalid_gold) == len(golds):
                return result(row, "system_fault", "gold_unparsed", gold_failure=invalid_gold)
            if not ok and reasons:
                return result(row, "extraction_failure", reasons[0], extraction=evidence)
    except (Exception, TimeoutException) as error:
        return result(row, "system_fault", type(error).__name__, detail=str(error)[:200])
    return result(row, "correct" if ok else "incorrect", None if ok else "answer_mismatch",
                  extraction=evidence, final=candidate)


def worker(conn):
    conn.send(("READY", os.getpid()))
    while (item := conn.recv()) is not None:
        index, row = item
        try:
            verdict = score(row)
        except (Exception, TimeoutException) as error:
            verdict = result(row, "system_fault", type(error).__name__, detail=str(error)[:200])
        conn.send(("RESULT", index, verdict))


def evaluate(rows):
    import runner
    runner.worker = worker
    events = []
    def run(payload):
        returned = dict(runner.guarded(payload, events))
        require(set(returned) == set(range(len(payload))), "reward worker returned incomplete rows")
        values = []
        for i, row in enumerate(payload):
            value = returned[i]
            require(value["id"] == row["id"], "reward identity mismatch")
            if "reward" not in value:
                value = result(row, "system_fault", value["reason"])
            values.append(value)
        return values
    values = run(rows)
    retry = [i for i,v in enumerate(values) if v["reward"] is None]
    if retry:
        for i, v in zip(retry, run([rows[i] for i in retry]), strict=True):
            events.append(dict(id=rows[i]["id"], kind="system_fault_retry",
                               first=values[i]["reason"], second=v["reason"]))
            values[i] = v
    return values, events
