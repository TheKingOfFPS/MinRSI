"""Outcome-Only v2.5 plus tightly scoped formatting support for official MATH answers."""
import os
import re
from decimal import Decimal

from outcome import Invalid, clean, compare, score as historical_score

MATRIX = re.compile(r"\\begin\{(pmatrix|bmatrix|Bmatrix|matrix|array|smallmatrix)\}(?:\{[clr| ]+\})?(.*?)"
                    r"\\end\{\1\}", re.S)
MONEY = re.compile(r"(-?)\s*(?:\\?\$\s*)?(-?\d{1,3}(?:,\d{3})+(?:\.\d+)?|-?\d+(?:\.\d+)?)"
                   r"\s*(?:U\.?S\.?\s+)?(?:dollars?|USD)?", re.I)
USD_MARKER = re.compile(r"\\\$|\bdollars?\b|\bUSD\b", re.I)
EXPLICIT_LABEL = re.compile(r"\\(?:text|mbox)\s*\{\s*[A-Z](?:[\s,]+[A-Z])*\s*\}\Z")
LABELS = re.compile(r"[A-Z](?:\s*(?:,|\band\b)\s*[A-Z])*\Z")


def matrix(value):
    # The legacy cleaner treats a backslash-space as spacing. Preserve TeX row separators.
    row_break = "\uE000"
    if row_break in value:
        return None
    candidate = clean(value.replace(r"\\", row_break)).replace(row_break, r"\\")
    candidate = re.sub(r"^(?:[A-Z]|\\(?:mathbf|vec)\s*\{[A-Za-z]\})\s*=\s*", "", candidate)
    match = MATRIX.fullmatch(candidate.strip())
    if not match:
        return None
    data = [list(map(str.strip, line.split("&"))) for line in re.split(r"\\\\", match[2])]
    if not 1 <= len(data) <= 10 or not 1 <= len(data[0]) <= 10:
        return None
    if any(len(line) != len(data[0]) or not all(line) for line in data):
        return None
    return data


def money(value):
    text = value.strip().strip("$") if not re.match(r"^\$\d", value) else value.strip()
    text = re.sub(r"\\(?:text|mathrm|mbox)\s*\{([^{}]*)\}", r" \1 ", text)
    text = text.replace(r"\!", "").replace(r"\boxed", "").strip().strip("{}").strip()
    match = MONEY.fullmatch(text)
    return Decimal("".join(match.groups()).replace(",", "")) if match and not (match[1] and match[2].startswith("-")) else None


def label_list(value):
    value = clean(value)
    value = re.sub(r"\\mbox\s*\{([^{}]+)\}", r"\1", value)
    value = re.sub(r",\s*and\s+", ",", value)
    return sorted(re.findall("[A-Z]", value)) if LABELS.fullmatch(value) else None


def special(gold, prediction, question):
    expected_matrix = matrix(gold) if "\\begin" in gold else None
    if expected_matrix is not None:
        actual_matrix = matrix(prediction)
        if actual_matrix is None:
            return False, "matrix_unparsed"
        if (len(expected_matrix), len(expected_matrix[0])) != (len(actual_matrix), len(actual_matrix[0])):
            return False, "matrix_shape_mismatch"
        matched = all(compare(left, right, question)["equal"]
                      for a, b in zip(expected_matrix, actual_matrix, strict=True)
                      for left, right in zip(a, b, strict=True))
        return matched, "matrix_cell_equivalence" if matched else "matrix_cell_mismatch"
    if USD_MARKER.search(gold):
        expected_money = money(gold)
        if expected_money is not None:
            actual_money = money(prediction)
            if actual_money is None:
                return False, "currency_amount_unparsed"
            ok = expected_money == actual_money
            return ok, "usd_decimal_equivalence" if ok else "currency_amount_mismatch"
    if EXPLICIT_LABEL.fullmatch(gold):
        expected, actual = label_list(gold), label_list(prediction)
        return bool(expected and actual and expected == actual), "explicit_source_labels"
    return None


def score(row):
    historical = historical_score(dict(row, answer=row.get("historical_answer", row["answer"])))
    accepted = row.get("accepted_answers") or [row["answer"]]
    fallback = dict(historical)
    fallback["historical"] = historical
    fallback["compatibility"] = None
    prediction = historical["extraction"]["answer"]
    if row.get("finish_reason") != "stop" or prediction is None:
        return fallback
    for gold in accepted:
        adjusted = historical if gold == row.get("historical_answer", row["answer"]) else historical_score(
            dict(row, answer=gold))
        try:
            result = special(gold, prediction, row["problem"])
        except Invalid as error:
            result = (False, str(error))
        if result is None:
            # Exact canonical rendering can verify a complete explicit answer even
            # when MathVerify does not support its form. Never rescue partial output.
            try:
                literal = clean(gold)
                exact = bool(literal and literal == clean(prediction) and adjusted["reason"] in (
                    "math_parse_failed", "unparsed_answer_text", "unsupported_answer_characters",
                    "incomplete_answer_list", "union_operand_unparsed"))
            except Invalid:
                exact = False
            if exact:
                result = (True, "exact_complete_final_rendering")
            else:
                result = (adjusted["correct"], None)
        ok, method = result
        combined = dict(adjusted, correct=ok, verdict="CORRECT" if ok else "INCORRECT",
                        answer_correct_for_SELF=ok, historical=historical, compatibility=method)
        if method is not None:
            combined.update(reason=None if ok else method, grading_exception=None)
        if ok:
            return combined
        fallback = combined
    return fallback
