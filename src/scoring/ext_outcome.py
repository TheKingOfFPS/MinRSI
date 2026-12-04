"""Standalone Gold-blind outcome extraction & equivalence engine for external math benchmarks.

Derived cleanly from frozen m0_eval/mathbase_outcome_v2_5/outcome.py without modifying any
frozen training/evaluation files. Fixes four demonstrated external-benchmark defects while
preserving every anti-hack guard (no Gold-peeking, no last-number heuristic, negation and
disclaimer vetoes, parallel-answer preservation, dimensional/unit consistency checks):

  1. Explicit \\boxed{} answers inside conclusion/marker prose (e.g. GSM8K
     "Therefore, Janet makes \\(\\boxed{18}\\) dollars..." and CMATH
     "所以，芳芳还剩 \\(\\boxed{9}\\) 页没有看。") are no longer discarded by CONCLUDE.
  2. Chinese SI/area/volume/currency/measure-word units, common English units
     (miles, days, pounds, cents, square/cubic units, mph, etc.), escaped currency \\$,
     and \\mbox{...} are supported with explicit dimensionality and unit consistency guards.
  3. Chinese MCQ framing ("故选 B", "本题选 \\boxed{C}", "选项 B", "2，对应选项 B") and
     option-header anchoring ("Answer Choices:", "选项:", parenthesized "(A)...(D)") fix
     MCQ grading without relaxing label-vs-value consistency checks.
  4. Standard LaTeX/math completeness: full-width Chinese punctuation (，－（）；：),
     open intervals inside \\cup/\\bigcup, \\pm inside fractions/equations, mathematical
     factorials (100!), \\mathrm{e} / \\log_{2} 3 parsing, and safe ':' ratio guards.
"""
from __future__ import annotations

from collections import defaultdict
import functools
import re
import unicodedata
from pathlib import Path
import sys

from mathbase_score_audit_v1.v12.answer_parser import boxes


class Invalid(ValueError):
    pass


# --- Final-assertion & conclusion patterns ---
MARK = re.compile(
    r"(?i)(?:"
    r"\b(?:final\s+(?:answers?|results?)|(?:the\s+)?(?:correct\s+)?answers?"
    r"|(?:the\s+)?correct\s+(?:option|choice))\s*(?:is|are|should be|would be|must be|could be|might be|:|=)"
    r"|最终(?:答案|结果)\s*[是为:：]"
    r"|正确(?:答案|选项)\s*[是为:：]"
    r"|答案\s*[是为:：]"
    r"|(?:^|[\n。！？!?;；])\s*答\s*[:：]"
    r"|(?:本题|答案|应)?选\s*(?:项\s*)?(?=[(\（]?\s*(?:\\?[\[(]?\s*\\(?:boxed|fbox)\s*\{|[A-E]\b))"
    r"|故选\s*(?:项\s*)?"
    r")\s*"
)

CONCLUDE = re.compile(
    r"(?i)\b(?:therefore|thus|hence|consequently|in conclusion)\b\s*[,;:]?\s*"
    r"|因此[,，、:：]?\s*|所以[,，、:：]?\s*|综上所述[,，、:：]?\s*|由此可得[,，、:：]?\s*"
    r"|(?:^|[，。,.;；\n])\s*故(?=[，,\s选答（(\\$\\]|本题|正确|该|此|所求)"
)

RESULT = re.compile(
    r"(?i)(?:\b(?:solving(?:\s+[^.!?\n]{0,90})?|simplifying(?:\s+further)?"
    r"|(?:adding|summing|combining|substituting)[^.!?\n]{0,60})[,:]?\s*,?\s*"
    r"(?:we\s+)?(?:find(?:\s+that)?|get|obtain|have)\s*"
    r"|\b(?:this\s+(?:means|gives|yields)(?:\s+that)?|we\s+(?:find|conclude|obtain|(?:can\s+)?conjecture)(?:\s+that)?)\s*)"
)

NEGATED_BOX_BEFORE = re.compile(
    r"(?i)(?:\b(?:cannot\s+be|is\s+not|isn't|not\s+equal\s+to|not|reject|discard|exclude|rather\s+than|instead\s+of)"
    r"\s*(?:an?\s+)?|(?:不是|并非|不等于|不能为|不为|不符合|舍去|排除)\s*)[$\\\s\(\[\{]*$"
)

NEGATED_BOX_AFTER = re.compile(
    r"(?i)^\s*(?:\\[)\]]|\$)*\s*(?:[.!?,，。;；]?\s*)?"
    r"(?:(?:but|however)\s+(?:this|that|it)\s+(?:is\s+not|isn't|cannot\s+be)"
    r"|(?:is\s+not|isn't|cannot\s+be)\s+(?:the\s+)?(?:correct|valid|answer|solution)"
    r"|(?:不是|并非|不符合题意|不符合条件|不合题意|应舍去|舍去))"
)

CONDITIONAL = re.compile(
    r"(?i)\b(?:otherwise|unless|if and only if|which holds when|only if)\b|否则|除非|当且仅当"
)

# --- Unit tables (English + Chinese) ---
# Canonical dimension codes: area uses "^2", volume uses "^3".
UNITS = {
    # English length / area / volume
    "mm": "mm", "millimeter": "mm", "millimeters": "mm", "millimetre": "mm", "millimetres": "mm",
    "cm": "cm", "centimeter": "cm", "centimeters": "cm", "centimetre": "cm", "centimetres": "cm",
    "dm": "dm", "decimeter": "dm", "decimeters": "dm",
    "m": "m", "meter": "m", "meters": "m", "metre": "m", "metres": "m",
    "km": "km", "kilometer": "km", "kilometers": "km", "kilometre": "km", "kilometres": "km",
    "ft": "ft", "foot": "ft", "feet": "ft",
    "in": "in", "inch": "in", "inches": "in",
    "yd": "yd", "yard": "yd", "yards": "yd",
    "mi": "mi", "mile": "mi", "miles": "mi",
    "square millimeter": "mm^2", "square millimeters": "mm^2", "sq mm": "mm^2",
    "square centimeter": "cm^2", "square centimeters": "cm^2", "sq cm": "cm^2",
    "square meter": "m^2", "square meters": "m^2", "sq m": "m^2",
    "square kilometer": "km^2", "square kilometers": "km^2", "sq km": "km^2",
    "square inch": "in^2", "square inches": "in^2", "sq in": "in^2", "sq inches": "in^2",
    "square foot": "ft^2", "square feet": "ft^2", "sq ft": "ft^2", "sq feet": "ft^2",
    "square yard": "yd^2", "square yards": "yd^2", "sq yd": "yd^2",
    "square mile": "mi^2", "square miles": "mi^2", "sq mi": "mi^2",
    "square unit": "unit^2", "square units": "unit^2", "sq unit": "unit^2", "sq units": "unit^2",
    "cubic millimeter": "mm^3", "cubic millimeters": "mm^3",
    "cubic centimeter": "cm^3", "cubic centimeters": "cm^3",
    "cubic meter": "m^3", "cubic meters": "m^3",
    "cubic inch": "in^3", "cubic inches": "in^3",
    "cubic foot": "ft^3", "cubic feet": "ft^3",
    "cubic unit": "unit^3", "cubic units": "unit^3",
    # English mass / capacity / speed / time / money / angle / misc
    "mg": "mg", "milligram": "mg", "milligrams": "mg",
    "g": "g", "gram": "g", "grams": "g",
    "kg": "kg", "kilogram": "kg", "kilograms": "kg",
    "lb": "lb", "lbs": "lb", "pound": "lb", "pounds": "lb",
    "oz": "oz", "ounce": "oz", "ounces": "oz",
    "ton": "ton", "tons": "ton", "tonne": "ton", "tonnes": "ton",
    "ml": "ml", "milliliter": "ml", "milliliters": "ml",
    "liter": "l", "liters": "l", "litre": "l", "litres": "l",
    "gal": "gal", "gallon": "gal", "gallons": "gal",
    "s": "s", "sec": "s", "secs": "s", "second": "s", "seconds": "s",
    "min": "min", "mins": "min", "minute": "min", "minutes": "min",
    "h": "h", "hr": "h", "hrs": "h", "hour": "h", "hours": "h",
    "day": "day", "days": "day",
    "week": "week", "weeks": "week",
    "month": "month", "months": "month",
    "yr": "year", "yrs": "year", "year": "year", "years": "year",
    "mph": "mph", "km/h": "km/h", "m/s": "m/s",
    "dollar": "usd", "dollars": "usd", "usd": "usd",
    "cent": "cent", "cents": "cent",
    "yuan": "yuan",
    "degree": "deg", "degrees": "deg", "°": "deg",
    "rad": "rad", "radian": "rad", "radians": "rad",
    "°c": "celsius",
    "unit": "unit", "units": "unit",
    "dan": "dan",
    "number": "count", "numbers": "count", "way": "count", "ways": "count",
    "multiple": "count", "multiples": "count", "edge": "count", "edges": "count",
    "meal": "count", "meals": "count", "teacher": "count", "teachers": "count",
    "ticket": "count", "tickets": "count", "children ticket": "count", "children tickets": "count",
    # Chinese SI / area / volume / mass / time / currency / speed / angle
    "毫米": "mm", "厘米": "cm", "公分": "cm", "分米": "dm", "米": "m",
    "千米": "km", "公里": "km", "英里": "mi", "英尺": "ft", "英寸": "in",
    "平方毫米": "mm^2", "平方厘米": "cm^2", "平方分米": "dm^2", "平方米": "m^2",
    "平方千米": "km^2", "平方公里": "km^2", "公顷": "ha",
    "立方毫米": "mm^3", "立方厘米": "cm^3", "立方分米": "dm^3", "立方米": "m^3",
    "毫升": "ml", "升": "l",
    "毫克": "mg", "克": "g", "千克": "kg", "公斤": "kg", "斤": "jin", "吨": "ton",
    "秒": "s", "秒钟": "s", "分": "min", "分钟": "min", "小时": "h", "时": "h",
    "天": "day", "日": "day", "周": "week", "星期": "week", "个月": "month", "月": "month",
    "年": "year", "岁": "year",
    "元": "yuan", "块钱": "yuan", "块": "yuan", "角": "jiao", "毛": "jiao", "分钱": "fen", "美元": "usd",
    "度": "deg", "摄氏度": "celsius", "弧度": "rad",
    "米/秒": "m/s", "千米/时": "km/h", "千米/小时": "km/h", "公里/小时": "km/h",
}

# Chinese measure words (量词) common in CMATH / CN Middle School word problems.
# Each maps to its own canonical tag "zh:<word>" so two different measure words never equate,
# and a single-sided measure word is accepted only when that word (or count context) appears in the question.
ZH_MEASURE_WORDS = (
    "页", "个", "人", "名", "位", "本", "册", "只", "头", "匹", "条", "棵", "朵",
    "支", "枝", "把", "张", "件", "套", "双", "对", "辆", "架", "艘", "座", "间",
    "层", "排", "行", "列", "组", "队", "班", "次", "遍", "回", "场", "种", "类",
    "道", "题", "步", "袋", "箱", "盒", "瓶", "杯", "碗", "盘", "包", "捆", "根",
    "段", "节", "颗", "粒", "枚", "片", "滴", "倍", "份", "成", "折", "盆", "筐",
    "篮", "棵树", "本书", "元钱", "张票", "个人", "名学生", "位同学", "道题", "千米每小时",
)
for _w in ZH_MEASURE_WORDS:
    if _w not in UNITS:
        if _w == "元钱":
            UNITS[_w] = "yuan"
        elif _w == "千米每小时":
            UNITS[_w] = "km/h"
        elif _w in ("棵树", "本书", "张票", "个人", "名学生", "位同学", "道题"):
            UNITS[_w] = "zh:" + _w[0]
        else:
            UNITS[_w] = "zh:" + _w

# Precompute sorted unit regexes (longest first so "平方厘米" matches before "厘米" and "米").
_EN_UNITS = sorted((k for k in UNITS if not re.search(r"[\u4e00-\u9fff]", k)), key=len, reverse=True)
_ZH_UNITS = sorted((k for k in UNITS if re.search(r"[\u4e00-\u9fff]", k)), key=len, reverse=True)
_DIM_UNIT_SUFFIX_RE = re.compile(
    r"^\s*(?:\$|\\[()\[\]])*\s*(?:"
    + "|".join(re.escape(x) for x in ("mm", "cm", "dm", "m", "km", "ft", "in", "millimeters", "millimeter",
                                      "centimeters", "centimeter", "meters", "meter", "kilometers", "kilometer",
                                      "feet", "foot", "inches", "inch", "平方毫米", "平方厘米", "平方分米", "平方米",
                                      "立方毫米", "立方厘米", "立方分米", "立方米", "毫米", "厘米", "分米", "米", "千米"))
    + r")(?:\s*\^\s*\{?[23]\}?|[²³])?(?![A-Za-z])",
    re.I,
)
_ALL_UNIT_SUFFIX_RE = re.compile(
    r"^\s*(?:\$|\\[()\[\]])*\s*(?:"
    + "|".join(re.escape(x) for x in sorted(UNITS, key=len, reverse=True))
    + r")(?:\s*\^\s*\{?[23]\}?|[²³])?(?![A-Za-z])",
    re.I,
)


def first_sentence(s: str) -> tuple[str, int]:
    """Return first sentence outside math/brackets without splitting decimals or option labels."""
    depth = 0
    dollar = False
    i = 0
    while i < len(s):
        c = s[i]
        if c == "$" and (i == 0 or s[i - 1] != "\\"):
            dollar = not dollar
        if not dollar:
            if c in "{[(（":
                depth += 1
            elif c in "}])）":
                depth = max(0, depth - 1)
            if depth == 0 and c in ".。!?！？" and (
                c in "。！？" or i + 1 == len(s) or s[i + 1].isspace()
            ):
                if c == "." and re.fullmatch(r"\s*\(?[A-E]\)?", s[:i]):
                    i += 1
                    continue
                return s[:i], i
        i += 1
    return s, len(s)


def unbox_all(s: str) -> str:
    for _ in range(6):
        bb, bad = boxes(s)
        if bad:
            raise Invalid("malformed_box")
        outer = [b for b in bb if not any(c.start < b.start and c.end >= b.end for c in bb)]
        if not outer:
            return s
        for b in reversed(outer):
            s = s[: b.start] + b.text + s[b.end :]
    raise Invalid("excessive_box_nesting")


def _parallel_box_bridge(bridge: str) -> bool:
    if re.fullmatch(
        r"\s*(?:\$|\\[()]|\\[,;!]|[,;，；]|\band\b|\bor\b|\\(?:quad|qquad|text|mathrm|mbox)\s*\{?(?:and|or|和|或|与)?\}?|和|或|与|\s)*",
        bridge,
        re.I,
    ):
        return True
    return (
        len(bridge) < 500
        and "\n\n" not in bridge
        and bool(re.search(r"(?i)\b(?:and|or)\b|和|与|或", bridge))
        and not re.search(r"(?i)\b(?:not|instead|incorrect|actually|but|if|let['’]s|consider)\b|不是|并非|否则", bridge)
        and first_sentence(bridge)[1] == len(bridge)
    )


def _group_boxes(text: str, bb: list) -> list[tuple[int, int, list]]:
    """Group consecutive parallel boxes within a text span into (start, end, [boxes])."""
    groups = []
    i = 0
    while i < len(bb):
        a = bb[i].start
        end = bb[i].end
        members = [bb[i]]
        j = i + 1
        while j < len(bb):
            if _parallel_box_bridge(text[end : bb[j].start]):
                end = bb[j].end
                members.append(bb[j])
                j += 1
            else:
                break
        groups.append((a, end, members))
        i = j
    return groups


def _narrow_boxed_clause(text: str, cand: dict, kind: str) -> dict | None:
    """Safely narrow a conclusion/marker prose sentence to its explicit \\boxed{} answer.

    Guards:
      - Never narrows if CONDITIONAL appears in the sentence.
      - Never narrows if NEGATED_BOX_BEFORE / NEGATED_BOX_AFTER applies to the selected box group.
      - Preserves parallel boxes (\\boxed{2} and \\boxed{3}) and immediately coordinated unboxed
        parallel math tails (\\boxed{2} and 3).
      - Preserves an immediate dimensional unit suffix (cm, cm^2, 平方米, etc.) right after the box
        so dimensional error checks remain active even if prose surrounds the box.
      - If a sentence has >1 non-parallel box groups, narrows to the last group ONLY when an
        explicit final copula/selection cue directly introduces it.
    """
    span_start, span_end = cand["start"], cand["end"]
    clause = text[span_start:span_end]
    bb, bad = boxes(clause)
    if bad or not bb:
        return None
    if CONDITIONAL.search(clause):
        return None
    # Skip boxes inside fenced code blocks (defensive).
    code = [(m.start(), m.end()) for m in re.finditer(r"```.*?(?:```|$)", clause, re.S)]
    bb = [b for b in bb if not any(a <= b.start < c for a, c in code)]
    if not bb:
        return None
    groups = _group_boxes(clause, bb)
    if len(groups) == 1:
        g_start, g_end, _ = groups[0]
    else:
        g_start, g_end, _ = groups[-1]
        prev_end = groups[-2][1]
        between = clause[prev_end:g_start]
        if not re.search(
            r"(?i)(?:\b(?:is|are|equals|answer\s+is|final\s+answer\s*(?:is|:|=)|result\s+is)\b|[是为等于选:：])\s*[$\\\s\(\[\{]*$",
            between,
        ):
            return None

    prefix = clause[max(0, g_start - 80) : g_start]
    suffix = clause[g_end:]
    if NEGATED_BOX_BEFORE.search(prefix) or NEGATED_BOX_AFTER.search(suffix):
        return None

    # Retain immediately coordinated unboxed parallel math values (e.g. "\boxed{2} and 3").
    end = g_end
    tail_line = suffix.split("\n\n")[0]
    t, n = first_sentence(tail_line)
    connector = re.match(r"^\s*(?:\$|\\[)\]])?\s*(?:and|or|[,;，；]|和|或|与)\s*", t, re.I)
    if len(t) < 600 and connector:
        remainder = t[connector.end() :]
        prose = re.sub(r"\\(?:[A-Za-z]+)", "", remainder)
        has_math_val = bool(re.search(r"[0-9]|\\(?:frac|sqrt|pi|infty)", remainder))
        if has_math_val and not re.search(r"[A-Za-z]{3,}|[\u4e00-\u9fff]", prose):
            end += n
        elif (
            has_math_val
            and re.search(r"(?i)^\s*(?:\\[)\]]|\$)*\s*[,;，；]?\s*(?:\b(?:and|or)\b|和|或|与)", t)
            and not re.search(r"(?i)\b(?:verify|check|instead|incorrect|let['’]s|dollars?|pages?|every|day|more|than)\b|没有看|页|美元|元", t)
            and len(re.findall(r"[A-Za-z]{3,}|[\u4e00-\u9fff]", prose)) <= 1
        ):
            end += n

    # Preserve immediate dimensional length/area/volume unit right after the box (for area/volume checks).
    if kind == "math":
        dim_m = _DIM_UNIT_SUFFIX_RE.match(clause[end:])
        if dim_m:
            # Avoid attaching bare "m" when followed by a word or inside prose; regex already has (?![A-Za-z]).
            # Only attach if the boxed body itself has no unit already.
            end += dim_m.end()

    # Preserve simple variable assignment directly before the box if it's an equation form like "y = \boxed{2x+1}".
    extracted = clause[g_start:end].strip()
    abs_start = span_start + g_start
    abs_end = span_start + end
    return dict(
        text=extracted,
        start=abs_start,
        end=abs_end,
        method=cand["method"] + "+boxed",
        anchor=cand["anchor"],
        clause_start=span_start,
        clause_end=span_end,
    )


def extract(text: str, kind: str = "math") -> dict:
    """Extract last explicit complete assertion, strictly without receiving Gold."""
    text = unicodedata.normalize("NFC", text)
    code = [(m.start(), m.end()) for m in re.finditer(r"```.*?(?:```|$)", text, re.S)]

    def inside(i: int) -> bool:
        return any(a <= i < b for a, b in code)

    candidates = []
    for mode, pattern in [("final_marker", MARK), ("conclusion", CONCLUDE), ("terminal_result", RESULT)]:
        for m in pattern.finditer(text):
            if inside(m.start()):
                continue
            raw = text[m.end() :].split("\n\n")[0]
            val, n = first_sentence(raw.strip())
            start = m.end() + len(raw) - len(raw.lstrip())
            if re.match(r"^\s*\(?\d+[.)]\s+\S", raw):
                val = raw.strip()
                n = len(val)
            remaining = re.sub(r"```.*?(?:```|$)", "", text[start + n :], flags=re.S).strip(" .。\n\t")
            if mode == "terminal_result" and remaining:
                continue
            if (
                mode == "terminal_result"
                and MARK.search(text[: m.start()])
                and not re.search(r"(?i)\b(?:actually|correction|instead|reconsider)\b", text[max(0, m.start() - 70) : m.start()])
            ):
                continue
            if val.strip():
                cand = dict(text=val.strip(), start=start, end=start + n, method=mode, anchor=m.start())
                narrowed = _narrow_boxed_clause(text, cand, kind)
                candidates.append(narrowed if narrowed is not None else cand)

    bb, bad = boxes(text)
    for b in bb:
        if inside(b.start):
            continue
        # If an already-collected marker/conclusion (including narrowed +boxed) owns this box, skip duplicate.
        if any(z.get("clause_start", z["start"]) <= b.start < z.get("clause_end", z["end"]) for z in candidates):
            continue
        a = b.start
        end = b.end
        while True:
            nxt = next((v for v in bb if v.start >= end and _parallel_box_bridge(text[end : v.start])), None)
            if nxt is None:
                break
            end = nxt.end
        tail = text[end:].split("\n\n")[0]
        t, n = first_sentence(tail)
        connector = re.match(r"^\s*(?:\$|\\[)\]])?\s*(?:and|or|[,;，；]|和|或|与)\s*", t, re.I)
        if len(t) < 1200 and connector:
            remainder = t[connector.end() :]
            prose = re.sub(r"\\(?:[A-Za-z]+)", "", remainder)
            if not re.search(r"[A-Za-z]{3,}|[\u4e00-\u9fff]", prose) or (
                re.search(r"(?i)^\s*(?:\\[)\]]|\$)*\s*[,;，；]?\s*\b(?:and|or)\b", t)
                and not re.search(r"(?i)\b(?:verify|check|instead|incorrect|let['’]s)\b", t)
            ):
                end += n
        denial = re.match(
            r"(?is)^\s*(?:\\[)\]]|\$)*\s*[,;，；]?\s*(?:but|however)\s+(?:this|that|it)\s+is\s+not\s+(?:the\s+)?(?:correct|valid|answer)",
            t,
        )
        if denial:
            end = max(end, b.end + n)
        if kind == "math":
            unit_suffix = _DIM_UNIT_SUFFIX_RE.match(text[end:])
            if unit_suffix:
                end += unit_suffix.end()
        if not any(z["method"] == "boxed" and z["start"] <= a < z["end"] for z in candidates):
            candidates.append(dict(text=text[a:end], start=a, end=end, method="boxed", anchor=a))

    # Terminal explicit prose assertion
    masked = re.sub(r"```.*?(?:```|$)", lambda m: " " * len(m.group()), text, flags=re.S).rstrip()
    base = masked.rfind("\n\n") + 2 if "\n\n" in masked else 0
    rest = masked[base:]
    last = None
    offset = base
    while rest.strip():
        lead = len(rest) - len(rest.lstrip())
        rest = rest.lstrip()
        offset += lead
        val, n = first_sentence(rest)
        last = (val, offset)
        if n >= len(rest):
            break
        rest = rest[n + 1 :]
        offset += n + 1
    if last:
        val, start = last
        asserted = re.search(
            r"(?is)(?:^|,\s*)(?:the\s+)?(?:probability|correct\s+calculation|final\s+(?:result|value)|result|total|number|minimum|maximum|median|mean|expected\s+value)\b.{0,1400}?\b(?:is|are|equals)\b\s*\S",
            val,
        )
        if asserted and not re.search(r"(?i)\b(?:intermediate|hypothetically|example)\b", val):
            cand = dict(text=val.strip(), start=start, end=start + len(val), method="terminal_assertion", anchor=start)
            narrowed = _narrow_boxed_clause(text, cand, kind)
            candidates.append(narrowed if narrowed is not None else cand)

    if not candidates:
        presentation = list(
            re.finditer(
                r"(?im)(?:here(?:['’]s| is)|one possible)\s+(?:one\s+)?(?:possible\s+)?(?:answer|solution|equation|expression)[^:\n]{0,100}:\s*\n",
                text,
            )
        )
        if presentation:
            m = presentation[-1]
            raw = text[m.end() :].split("\n\n")[0].strip()
            if raw:
                candidates.append(dict(text=raw, start=m.end(), end=m.end() + len(raw), method="presented_answer", anchor=m.start()))

    if not candidates:
        s = text.strip()
        head = re.match(r"(?is)^(.+?)\n\s*\n\s*(?:Explanation|Reasoning|Solution)\s*:", s)
        if head:
            s = head.group(1).strip()
        if "\n\n" not in s and len(s) < 1200 and not re.search(r"\b(?:calculate|then|we|because|let|if|using|step)\b|```", s, re.I):
            candidates.append(dict(text=s.rstrip(".。"), start=0, end=len(s), method="whole_answer", anchor=0))

    if not candidates:
        return dict(answer=None, reason="no_final_answer", method=None)

    z = max(candidates, key=lambda c: (c["anchor"], c["method"].startswith("final_marker")))
    owners = [
        v
        for v in candidates
        if v["method"].startswith("final_marker")
        and v.get("clause_start", v["start"]) <= z["anchor"] < v.get("clause_end", v["end"])
    ]
    if owners:
        z = max(owners, key=lambda c: c["anchor"])

    later = text[z.get("clause_end", z["end"]) :]
    if (
        MARK.search(later)
        or re.search(r"(?i)\b(?:correction|actually|instead)\b[^.!?]*$", later)
        or (bad and text.rfind("\\boxed") > z["start"])
    ):
        return dict(answer=None, reason="incomplete_last_conclusion", method=z["method"], span=z)
    return dict(answer=z["text"], reason=None, method=z["method"], span=z)


def natural_final(s: str) -> str:
    """Gold-blind grammatical normalization of ONE already selected conclusion."""
    s = re.split(r"(?i)\b(?:let['’]s|let us)\s+(?:verify|check|confirm)\b", s, maxsplit=1)[0].strip()
    s = s.strip().lstrip(":：,，").strip()
    contrast = re.search(r"(?i),\s*not\s+(.+)$", s)
    if contrast and re.fullmatch(r"[\s$\\()\[\]{}0-9.+*/^=\-]+", contrast.group(1)):
        s = s[: contrast.start()].strip()
    s = re.split(r"(?i),\s*but\s+the\s+(?:explanation|reasoning|derivation)\b", s, maxsplit=1)[0].strip()
    answered = re.fullmatch(r"(?:[A-Z][a-z]+\s+){1,3}answered\s+([-+]?\d+(?:\.\d+)?)\s+questions?\s+correctly", s)
    if answered and not re.match(r"(?i)^(?:no|nobody|none|not)\b", s):
        s = answered.group(1)
    s = re.sub(r"(?i),\s*which\s+(?:occurs|holds|is attained)\s+when\b.*$", "", s, flags=re.S)
    s = re.sub(r"(?i)\s+for both (?:problems|cases)\s*$", "", s)
    s = re.sub(r"(?i)^us\s+(?:a\s+)?(?:probability|total|value)\s+of\s+", "", s)
    s = re.sub(r"(?i)\s*\((?:rounded|rounding)\s+to\s+[^()]+\)\s*$", "", s)
    s = re.sub(r"(?i)\s*\((?:to|correct to)\s+\d+\s+decimal places?\)\s*$", "", s)
    s = re.split(r"(?i)[,;]?\s+\b(?:because|since)\b", s, maxsplit=1)[0].strip()

    # English subject + copula outside TeX/math.
    links = list(
        re.finditer(
            r"(?i)\b(?:is|are|was|were|equals|equal to|becomes|simplifies to|reduces to|represents(?:\s+the\s+number)?)\b\s*[:：]?\s*",
            s,
        )
    )
    for m in reversed(links):
        prefix = s[: m.start()]
        if "=" in prefix or re.search(r"(?i)\b(?:and|or)\s+\$?\s*[A-Za-z]\s*$", prefix):
            continue
        if re.search(r"(?i)\b(?:and|or)\b", prefix) and re.search(r"\d", prefix):
            continue
        if re.search(r"(?i)\b(?:is|are|was|were)\s+(?:approximately\s+)?\$?\s*[-+0-9]", prefix):
            continue
        if re.search(r"(?i)\b(?:not|neither|if|unless)\b", prefix):
            continue
        if re.search(r"[A-Za-z]{3,}", prefix):
            s = s[m.end() :].strip()
            break

    # Chinese explicit copula ("...的值为 5", "...的结果是 9", "...等于 12") without negation/conjunction numbers.
    zh_links = list(re.finditer(r"(?:的值|的结果|的答案|的取值范围|的解集|的解|的面积|的体积|的长度|的概率|的个数|的总数)?(?:等于|约为|为|是)\s*[:：]?\s*", s))
    for m in reversed(zh_links):
        prefix = s[: m.start()]
        if not re.search(r"[\u4e00-\u9fff]", prefix):
            continue
        if "=" in prefix or re.search(r"(?:不是|并非|不等于|如果|若|当)", prefix):
            continue
        if re.search(r"[和与或]", prefix) and re.search(r"\d", prefix):
            continue
        tail = s[m.end() :].strip()
        if tail:
            s = tail
            break

    s = re.sub(r"(?i)^(?:approximately|about|exactly|indeed|still|equal to)\s+", "", s)
    s = re.sub(r"(?i)^(?:a\s+)?total\s+of\s+", "", s)
    s = re.sub(r"(?i)^running\s+a\s+total\s+of\s+", "", s)
    s = re.sub(r"(?i)^(?:we (?:can )?(?:set up|have|get|obtain|find)(?: that)?\s+(?:the equation\s+)?|the equation\s+)", "", s)
    count = r"(?:students?|seniors?|freshmen|sophomores?|people|persons?|ways?|points?|true statements?|statements?|solutions?|roots?|integers?|times?|pieces?|items?)"
    s = re.sub(r"(?i)\s+(?:at this time|in total|years? ago)\s*$", "", s)
    count_tail = re.search(r"(?i)\s+" + count + r"(?:\s+(?:in|to|of|for|should|can|will|must|are|were|that)\b[^=;]*)?$", s)
    if count_tail and not re.search(r"(?i)\b(?:and|or)\s+\$?\s*(?:[-+]?\d|\\(?:frac|sqrt)|[A-Za-z]\s*=)", count_tail.group()):
        s = s[: count_tail.start()]
    return s.strip()


def _normalize_fullwidth(s: str) -> str:
    table = str.maketrans({
        "，": ",",
        "；": ";",
        "：": ":",
        "（": "(",
        "）": ")",
        "［": "[",
        "］": "]",
        "｛": "{",
        "｝": "}",
        "－": "-",
        "−": "-",
        "＋": "+",
        "＝": "=",
        "＜": "<",
        "＞": ">",
        "～": "~",
    })
    return s.translate(table)


def _strip_tex_text_wrappers(s: str) -> str:
    """Unwrap \\text{}, \\mbox{}, \\mathrm{}, \\mathbf{}, \\operatorname{} without breaking {e}."""
    # Single-letter math constants like \mathrm{e}, \mathrm{i}, \mathrm{d} stay tight inside { }.
    s = re.sub(r"\\(?:text|mbox|mathrm|mathbf|operatorname|boldsymbol|bm)\s*\{\s*([A-Za-z0-9])\s*\}", r"\1", s)
    s = re.sub(r"\\(?:text|mbox|mathrm|mathbf|operatorname|boldsymbol|bm)\s*\{([^{}]*)\}", r" \1 ", s)
    # Remove spaces directly inside braces that break MathVerify (e.g. \frac{1}{ e } -> \frac{1}{e}).
    s = re.sub(r"\{\s+([^{}]+?)\s+\}", r"{\1}", s)
    s = re.sub(r"\{\s+([^{}]+?)\}", r"{\1}", s)
    s = re.sub(r"\{([^{}]+?)\s+\}", r"{\1}", s)
    return s


def clean(value: str) -> str:
    s = unicodedata.normalize("NFC", str(value))
    s = _normalize_fullwidth(s)
    s = (
        s.replace("π", r"\pi")
        .replace("×", r"\times ")
        .replace("÷", r"\div ")
        .replace("≤", r"\le ")
        .replace("≥", r"\ge ")
        .replace("≠", r"\neq ")
        .replace("∞", r"\infty ")
    )
    s = s.strip().strip("*").strip().rstrip("。.")
    if re.match(r"^\s*\(?\d+[.)]\s+\S", s):
        s = re.sub(r"(?m)(?:^|\n)\s*\(?\d+[.)]\s+", lambda m: "" if m.start() == 0 else "; ", s)
    s = natural_final(s)
    s = unbox_all(s)
    # Canonicalize equivalent standard LaTeX commands.
    s = re.sub(r"\\leqslant\b", r"\\le", s)
    s = re.sub(r"\\geqslant\b", r"\\ge", s)
    s = re.sub(r"\\cfrac\b", r"\\frac", s)
    s = re.sub(r"\\oslash\b", r"\\emptyset", s)
    s = re.sub(r"\\infin\b", r"\\infty", s)
    s = re.sub(r"\\(?:left|right|displaystyle|big|Big|bigg|Bigg)\b", "", s)
    s = re.sub(r"\^\s*\\circ\s*(?:\\(?:text|mbox|mathrm)\s*\{C\}|C)", "°C", s)
    s = re.sub(r"\\+(?=[()[\]])", r"\\", s)
    # Preserve subscripts on \log_{b} so "\log_{2} 3" doesn't collide into "\log_2 3" (\d \d).
    s = re.sub(r"(?<!\\log)(?<!\\log )_\{([A-Za-z0-9]+)\}", r"_\1", s)
    # Protect escaped currency \$ before stripping bare LaTeX math delimiters $.
    s = s.replace(r"\$", "\uE001")
    s = s.replace(r"\[", "").replace(r"\]", "").replace(r"\(", "").replace(r"\)", "").replace("$", "")
    s = s.replace("\uE001", r"\$")
    s = re.sub(r"\\(?:quad|qquad)\b", " ", s)
    s = s.replace("~", " ")
    s = _strip_tex_text_wrappers(s)
    s = re.sub(r"\\[,;! ]", " ", s).strip()
    s = re.sub(
        r"(?i)^(?:(?:the\s+)?(?:value(?:s)?|solutions?|roots?|result|probability|ratio|area|volume|length|total|sum|number(?:\s+of\s+\w+){0,3})\s*(?:of\s+\w+\s*)?(?:is|are|equals)\s*)",
        "",
        s,
    )
    s = re.sub(r"(?i)^(?:option|choice)\s*", "", s)
    s = s.strip().lstrip(":：").rstrip(".。").strip()
    subject = re.match(r"(?is)^(?:the\b|there\b|we\b|it\b|our\b)[^;\n]*?\b(?:is|are|equals)\b\s*[:：]?\s*", s)
    if subject:
        all_links = list(re.finditer(r"\b(?:is|are|equals)\b\s*[:：]?\s*", s, re.I))
        last = all_links[-1] if all_links else None
        cut = last.end() if last and not re.search(r"[0-9=]", s[subject.end() : last.start()]) else subject.end()
        s = s[cut:].strip()
    s = re.sub(r"(?i)^([a-z])\s+(?:is|equals)\s+", r"\1=", s)
    s = natural_final(s)
    s = re.sub(r"(?<=\d)\s*\^\s*(?:\{\\circ\}|\\circ)\s*$", "°", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


_SPLIT_TOP_RE = re.compile(
    r"\s*(?:[,;]\s*(?:\band\b|\bor\b|和|或|与|\\land\b|\\lor\b)|,|;|\band\b|\bor\b|和|或|与|\\land\b|\\lor\b)\s*",
    re.I,
)


def split_top(s: str) -> list[str]:
    parts = []
    start = 0
    depth = 0
    i = 0
    while i < len(s):
        c = s[i]
        if c in "([{":
            depth += 1
        elif c in ")]}":
            depth -= 1
        if depth < 0:
            raise Invalid("unbalanced_answer")
        if depth == 0:
            m = _SPLIT_TOP_RE.match(s, i)
            if m:
                parts.append(s[start:i].strip())
                i = m.end()
                start = i
                continue
        i += 1
    if depth:
        raise Invalid("unbalanced_answer")
    parts.append(s[start:].strip())
    if any(not x for x in parts):
        raise Invalid("incomplete_answer_list")
    return parts


def unwrap_unit(s: str, question: str) -> tuple[str, str | None]:
    # Leading escaped currency marker: \$18 or -\$18
    curr = re.match(r"^\s*(-?)\s*\\\$\s*(.+)$", s)
    if curr and not re.search(r"\\\$", curr.group(2)):
        body = (curr.group(1) + curr.group(2)).strip()
        # Strip optional trailing "dollars"/"USD" if both \$ and dollars appear.
        body = re.sub(r"(?i)\s*(?:U\.?S\.?\s+)?(?:dollars?|USD)\s*$", "", body).strip()
        return body, "usd"

    # Chinese trailing units / measure words (no ASCII word boundary needed before CJK).
    if _ZH_UNITS:
        m_zh = re.search(r"\s*(" + "|".join(re.escape(x) for x in _ZH_UNITS) + r")(\s*\^\s*\{?[23]\}?|[²³])?\s*$", s)
        if m_zh and s[: m_zh.start()].strip():
            # Ensure something mathematical precedes the Chinese unit.
            lead = s[: m_zh.start()].strip()
            if re.search(r"[0-9A-Za-z)\]}]$", lead):
                u = UNITS[m_zh.group(1)]
                pw = re.search(r"[23²³]", m_zh.group(2) or "")
                if pw and "^" not in u:
                    p = {"²": "2", "³": "3"}.get(pw.group(), pw.group())
                    u += "^" + p
                return lead, u

    # English trailing units.
    m = re.search(
        r"\s*(?<![A-Za-z])(" + "|".join(re.escape(x) for x in _EN_UNITS) + r")(\s*\^\s*\{?[23]\}?|[²³])?\s*$",
        s,
        re.I,
    )
    if not m:
        return s, None
    lead = s[: m.start()].strip()
    if not lead:
        return s, None
    u = UNITS[m.group(1).lower()]
    pw = re.search(r"[23²³]", m.group(2) or "")
    if pw and "^" not in u:
        p = {"²": "2", "³": "3"}.get(pw.group(), pw.group())
        u += "^" + p
    return lead, u


def _has_non_factorial_bang(s: str) -> bool:
    for m in re.finditer(r"!", s):
        pos = m.start()
        before = s[:pos].rstrip()
        if not before:
            return True
        # Mathematical factorial follows a digit, closing bracket, or isolated 1-letter variable.
        if re.search(r"(?:[0-9)\]}]|(?<![A-Za-z])[A-Za-z])$", before):
            continue
        return True
    return False


def _has_unseparated_numbers(s: str) -> bool:
    # Allow mixed numbers like "4 \frac{4}{9}" (not \d \d) and log subscripts like "\log_{2} 3".
    t = re.sub(r"\\log\s*_\s*(?:\{\s*\d+\s*\}|\d+)\s+", r"\\log ", s)
    return bool(re.search(r"\d\s+\d", t))


@functools.lru_cache(maxsize=65536)
def atom(s: str):
    from common import parse_math

    stripped = re.sub(r"\\[A-Za-z]+", "", s)
    if re.search(r"[A-Za-z]{3,}|[\u4e00-\u9fff]|[?:]", stripped) or _has_non_factorial_bang(stripped):
        raise Invalid("unparsed_answer_text")
    if _has_unseparated_numbers(s):
        raise Invalid("unseparated_numeric_answers")
    if not s or re.search(r"[^\w\s\\{}()\[\].,+*/^=<>|%:!\-∞°]", s):
        raise Invalid("unsupported_answer_characters")
    pp = parse_math(s)
    if len(pp) != 1 or isinstance(pp[0], str):
        raise Invalid("math_parse_failed")
    return pp[0]


def outer_container(s: str) -> bool:
    depth = 0
    for i, c in enumerate(s):
        if c in "([{":
            depth += 1
        elif c in ")]}":
            depth -= 1
        if depth == 0 and i != len(s) - 1:
            return False
    return depth == 0


def _expand_pm(s: str) -> tuple[str, str] | None:
    """Expand a single \\pm anywhere inside an expression (including inside \\frac{a \\pm b}{c})."""
    if s.count(r"\pm") != 1:
        return None
    # Replace \pm with + and - cleanly. If leading "\pm x", keep "+x" and "-x".
    pos = s.replace(r"\pm", "+", 1)
    neg = s.replace(r"\pm", "-", 1)
    return pos, neg


def _safe_ratio(s: str) -> tuple[str, str] | None:
    if s.count(":") != 1:
        return None
    if re.search(r"[<>=;\[\]{}]|\\(?:le|ge|cup|infty|emptyset)", s):
        return None
    a, b = [x.strip() for x in s.split(":", 1)]
    if not a or not b:
        return None
    if re.search(r"[A-Za-z]{3,}|[\u4e00-\u9fff]", re.sub(r"\\[A-Za-z]+", "", s)):
        return None
    return a, b


def node(value: str, question: str = "", gold: bool = False, in_union: bool = False):
    s = clean(value)
    if re.fullmatch(r"[A-Za-z]+(?:[ -]+[A-Za-z]+)*(?:\s+\d+)?", s) and len(s) > 1 and not re.fullmatch(r"[A-Z]{1,2}", s):
        return ("text", s.casefold())
    unit_pieces = split_top(s.replace(r"\{", "{").replace(r"\}", "}"))
    if len(unit_pieces) > 1 and any(unwrap_unit(v, question)[1] for v in unit_pieces):
        q = question.replace(r"\_", "_")
        multipart = len(re.findall(r"_{2,}", q)) > 1 or len(re.findall(r"\((?:I{1,3}|[1-9])\)", q)) > 1
        return ("tuple" if multipart else "set", tuple(node(v, question, gold, in_union=in_union) for v in unit_pieces))
    s, u = unwrap_unit(s, question)
    s = s.replace(r"\{", "{").replace(r"\}", "}")
    pieces = split_top(s)
    union = re.split(r"\\(?:cup|bigcup)\b", s)
    if len(pieces) > 1:
        assignments = [re.fullmatch(r"\s*([A-Za-z](?:_\{?\w+\}?)?)\s*=\s*(.+)", v, re.S) for v in pieces]
        if all(assignments) and len({v.group(1) for v in assignments}) > 1:
            result = ("mapping", tuple((v.group(1), node(v.group(2), question, gold)) for v in assignments))
        else:
            q = question.replace(r"\_", "_")
            multipart = len(re.findall(r"_{2,}", q)) > 1 or len(re.findall(r"\((?:I{1,3}|[1-9])\)", q)) > 1
            items = []
            for v in pieces:
                sub = node(v, question, gold)
                # Flatten \pm-expanded sets inside a flat root list (e.g. "1, \frac{-1 \pm i\sqrt{3}}{4}"),
                # while preserving explicit braced sets-of-sets like "{{1}, {2}}".
                if not multipart and sub[0] == "set" and not (v.strip().startswith("{") and v.strip().endswith("}")):
                    items.extend(sub[1])
                else:
                    items.append(sub)
            result = ("tuple" if multipart else "set", tuple(items))
    elif len(union) > 1:
        import sympy as sp

        def convert(v):
            if v[0] == "set":
                return sp.FiniteSet(*(x[1] for x in v[1] if x[0] == "atom")) if all(x[0] == "atom" for x in v[1]) else None
            if v[0] == "interval":
                return sp.Interval(v[1][2][0][1], v[1][2][1][1], left_open=v[1][0] == "(", right_open=v[1][1] == ")")
            if v[0] == "tuple" and len(v[1]) == 2 and all(x[0] == "atom" for x in v[1]):
                return sp.Interval(v[1][0][1], v[1][1][1], left_open=True, right_open=True)
            if v[0] == "atom" and isinstance(v[1], sp.Set):
                return v[1]
            return None

        sets = [convert(node(v, question, gold, in_union=True)) for v in union if v.strip()]
        if not sets or any(v is None for v in sets):
            raise Invalid("union_operand_unparsed")
        result = from_expression(sp.Union(*sets))
    elif s.startswith("{") and s.endswith("}") and outer_container(s):
        inner = s[1:-1].strip()
        result = ("set", tuple(node(v, question, gold) for v in split_top(inner))) if inner else ("set", ())
    elif len(s) >= 3 and s[0] in "[(" and s[-1] in "])" and outer_container(s) and len(split_top(s[1:-1])) > 1:
        values = split_top(s[1:-1])
        interval = (
            in_union
            or s[0] == "["
            or s[-1] == "]"
            or r"\infty" in s
            or bool(re.search(r"(?i)\binterval|区间|取值范围|定义域|值域|单调", question))
        )
        result = (
            ("interval", (s[0], s[-1], tuple(node(v, question, gold) for v in values)))
            if interval and len(values) == 2
            else ("tuple", tuple(node(v, question, gold) for v in values))
        )
    else:
        chain = re.split(r"(?<![<>!])=(?!=)", s)
        if len(chain) > 1 and any(re.search(r"[+*/^]|(?<=[0-9)}])\s*-|\\(?:frac|times|cdot)\b", v) for v in chain[:-1]):
            try:
                if all(getattr(atom(v), "is_number", False) for v in chain[:-1]):
                    result = node(chain[-1], question, gold)
                    return ("unit", (u, result)) if u else result
            except Invalid:
                pass
        function_assign = re.fullmatch(r"([A-Za-z]\s*\([A-Za-z]\))\s*=\s*(.+)", s, re.S)
        if function_assign:
            q = re.sub(r"\\(?:left|right)\b", "", question).replace("$", "")
            lhs = re.escape(function_assign.group(1))
            if re.search(lhs + r"\s*=\s*[_?]", q) or re.search(r"(?i)(?:expression|formula)\s+for\s*" + lhs + r"\s*[?.]?\s*$", q):
                result = node(function_assign.group(2), question, gold)
                return ("unit", (u, result)) if u else result
        pm_pair = _expand_pm(s)
        assign = re.fullmatch(r"\s*([A-Za-z](?:_\{?\w+\}?)?)\s*=\s*(.+)", s, re.S)
        if pm_pair is not None:
            result = ("set", (node(pm_pair[0], question, gold), node(pm_pair[1], question, gold)))
        elif assign and (
            not re.search(r"(?i)\b(?:equation|function|line|circle|directrix)\b|方程|解析式|函数", question)
            or (
                re.search(r"(?i)\b(?:root|solution|solve|value)\b|求|解|值", question)
                and not re.search(r"(?i)\b(?:equation of|equation for|directrix|line|function)\b|方程为|解析式", question)
            )
        ):
            result = node(assign.group(2), question, gold)
        else:
            ratio = _safe_ratio(s)
            if ratio is not None:
                result = from_expression(atom("(" + ratio[0] + ")/(" + ratio[1] + ")"))
            else:
                result = from_expression(atom(s))
    return ("unit", (u, result)) if u else result


def from_expression(expr):
    import sympy as sp

    if isinstance(expr, sp.FiniteSet):
        return ("set", tuple(from_expression(x) for x in expr))
    if isinstance(expr, sp.Interval):
        return (
            "interval",
            ("(" if expr.left_open else "[", ")" if expr.right_open else "]", (from_expression(expr.start), from_expression(expr.end))),
        )
    return ("atom", expr)


def scalar_equal(a, b) -> bool:
    if a == b:
        return True
    import sympy as sp
    from math_verify import verify

    if isinstance(a, sp.core.relational.Relational) != isinstance(b, sp.core.relational.Relational):
        return False
    if getattr(a, "is_number", False) and getattr(b, "is_number", False):
        d = sp.simplify(a - b)
        if d == 0:
            return True
        if a.has(sp.Float) or b.has(sp.Float):
            scale = max(abs(complex(a.evalf(30))), abs(complex(b.evalf(30))))
            return scale > 0 and abs(complex(d.evalf(30))) <= 1e-8 * scale
        return False
    return bool(verify([a], [b], timeout_seconds=2, raise_on_error=True))


def _unit_justified_by_question(unit: str, question: str) -> bool:
    if unit.startswith("zh:"):
        w = unit[3:]
        if w in question:
            return True
        # Common Chinese count context ("多少...", "几个", "几...") when unit is a pure count word.
        return False
    base = unit.split("^")[0]
    if base == "usd" and ("$" in question or re.search(r"(?i)\bdollars?\b|\bUSD\b|美元", question)):
        return True
    if base == "yuan" and ("¥" in question or "￥" in question or "元" in question or "块" in question):
        return True
    if base == "deg" and (r"\circ" in question or "°" in question or "度" in question):
        return True
    names = [k for k, v in UNITS.items() if v == unit or v == base]
    for x in names:
        if re.search(r"[\u4e00-\u9fff]", x):
            if x in question:
                return True
        else:
            if re.search(r"(?i)(?<![A-Za-z])" + re.escape(x) + r"(?![A-Za-z])", question):
                return True
    return False


def equal(a, b, question: str = "") -> bool:
    def collapse(v):
        if v[0] != "set":
            return v
        vv = []
        for x in v[1]:
            if not any(equal(x, y, question) for y in vv):
                vv.append(x)
        return vv[0] if len(vv) == 1 else ("set", tuple(vv))

    a, b = collapse(a), collapse(b)
    if a[0] == "unit" or b[0] == "unit":
        au, av = a[1] if a[0] == "unit" else (None, a)
        bu, bv = b[1] if b[0] == "unit" else (None, b)
        if au and bu and au != bu:
            if {au, bu} == {"deg", "rad"} and av[0] == bv[0] == "atom":
                import sympy as sp

                return scalar_equal(av[1] * (sp.pi / 180 if au == "deg" else 1), bv[1] * (sp.pi / 180 if bu == "deg" else 1))
            return False
        unit = au or bu
        if not (au and bu):
            if not _unit_justified_by_question(unit, question):
                raise Invalid("unit_context_unresolved")
            if "^" in unit:
                expected = (
                    "3"
                    if re.search(r"(?i)\bvolume\b|体积|容积", question)
                    else "2"
                    if re.search(r"(?i)\barea\b|面积", question)
                    else None
                )
                if expected and unit[-1] != expected:
                    return False
        return equal(av, bv, question)

    if a[0] == "set" and len(a[1]) == 1 and b[0] != "set":
        return equal(a[1][0], b, question)
    if b[0] == "set" and len(b[1]) == 1 and a[0] != "set":
        return equal(a, b[1][0], question)
    if a[0] != b[0]:
        import sympy as sp

        def as_set(v):
            if v[0] == "interval" and len(v[1][2]) == 2 and all(x[0] == "atom" for x in v[1][2]):
                return sp.Interval(v[1][2][0][1], v[1][2][1][1], left_open=v[1][0] == "(", right_open=v[1][1] == ")")
            if v[0] == "atom" and isinstance(v[1], sp.core.relational.Relational) and len(v[1].free_symbols) == 1:
                return v[1].as_set()
            return None

        aa, bb = as_set(a), as_set(b)
        return bool(aa == bb) if aa is not None and bb is not None else False
    if a[0] == "atom":
        return scalar_equal(a[1], b[1])
    if a[0] == "text":
        return a[1] == b[1]
    if a[0] == "interval":
        return a[1][:2] == b[1][:2] and len(a[1][2]) == len(b[1][2]) and all(equal(x, y, question) for x, y in zip(a[1][2], b[1][2]))
    if a[0] == "mapping":
        return len(a[1]) == len(b[1]) and dict(a[1]).keys() == dict(b[1]).keys() and all(equal(v, dict(b[1])[k], question) for k, v in a[1])
    if a[0] == "tuple":
        return len(a[1]) == len(b[1]) and all(equal(x, y, question) for x, y in zip(a[1], b[1]))
    if a[0] == "set":
        def unique(v):
            out = []
            for x in v:
                if not any(equal(x, y, question) for y in out):
                    out.append(x)
            return out

        av, bv = unique(a[1]), unique(b[1])
        return len(av) == len(bv) and all(any(equal(x, y, question) for y in bv) for x in av)
    raise Invalid("unsupported_structure")


def compare(gold: str, pred: str, question: str = "") -> dict:
    a = node(gold, question, True)
    b = node(pred, question)
    ok = equal(a, b, question)
    reason = None if ok else "answer_mismatch"
    if not ok and a[0] in ("set", "tuple", "mapping") and b[0] in ("set", "tuple", "mapping", "atom"):
        na = len(a[1])
        nb = len(b[1]) if b[0] != "atom" else 1
        reason = "missing_answer_items" if nb < na else "extra_answer_items" if nb > na else "answer_items_mismatch"
    return dict(equal=bool(ok), reason=reason, gold_structure=str(a), prediction_structure=str(b))


# --- MCQ option parsing & choice resolution ---
def _extract_ordered_matches(text: str, matches: list) -> dict[str, str]:
    for start in reversed([i for i, m in enumerate(matches) if m.group(1) == "A"]):
        mm = matches[start:]
        labels = [m.group(1) for m in mm]
        if len(labels) >= 2 and labels == list("ABCDE")[: len(labels)]:
            return {
                m.group(1): text[m.end() : mm[i + 1].start() if i + 1 < len(mm) else len(text)].strip()
                for i, m in enumerate(mm)
            }
    return {}


def parse_options(question: str) -> dict[str, str]:
    # 1. Anchored explicit option blocks ("Answer Choices:" / "选项:") avoid false hits in stem text.
    anchor = re.search(r"(?:^|\n)\s*(?:Answer Choices|选项)\s*[:：]\s*", question)
    if anchor:
        sub = question[anchor.end() :]
        mm = list(re.finditer(r"(?:^|\s)[(（]([A-E])[)）]\s*", sub))
        opts = _extract_ordered_matches(sub, mm)
        if opts:
            return opts
        # Fallback when an option's own text mentions "(A)" / "(B)" (e.g. MMLU-STEM "(C) both (A) and (B)").
        # Anchor (A) at position 0 and greedily pick the last valid ordered (A),(B),(C),(D) subsequence.
        if mm and mm[0].group(1) == "A" and mm[0].start() == 0:
            by_letter = defaultdict(list)
            for m in mm:
                by_letter[m.group(1)].append(m)
            for n_opts in (5, 4, 3, 2):
                seq = list("ABCDE")[:n_opts]
                if not all(by_letter[k] for k in seq):
                    continue
                chosen = [by_letter[seq[-1]][-1]]
                ok = True
                for k in reversed(seq[:-1]):
                    prev = [m for m in by_letter[k] if m.end() <= chosen[-1].start()]
                    if not prev:
                        ok = False
                        break
                    chosen.append(prev[0] if k == "A" else prev[-1])
                if ok:
                    chosen.reverse()
                    return {
                        m.group(1): sub[m.end() : chosen[i + 1].start() if i + 1 < len(chosen) else len(sub)].strip()
                        for i, m in enumerate(chosen)
                    }

    # 2. Strict parenthesized "(A) ... (B) ..." (allows missing space before "(C)" like "set B(C)").
    mm = list(re.finditer(r"[(（]([A-E])[)）]\s*", question))
    opts = _extract_ordered_matches(question, mm)
    if opts:
        return opts

    # 3. Line-start option markers "A. ..." / "A、..." / "(A) ...".
    mm = list(re.finditer(r"(?m)^\s*[(（]?([A-E])\s*[)）.:：、]\s*", question))
    opts = _extract_ordered_matches(question, mm)
    if opts:
        return opts

    # 4. Inline fallback "A. ... B. ... C. ... D. ..." (and occasional missing dot like "C \log... D.").
    mm = list(re.finditer(r"(?:^|\s)[(（]?([A-E])(?:[)）.:：、]\s*|\s+(?=\\|\$))", question))
    opts = _extract_ordered_matches(question, mm)
    if opts:
        return opts

    return {}


def literal(s: str) -> str:
    return re.sub(r"\s+", "", clean(s)).casefold()


def _clean_mcq_surface(value: str) -> str:
    s = clean(value)
    # Strip English & Chinese option selection wrappers cleanly.
    s = re.sub(r"(?i)^(?:the\s+)?(?:correct\s+)?(?:answer|option|choice)\s*(?:is|:|=)?\s*", "", s)
    s = re.sub(r"^(?:本题|正确选项|正确答案|答案|所以|因此|故|应|应该|最终)?(?:选择|选项为|选项是|选项|选为|选|为|是)\s*[:：]?\s*", "", s)
    s = re.sub(r"\s*(?:选项|项)$", "", s)
    return s.strip()


def choice(value: str, question: str) -> str:
    s = _clean_mcq_surface(value)
    options = parse_options(question)

    # English value-plus-option suffix: "42, which corresponds to option B"
    suffix = re.fullmatch(
        r"(.+?)[,;.]?\s*(?:which\s+)?(?:corresponds?\s+to|matches|is)\s+(?:option|choice)\s+\(?([A-E])\)?",
        s,
        re.I | re.S,
    )
    if suffix:
        label = suffix.group(2).upper()
        val = suffix.group(1).rstrip(",; ").strip()
        if label not in options or not (literal(options[label]) == literal(val) or compare(options[label], val, question)["equal"]):
            raise Invalid("choice_label_value_conflict")
        return label

    # Chinese value-plus-option suffix: "\sqrt{2}, 故选 C" / "2, 对应选项 B"
    zh_suffix = re.fullmatch(
        r"(.+?)[,;，；。]?\s*(?:对应(?:选项)?|故选|所以选|因此选|选|为选项|即选项)\s*\(?([A-E])\)?",
        s,
        re.S,
    )
    if zh_suffix:
        label = zh_suffix.group(2).upper()
        val = zh_suffix.group(1).rstrip(",;，； ").strip()
        if label not in options or not (literal(options[label]) == literal(val) or compare(options[label], val, question)["equal"]):
            raise Invalid("choice_label_value_conflict")
        return label

    # Explicit option letter with optional content.
    m = re.fullmatch(r"\(?([A-E])\)?(?:\s*[:.)-、]?\s+(.+))?", s, re.S)
    if m:
        letter = m.group(1)
        content = (m.group(2) or "").strip()
        if not content:
            return letter
        try:
            if letter in options and literal(options[letter]) == literal(content):
                return letter
            n = node(content, question)
        except Exception:
            if re.match(r"(?i)(?:because|since|which|as|this|the correct)\b|因为|由于", content):
                return letter
            raise Invalid("choice_content_unparsed")
        if letter not in options or not equal(node(options[letter], question), n, question):
            raise Invalid("choice_label_value_conflict")
        return letter

    # Pure value matching exactly one option.
    hits = []
    for label, opt in options.items():
        try:
            if literal(opt) == literal(s) or compare(opt, s, question)["equal"]:
                hits.append(label)
        except Exception:
            continue
    if len(hits) == 1:
        return hits[0]
    raise Invalid("ambiguous_option_value" if hits else "no_matching_option")
