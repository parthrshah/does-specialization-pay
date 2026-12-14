"""
core/plan_checker.py
====================
Automatic grading of a final travel plan against the task's rules.
This is the EVALUATION (it decides "valid plan: yes/no"). It is separate
from the verifier, which is part of the SYSTEM being tested.

Constraints checked (from experiments/tasks.json):
  * days - the plan has "Day 1 ... Day N" with N = trip length
  * cities - every requested city is mentioned
  * budget - JSON summary total_cost_usd <= budget
  * hotel - JSON summary lists at least one hotel
  * must_mention keywords - e.g. "metro", "train", "vegetarian" (medium/hard trips)

A plan is VALID only if every constraint passes. We also report the share of
constraints passed, which gives a finer signal with few runs.
"""
import re
from core.json_utils import extract_json, normalize, normalize_tool_text, to_number
from core.verifier import hotel_is_grounded

# Requirements that the request says apply "every day"
DAILY_WORDS = {"vegetarian", "vegan", "halal", "gluten-free"}


"""Split the plan into its '### Day N' sections."""
def day_sections(text: str) -> list:
    return re.split(r"\n#+\s*day\s*\d+[^\n]*", text or "", flags=re.IGNORECASE)[1:]

"""Remove the leading ```json summary block (the web page only shows the Markdown plan)."""
def strip_summary(text: str) -> str:
    return re.sub(r"^\s*```(?:json)?\s*\{.*?\}\s*```\s*", "", text or "", count=1, flags=re.DOTALL)


MENTION_ALTERNATIVES = {"train station": [r"\btrain station\b", r"\bstation\b"]}


RULE_LINE = re.compile(r"^\s*[*_>-]*\s*[*_]*rules for today[*_]*\s*:.*$", flags=re.IGNORECASE | re.MULTILINE)


def strip_rule_lines(text: str) -> str:
    """Drop 'Rules for today: ...' lines (RQ6 restate control) so a restated rule cannot satisfy a check."""
    return RULE_LINE.sub("", text or "")


def mentions(word: str, text_norm: str) -> bool:
    patterns = MENTION_ALTERNATIVES.get(word)
    if patterns:
        return any(re.search(p, text_norm) for p in patterns)
    return normalize(word).strip() in text_norm


def max_day_number(text: str) -> int:
    days = [int(d) for d in re.findall(r"\bday\s*(\d{1,2})\b", text or "", flags=re.IGNORECASE)]
    return max(days) if days else 0


# Strict variant (validity audit, Dec 14 2026; reported as a sensitivity analysis, never as the
# primary grade): a day section ends at the next non-day top-level heading (so the budget and
# recommendation sections after the last day no longer count as part of it), and every day must
# contain at least STRICT_MIN_WORDS words (so a plan of empty day headings cannot pass).
STRICT_MIN_WORDS = 3
_DAY_HEAD = re.compile(r"^\s*#{1,6}\s*\**\s*day\s*(\d{1,2})\b[^\n]*$", re.IGNORECASE | re.MULTILINE)
_OTHER_HEAD = re.compile(r"^\s*#{1,2}\s+(?!.*\bday\s*\d)", re.IGNORECASE | re.MULTILINE)


def strict_day_sections(text: str) -> list:
    heads = list(_DAY_HEAD.finditer(text or ""))
    out = []
    for i, m in enumerate(heads):
        end = heads[i + 1].start() if i + 1 < len(heads) else len(text)
        stop = _OTHER_HEAD.search(text, m.end(), end)
        out.append(text[m.end(): stop.start() if stop else end])
    return out


def check_plan(final_text: str, task: dict, tool_data: dict | None = None, strict: bool = False) -> dict:
    results = constraint_results(final_text, task, tool_data, strict=strict)
    passed = sum(1 for ok in results.values() if ok)
    summary = extract_json(final_text or "")
    return {
        "valid_plan": int(passed == len(results)),
        "constraints_passed": passed,
        "constraints_total": len(results),
        "constraint_pass_rate": round(passed / len(results), 3),
        "json_ok": int(isinstance(summary, dict)),
        "failed_constraints": ";".join(k for k, ok in results.items() if not ok),
    }


def constraint_results(final_text: str, task: dict, tool_data: dict | None = None, strict: bool = False) -> dict:
    """{constraint name: passed} for every check, in a fixed order (used by check_plan and the app)."""
    text = strip_rule_lines(final_text or "")
    text_norm = normalize(text)
    summary = extract_json(text)
    json_ok = isinstance(summary, dict)
    summary = summary if json_ok else {}

    results = {}

    # days: the highest "Day N" heading must equal the trip length
    results["days"] = max_day_number(strip_summary(text)) == task["days"]

    # cities: every requested city appears somewhere in the plan
    results["cities"] = all(normalize(c).strip() in text_norm for c in task["cities"])

    # budget: total cost from the JSON summary must be within budget
    total = to_number(summary.get("total_cost_usd"))
    results["budget"] = total is not None and 0 < total <= task["budget_usd"]

    # hotel: at least one hotel named in the summary
    hotels = summary.get("hotels")
    results["hotel"] = isinstance(hotels, list) and len(hotels) > 0

    # extra keywords for medium / hard trips (a named station such as "Kyoto Station"
    # satisfies "train station": grading fix, Dec 8 2026)
    for word in task.get("must_mention", []):
        results[f"mention:{word}"] = mentions(word, text_norm)

    # hotels_grounded: every hotel in the summary must exist in the Tavily data
    if tool_data is not None:
        raw = normalize_tool_text(" ".join(tool_data.get("hotels", {}).values()))
        results["hotels_grounded"] = results["hotel"] and all(
            hotel_is_grounded(str(h), raw) for h in hotels)

    # daily requirements: e.g. "vegetarian food every day" must appear in EVERY day section
    sections = (strict_day_sections if strict else day_sections)(strip_summary(text))
    if strict:
        results["days_have_content"] = len(sections) >= task["days"] and all(
            len(re.findall(r"[A-Za-z]{2,}", sec)) >= STRICT_MIN_WORDS for sec in sections[:task["days"]])
    for word in task.get("must_mention", []):
        if word in DAILY_WORDS:
            hits = sum(1 for sec in sections if normalize(word).strip() in normalize(sec))
            results[f"daily:{word}"] = hits >= task["days"]

    return results
