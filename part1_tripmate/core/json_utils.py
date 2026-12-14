"""
core/json_utils.py
==================
Small helpers for turning LLM / tool outputs into usable data.

LLMs (especially small ones like Llama 3.1 8B) don't always return clean JSON.
These helpers try several ways to recover it and return None if they can't,
so the rest of the code never crashes on a badly formatted answer.
"""
import json
import re


"""Convert any MCP tool result (str, list of content blocks, dict) into plain text."""
def to_text(result) -> str:
    if result is None:
        return ""
    if isinstance(result, str):
        return result
    if isinstance(result, (list, tuple)):
        parts = []
        for item in result:
            if isinstance(item, dict):
                parts.append(str(item.get("text", item)))
            else:
                parts.append(str(getattr(item, "text", item)))
        return "\n".join(parts)
    if isinstance(result, dict):
        return json.dumps(result, ensure_ascii=False)
    return str(result)


def _try_load(candidate: str):
    try:
        return json.loads(candidate)
    except Exception:
        pass
    # Common LLM mistake: trailing commas before } or ]
    try:
        return json.loads(re.sub(r",\s*([}\]])", r"\1", candidate))
    except Exception:
        return None


"""Return the first JSON object found in `text`, or None.
    Order of attempts:
      1. a ```json ... ``` fenced block
      2. the whole text
      3. the outermost {...} span
    """
def extract_json(text: str):
    if not text:
        return None

    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL | re.IGNORECASE)
    if fence:
        data = _try_load(fence.group(1))
        if isinstance(data, dict):
            return data

    data = _try_load(text.strip())
    if isinstance(data, dict):
        return data

    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        data = _try_load(text[start:end + 1])
        if isinstance(data, dict):
            return data
    return None


"""Turn '$2,300', '2300 USD', 2300 into 2300.0. Returns None if impossible."""
def to_number(value):
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        match = re.search(r"-?\d[\d,]*\.?\d*", value)
        if match:
            try:
                return float(match.group(0).replace(",", ""))
            except ValueError:
                return None
    return None


"""Lower-case and strip punctuation, used for loose text matching."""
def normalize(text: str) -> str:
    return re.sub(r"[^a-z0-9 ]+", " ", (text or "").lower())


"""Normalize raw tool text for name matching (grading fix, Dec 8 2026).
The Tavily cache stores JSON-encoded text, so line breaks arrive as a literal
backslash + n. normalize() alone turned "\\nOakwood" into "noakwood", which made
real hotels look invented. Decode the escapes first, then normalize."""
def normalize_tool_text(text: str) -> str:
    text = text or ""
    text = re.sub(r"\\u([0-9a-fA-F]{4})", lambda m: chr(int(m.group(1), 16)), text)
    text = re.sub(r"\\[nrt]", " ", text)
    return normalize(text)

