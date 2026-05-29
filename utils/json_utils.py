"""Helpers for parsing JSON out of LLM responses.

LLMs frequently wrap JSON in Markdown code fences (```json ... ```) or add
prose around it. :func:`extract_json` strips fences and, as a last resort,
extracts the first balanced ``{...}`` block before parsing.
"""

from __future__ import annotations

import json
import re
from typing import Any

_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


def extract_json(raw: str) -> Any:
    """Parse JSON from a possibly fenced / prose-wrapped LLM response.

    Raises ``json.JSONDecodeError`` if no valid JSON can be recovered.
    """
    if raw is None:
        raise json.JSONDecodeError("empty response", "", 0)

    text = raw.strip()

    # 1. Strip leading/trailing Markdown code fences.
    text = _FENCE_RE.sub("", text).strip()

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # 2. Fall back to the first balanced {...} object in the text.
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        return json.loads(text[start : end + 1])

    raise json.JSONDecodeError("no JSON object found", text, 0)
