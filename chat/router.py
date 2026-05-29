"""Conversation intent router.

Classifies each incoming message so the chat layer doesn't fire the expensive
4-agent swarm on every turn. Uses the cheap/fast model and falls back to simple
heuristics if the LLM call fails.

Intents:
    new_research  -> run the full Scout->Archivist->Synthesizer->Auditor swarm
    refinement    -> a new angle on the topic; also runs the swarm (query augmented)
    follow_up     -> answerable from the prior report; no retrieval
    chitchat      -> greeting/meta; a direct cheap LLM reply
"""

from __future__ import annotations

from typing import List

from config.settings import settings
from utils.json_utils import extract_json
from utils.llm_client import chat_completion
from utils.logger import get_logger

logger = get_logger(__name__)

VALID_INTENTS = {"new_research", "refinement", "follow_up", "chitchat"}

ROUTER_PROMPT = """You are the router for a research assistant. Classify the user's latest message into exactly one intent.

Conversation so far (most recent last):
{history}

A prior research report exists in this conversation: {has_report}

Latest user message: "{message}"

Intents:
- "new_research": a substantive question/topic that needs fresh research.
- "refinement": asks to extend, compare, or take a new angle on the current topic (still needs research).
- "follow_up": can be answered from the existing report (e.g. "summarize shorter", "what were the sources?", "expand point 3"). Only valid if a prior report exists.
- "chitchat": greetings, thanks, or meta-questions about you. No research needed.

Respond ONLY with JSON: {{"intent": "<one of the four>", "reason": "<short>"}}"""

_GREETINGS = {"hi", "hello", "hey", "thanks", "thank you", "ok", "okay", "cool", "bye", "yo"}


def _heuristic(message: str, has_report: bool) -> str:
    """Cheap fallback classification if the LLM is unavailable."""
    m = message.strip().lower()
    if m in _GREETINGS or len(m) <= 3:
        return "chitchat"
    return "new_research"


def classify_intent(message: str, history: List[dict], has_report: bool) -> str:
    """Return one of VALID_INTENTS for ``message``."""
    hist_text = "\n".join(f"{h['role']}: {h['content'][:200]}" for h in history[-6:]) or "(empty)"
    try:
        raw = chat_completion(
            messages=[
                {"role": "system", "content": "You classify messages. Respond only with JSON."},
                {
                    "role": "user",
                    "content": ROUTER_PROMPT.format(
                        history=hist_text, has_report=has_report, message=message
                    ),
                },
            ],
            model=settings.openrouter_fast_model,
            max_tokens=120,
            temperature=0.0,
        )
        result = extract_json(raw)
        intent = str(result.get("intent", "")).strip()
        if intent not in VALID_INTENTS:
            intent = _heuristic(message, has_report)
        # follow_up only makes sense with a prior report.
        if intent == "follow_up" and not has_report:
            intent = "new_research"
        logger.info(f"[Router] intent={intent} reason={result.get('reason', '')[:80]}")
        return intent
    except Exception as e:  # noqa: BLE001
        intent = _heuristic(message, has_report)
        logger.warning(f"[Router] LLM classify failed ({e}); heuristic -> {intent}")
        return intent
