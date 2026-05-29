"""Chainlit chat UI for the Research Swarm (Mode A: thin client of the API).

This app holds NO business logic. It POSTs each message to the canonical API
(`/api/v1/chat`), consumes the SSE event stream, and renders it as Chainlit
steps + a final answer. The exact same API powers a future React dashboard.

Run it (the API must be running too)::

    # terminal 1 — the API
    uvicorn api:app --port 8000
    # terminal 2 — the chat UI
    chainlit run chat_app.py --port 8001

Then open http://localhost:8001 in your browser.

Configure the backend location with the API_BASE_URL env var
(default http://localhost:8000).
"""

from __future__ import annotations

import json
import os
from typing import List, Optional

# Chainlit auto-loads .env and, if DATABASE_URL is present, tries to start its
# OWN Postgres data layer (requires asyncpg). That 500s /project/settings and
# leaves the UI blank. We persist via our own API instead, so hide DATABASE_URL
# from this process before importing chainlit to disable its data layer.
os.environ.pop("DATABASE_URL", None)

import chainlit as cl  # noqa: E402
import httpx  # noqa: E402

API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000")
CHAT_ENDPOINT = f"{API_BASE_URL}/api/v1/chat"

_INTENT_LABEL = {
    "new_research": "🔬 New research",
    "refinement": "🔧 Refinement",
    "follow_up": "↩️ Follow-up (from prior report)",
    "chitchat": "💬 Chit-chat",
}


@cl.on_chat_start
async def on_chat_start():
    cl.user_session.set("conversation_id", None)
    await cl.Message(
        content=(
            "👋 **Multi-Agent Research Swarm**\n\n"
            "Ask me a research question and the swarm (Scout → Archivist → "
            "Synthesizer → Auditor) will retrieve, store, synthesize, and "
            "**fact-check** an answer with trust scores and citations.\n\n"
            "_Try: \"What are the latest advances in retrieval-augmented generation?\"_"
        )
    ).send()


def _build_extras(key_findings: List[str], audit: Optional[dict], citations: List[dict]) -> str:
    """Compose the findings + audit scorecard + sources markdown block."""
    parts: List[str] = []

    if key_findings:
        parts.append("**Key findings**")
        parts.extend(f"{i}. {f}" for i, f in enumerate(key_findings, 1))

    if audit:
        parts.append(
            f"\n**Audit** — trust **{audit.get('trust_score', 0):.0%}** · "
            f"verified {audit.get('verified', 0)}/{audit.get('total', 0)} · "
            f"hallucinated {audit.get('hallucinated', 0)} · "
            f"tiers {audit.get('tiers', [])}"
        )

    if citations:
        parts.append("\n**Sources**")
        for c in citations[:12]:
            flag = " 🚩 *(flagged: no source)*" if c.get("is_hallucinated") else ""
            url = c.get("source_url") or ""
            score = c.get("trust_score")
            score_txt = f"[{score:.0%}] " if isinstance(score, (int, float)) else ""
            link = f" — {url}" if url else ""
            parts.append(f"- {score_txt}{c.get('claim', '')[:160]}{link}{flag}")

    return "\n".join(parts)


def _word_chunks(text: str, size: int = 6):
    """Yield small word-groups for a lightweight typing effect."""
    words = text.split(" ")
    for i in range(0, len(words), size):
        yield " ".join(words[i : i + size]) + " "


@cl.on_message
async def on_message(message: cl.Message):
    conversation_id = cl.user_session.get("conversation_id")
    payload = {"message": message.content, "conversation_id": conversation_id}

    citations: List[dict] = []
    audit: Optional[dict] = None

    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(300.0)) as client:
            async with client.stream("POST", CHAT_ENDPOINT, json=payload) as resp:
                if resp.status_code != 200:
                    body = (await resp.aread()).decode("utf-8", "replace")
                    await cl.Message(content=f"⚠️ API error {resp.status_code}: {body[:300]}").send()
                    return

                event_type: Optional[str] = None
                data_lines: List[str] = []

                async for line in resp.aiter_lines():
                    if line.startswith("event:"):
                        event_type = line[len("event:") :].strip()
                    elif line.startswith("data:"):
                        data_lines.append(line[len("data:") :].strip())
                    elif line == "":
                        if not data_lines:
                            continue
                        try:
                            ev = json.loads("\n".join(data_lines))
                        except json.JSONDecodeError:
                            data_lines = []
                            continue
                        data_lines = []
                        ptype = ev.get("type", event_type)

                        if ptype == "conversation":
                            cl.user_session.set("conversation_id", ev.get("conversation_id"))

                        elif ptype == "intent":
                            label = _INTENT_LABEL.get(ev.get("intent", ""), ev.get("intent", ""))
                            async with cl.Step(name="Router", type="llm") as s:
                                s.output = f"Intent: {label}"

                        elif ptype == "agent_step":
                            agent = ev.get("agent", "Agent")
                            detail = ev.get("detail", "")
                            elapsed = ev.get("elapsed_ms")
                            suffix = f"  _( {elapsed} ms )_" if elapsed else ""
                            async with cl.Step(name=agent, type="tool") as s:
                                s.output = f"{detail}{suffix}"

                        elif ptype == "citations":
                            citations = ev.get("items", [])

                        elif ptype == "audit":
                            audit = ev

                        elif ptype == "final":
                            content = ev.get("content", "") or "_(no content)_"
                            extras = _build_extras(ev.get("key_findings", []), audit, citations)
                            msg = cl.Message(content="")
                            await msg.send()
                            for chunk in _word_chunks(content):
                                await msg.stream_token(chunk)
                            if extras:
                                await msg.stream_token("\n\n---\n" + extras)
                            await msg.update()

                        elif ptype == "error":
                            await cl.Message(content=f"⚠️ {ev.get('message', 'unknown error')}").send()

    except httpx.ConnectError:
        await cl.Message(
            content=(
                f"⚠️ Could not reach the API at `{CHAT_ENDPOINT}`.\n\n"
                "Make sure it's running: `uvicorn api:app --port 8000`"
            )
        ).send()
    except Exception as e:  # noqa: BLE001
        await cl.Message(content=f"⚠️ Unexpected error: {e}").send()
