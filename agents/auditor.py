"""Auditor agent — verify citations.

Verifies every factual claim in the Synthesizer's draft against the source
documents, flags hallucinations, scores citations, and assembles the final
:class:`ResearchReport`. This verification step is what dramatically reduces
hallucinated output in the swarm.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone

from config.settings import settings
from graph.state import ResearchState
from models.schemas import AuditResult, Citation, ResearchReport
from utils.json_utils import extract_json
from utils.llm_client import chat_completion
from utils.logger import get_logger

logger = get_logger(__name__)

AUDIT_PROMPT = """You are a fact-checking auditor for AI-generated research.

Query: "{query}"
Draft summary: "{summary}"

Available source documents:
{sources}

For each factual claim in the summary, verify whether it is directly supported by the provided source documents.

Respond in valid JSON:
{{
  "verified_claims": [
    {{"claim": "...", "source_url": "...", "trust_score": 0.95, "note": "..."}}
  ],
  "hallucinated_claims": [
    {{"claim": "...", "source_url": "", "trust_score": 0.1, "note": "No source supports this claim."}}
  ],
  "overall_trust_score": 0.88
}}

Be strict: if a claim has no direct evidence in the sources, mark it as hallucinated."""


def _build_report(state: ResearchState, citations: list[Citation], overall_trust: float) -> tuple[AuditResult, ResearchReport]:
    """Assemble the AuditResult + ResearchReport from scored citations."""
    session_id = state["session_id"]
    total = len(citations)
    hallucinated = sum(1 for c in citations if c.is_hallucinated)
    verified = total - hallucinated

    audit_result = AuditResult(
        session_id=session_id,
        total_claims=total,
        verified_claims=verified,
        hallucinated_claims=hallucinated,
        hallucination_rate=round(hallucinated / max(total, 1), 3),
        citations=citations,
        overall_trust_score=overall_trust,
    )
    final_report = ResearchReport(
        session_id=session_id,
        query=state["query"],
        summary=state.get("draft_summary", "") or "",
        key_findings=state.get("key_findings", []) or [],
        citations=citations,
        audit_result=audit_result,
        retrieval_tiers_used=sorted(set(state.get("retrieval_tiers_used", []))),
        created_at=datetime.now(timezone.utc),
    )
    return audit_result, final_report


def auditor_agent(state: ResearchState) -> dict:
    """Verify claims against sources, score citations, and build the report."""
    logger.info("[Auditor] Starting citation verification")

    docs = state.get("retrieved_documents", [])
    summary = state.get("draft_summary", "") or ""
    session_id = state["session_id"]

    sources_text = "\n".join(
        [
            f"- [{d.source}] {d.title}: {d.abstract[:400]} (URL: {d.url})"
            for d in docs[:8]
        ]
    )

    try:
        raw = chat_completion(
            messages=[
                {
                    "role": "system",
                    "content": "You are a rigorous research auditor. Respond only in valid JSON.",
                },
                {
                    "role": "user",
                    "content": AUDIT_PROMPT.format(
                        query=state["query"],
                        summary=summary[:2000],
                        sources=sources_text,
                    ),
                },
            ],
            model=settings.openrouter_model,
            max_tokens=2000,
            temperature=0.0,  # deterministic for auditing
        )
        result = extract_json(raw)

        citations: list[Citation] = []
        for c in result.get("verified_claims", []):
            citations.append(
                Citation(
                    citation_id=str(uuid.uuid4()),
                    session_id=session_id,
                    doc_id=c.get("source_url", ""),
                    claim=c.get("claim", ""),
                    source_url=c.get("source_url", ""),
                    trust_score=c.get("trust_score", 0.9),
                    is_hallucinated=False,
                    auditor_note=c.get("note"),
                )
            )
        for c in result.get("hallucinated_claims", []):
            citations.append(
                Citation(
                    citation_id=str(uuid.uuid4()),
                    session_id=session_id,
                    doc_id="",
                    claim=c.get("claim", ""),
                    source_url="",
                    trust_score=c.get("trust_score", 0.1),
                    is_hallucinated=True,
                    auditor_note=c.get("note"),
                )
            )

        verified = sum(1 for c in citations if not c.is_hallucinated)
        overall_trust = result.get("overall_trust_score", verified / max(len(citations), 1))

        audit_result, final_report = _build_report(state, citations, overall_trust)

        logger.info(
            f"[Auditor] Done - {audit_result.verified_claims}/{audit_result.total_claims} "
            f"claims verified, hallucination rate: {audit_result.hallucination_rate:.1%}, "
            f"trust score: {overall_trust:.2f}"
        )
        return {
            "audit_result": audit_result,
            "final_report": final_report,
            "current_agent": "complete",
        }
    except Exception as e:  # noqa: BLE001
        logger.error(f"[Auditor] Failed: {e}")
        # Even on auditor failure, emit a minimal report so the run completes.
        audit_result, final_report = _build_report(state, [], 0.0)
        return {
            "audit_result": audit_result,
            "final_report": final_report,
            "error": str(e),
            "current_agent": "complete",
        }
