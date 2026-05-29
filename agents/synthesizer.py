"""Synthesizer agent — summarize.

Reads all retrieved documents and produces a structured research summary with
key findings and research gaps, grounded in the provided documents. Falls back
to a naive concatenation of abstracts if the LLM response can't be parsed.
"""

from __future__ import annotations

from config.settings import settings
from graph.state import ResearchState
from utils.json_utils import extract_json
from utils.llm_client import chat_completion
from utils.logger import get_logger

logger = get_logger(__name__)

SYNTHESIS_PROMPT = """You are a senior research analyst. Synthesize the following documents into a coherent research summary for the query: "{query}"

Documents:
{documents}

Produce a JSON response with this exact structure:
{{
  "summary": "A 3-5 paragraph comprehensive summary of the research...",
  "key_findings": ["Finding 1", "Finding 2", "Finding 3", "Finding 4", "Finding 5"],
  "research_gaps": ["Gap 1", "Gap 2"],
  "confidence": 0.85
}}

Base every claim on the provided documents. If a claim comes from a specific document, note the source URL."""


def synthesizer_agent(state: ResearchState) -> dict:
    """Produce a structured summary and key findings from retrieved documents."""
    logger.info("[Synthesizer] Starting synthesis")
    docs = state.get("retrieved_documents", [])
    if not docs:
        return {
            "draft_summary": "No documents found.",
            "key_findings": [],
            "current_agent": "auditor",
        }

    doc_texts = "\n\n---\n\n".join(
        [
            f"Title: {d.title}\nURL: {d.url}\nSource: {d.source}\nAbstract: {d.abstract[:800]}"
            for d in docs[:10]
        ]
    )

    try:
        raw = chat_completion(
            messages=[
                {
                    "role": "system",
                    "content": "You are a precise research synthesizer. Always respond in valid JSON.",
                },
                {
                    "role": "user",
                    "content": SYNTHESIS_PROMPT.format(query=state["query"], documents=doc_texts),
                },
            ],
            model=settings.openrouter_model,
            max_tokens=settings.max_synthesis_tokens,
        )
        result = extract_json(raw)
        logger.info("[Synthesizer] Synthesis complete")
        return {
            "draft_summary": result.get("summary", ""),
            "key_findings": result.get("key_findings", []),
            "current_agent": "auditor",
        }
    except Exception as e:  # noqa: BLE001
        logger.error(f"[Synthesizer] Failed: {e}")
        return {
            "draft_summary": "\n\n".join([d.abstract for d in docs[:5]]),
            "key_findings": [],
            "current_agent": "auditor",
        }
