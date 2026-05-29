"""End-to-end workflow test with all external calls mocked.

Drives the compiled LangGraph from ``scout`` through ``auditor`` and asserts a
final report is produced, without touching the network, Redis, or PostgreSQL.
"""

import json
from datetime import datetime, timezone

import agents.archivist as archivist_mod
import agents.auditor as auditor_mod
import agents.scout as scout_mod
import agents.synthesizer as synthesizer_mod
import graph.nodes as nodes_mod
from graph.workflow import run_research
from models.schemas import Document


def _doc():
    return Document(
        title="Attention Is All You Need",
        abstract="The Transformer architecture relies entirely on attention mechanisms.",
        url="http://example.com/transformer",
        source="arxiv",
        fetched_at=datetime.now(timezone.utc),
        retrieval_tier=2,
        embedding_stored=False,
    )


def test_full_workflow(monkeypatch):
    # Scout -> deterministic docs, no network.
    monkeypatch.setattr(scout_mod, "cascading_retrieve", lambda q: ([_doc()], [1, 2]))

    # Archivist -> no real embeddings / vector store.
    monkeypatch.setattr(archivist_mod, "get_embedding", lambda text: [0.1, 0.2, 0.3])
    monkeypatch.setattr(archivist_mod, "upsert_document", lambda **kw: None)

    # Synthesizer + Auditor -> canned JSON responses.
    synth = json.dumps(
        {
            "summary": "Transformers rely on self-attention.",
            "key_findings": ["Self-attention", "Parallelizable"],
            "research_gaps": [],
            "confidence": 0.9,
        }
    )
    audit = json.dumps(
        {
            "verified_claims": [
                {"claim": "Transformers rely on self-attention", "source_url": "http://example.com/transformer", "trust_score": 0.95, "note": "ok"}
            ],
            "hallucinated_claims": [],
            "overall_trust_score": 0.95,
        }
    )
    monkeypatch.setattr(synthesizer_mod, "chat_completion", lambda **kw: synth)
    monkeypatch.setattr(auditor_mod, "chat_completion", lambda **kw: audit)

    # Persistence / caching -> no-ops (avoid Redis/PostgreSQL during tests).
    monkeypatch.setattr(nodes_mod, "save_session", lambda report: True)
    monkeypatch.setattr(nodes_mod, "cache_state", lambda sid, state: True)

    state = run_research("transformer architectures in NLP")

    report = state.get("final_report")
    assert report is not None
    assert report.summary == "Transformers rely on self-attention."
    assert report.key_findings == ["Self-attention", "Parallelizable"]
    assert state["audit_result"].verified_claims == 1
    assert state["audit_result"].hallucinated_claims == 0
    assert sorted(set(state["retrieval_tiers_used"])) == [1, 2]
