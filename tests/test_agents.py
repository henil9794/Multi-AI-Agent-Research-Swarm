"""Tests for the four agent node functions with mocked LLM/embeddings/storage."""

import json
from datetime import datetime, timezone

import agents.archivist as archivist_mod
import agents.auditor as auditor_mod
import agents.scout as scout_mod
import agents.synthesizer as synthesizer_mod
from models.schemas import Document


def _doc(source="arxiv", tier=2, embedding_stored=False):
    return Document(
        title="Attention Is All You Need",
        abstract="The Transformer architecture relies entirely on attention.",
        url="http://example.com/transformer",
        source=source,
        fetched_at=datetime.now(timezone.utc),
        retrieval_tier=tier,
        embedding_stored=embedding_stored,
    )


def _base_state():
    return {
        "session_id": "11111111-1111-1111-1111-111111111111",
        "query": "transformer architectures",
        "retrieved_documents": [],
        "retrieval_tiers_used": [],
        "embedded_doc_ids": [],
        "draft_summary": None,
        "key_findings": None,
        "audit_result": None,
        "final_report": None,
        "error": None,
        "current_agent": "scout",
    }


def test_scout_agent(monkeypatch):
    monkeypatch.setattr(scout_mod, "cascading_retrieve", lambda q: ([_doc()], [1, 2]))
    state = _base_state()
    out = scout_mod.scout_agent(state)
    assert len(out["retrieved_documents"]) == 1
    assert out["retrieval_tiers_used"] == [1, 2]
    assert out["current_agent"] == "archivist"


def test_archivist_agent(monkeypatch):
    stored = []
    monkeypatch.setattr(archivist_mod, "get_embedding", lambda text: [0.1, 0.2, 0.3])
    monkeypatch.setattr(
        archivist_mod,
        "upsert_document",
        lambda doc_id, text, embedding, metadata: stored.append(doc_id),
    )
    state = _base_state()
    state["retrieved_documents"] = [_doc(embedding_stored=False), _doc(embedding_stored=True)]
    out = archivist_mod.archivist_agent(state)
    # Only the not-yet-stored doc should be embedded.
    assert len(out["embedded_doc_ids"]) == 1
    assert len(stored) == 1
    assert out["current_agent"] == "synthesizer"


def test_synthesizer_agent(monkeypatch):
    fake = json.dumps(
        {
            "summary": "Transformers use self-attention.",
            "key_findings": ["Self-attention scales", "No recurrence needed"],
            "research_gaps": ["Long context"],
            "confidence": 0.9,
        }
    )
    monkeypatch.setattr(synthesizer_mod, "chat_completion", lambda **kw: f"```json\n{fake}\n```")
    state = _base_state()
    state["retrieved_documents"] = [_doc()]
    out = synthesizer_mod.synthesizer_agent(state)
    assert out["draft_summary"] == "Transformers use self-attention."
    assert len(out["key_findings"]) == 2
    assert out["current_agent"] == "auditor"


def test_synthesizer_agent_no_docs():
    state = _base_state()
    out = synthesizer_mod.synthesizer_agent(state)
    assert out["draft_summary"] == "No documents found."
    assert out["current_agent"] == "auditor"


def test_auditor_agent(monkeypatch):
    fake = json.dumps(
        {
            "verified_claims": [
                {"claim": "Transformers use attention", "source_url": "http://example.com/transformer", "trust_score": 0.95, "note": "supported"}
            ],
            "hallucinated_claims": [
                {"claim": "Transformers were invented in 1990", "source_url": "", "trust_score": 0.1, "note": "no source"}
            ],
            "overall_trust_score": 0.5,
        }
    )
    monkeypatch.setattr(auditor_mod, "chat_completion", lambda **kw: fake)
    state = _base_state()
    state["retrieved_documents"] = [_doc()]
    state["draft_summary"] = "Transformers use attention. Transformers were invented in 1990."
    state["key_findings"] = ["attention"]
    state["retrieval_tiers_used"] = [1, 2]

    out = auditor_mod.auditor_agent(state)
    audit = out["audit_result"]
    report = out["final_report"]

    assert audit.total_claims == 2
    assert audit.verified_claims == 1
    assert audit.hallucinated_claims == 1
    assert audit.hallucination_rate == 0.5
    assert report.retrieval_tiers_used == [1, 2]
    assert out["current_agent"] == "complete"
