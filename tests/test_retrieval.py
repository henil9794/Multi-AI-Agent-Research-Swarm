"""Tests for the 3-tier cascading retrieval logic.

These verify the *escalation* behavior without hitting any network or LLM:
each tier is mocked at the point where ``cascade`` imported it.
"""

from datetime import datetime, timezone

import retrieval.cascade as cascade
from models.schemas import Document


def _doc(source, tier):
    return Document(
        title=f"doc from {source}",
        abstract="abstract text",
        url=f"http://example.com/{source}",
        source=source,
        fetched_at=datetime.now(timezone.utc),
        retrieval_tier=tier,
    )


def test_tier1_hit_stops_cascade(monkeypatch):
    """A Tier 1 hit returns immediately and never touches Tier 2/3."""
    called = {"web": False, "llm": False}

    monkeypatch.setattr(cascade, "retrieve_from_chromadb", lambda q: [_doc("chromadb", 1)])

    def _web(q):
        called["web"] = True
        return []

    def _llm(q):
        called["llm"] = True
        return []

    monkeypatch.setattr(cascade, "retrieve_live_web", _web)
    monkeypatch.setattr(cascade, "retrieve_from_llm", _llm)

    docs, tiers = cascade.cascading_retrieve("query")

    assert len(docs) == 1
    assert docs[0].source == "chromadb"
    assert tiers == [1]
    assert called["web"] is False
    assert called["llm"] is False


def test_tier1_miss_escalates_to_tier2(monkeypatch):
    """Empty Tier 1 -> Tier 2 is called and, on a hit, Tier 3 is skipped."""
    called = {"web": False, "llm": False}

    monkeypatch.setattr(cascade, "retrieve_from_chromadb", lambda q: [])

    def _web(q):
        called["web"] = True
        return [_doc("tavily", 2)]

    def _llm(q):
        called["llm"] = True
        return []

    monkeypatch.setattr(cascade, "retrieve_live_web", _web)
    monkeypatch.setattr(cascade, "retrieve_from_llm", _llm)

    docs, tiers = cascade.cascading_retrieve("query")

    assert called["web"] is True
    assert called["llm"] is False
    assert tiers == [1, 2]
    assert docs[0].source == "tavily"


def test_tier2_miss_escalates_to_tier3(monkeypatch):
    """Empty Tier 1 and Tier 2 -> Tier 3 LLM fallback is used."""
    called = {"web": False, "llm": False}

    monkeypatch.setattr(cascade, "retrieve_from_chromadb", lambda q: [])

    def _web(q):
        called["web"] = True
        return []

    def _llm(q):
        called["llm"] = True
        return [_doc("llm_fallback", 3)]

    monkeypatch.setattr(cascade, "retrieve_live_web", _web)
    monkeypatch.setattr(cascade, "retrieve_from_llm", _llm)

    docs, tiers = cascade.cascading_retrieve("query")

    assert called["web"] is True
    assert called["llm"] is True
    assert tiers == [1, 2, 3]
    assert docs[0].source == "llm_fallback"
