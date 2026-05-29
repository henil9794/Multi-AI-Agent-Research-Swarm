"""Tier 2 retrieval: live web + academic sources.

Aggregates results from three independent sources and deduplicates by URL:

* **Tavily** — general live web search (requires ``TAVILY_API_KEY``).
* **arXiv** — preprint search (no key required).
* **Semantic Scholar** — academic graph search (free, no key required).

Each source fails independently and returns ``[]`` on error so a single outage
never breaks the tier.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import List

import arxiv
import requests
from tavily import TavilyClient

from config.settings import settings
from models.schemas import Document
from utils.logger import get_logger

logger = get_logger(__name__)


def retrieve_from_tavily(query: str) -> List[Document]:
    """Search the live web via the Tavily API."""
    try:
        client = TavilyClient(api_key=settings.tavily_api_key)
        results = client.search(
            query=query,
            search_depth="advanced",
            max_results=settings.tavily_max_results,
            include_answer=True,
            include_raw_content=True,
        )
        documents: List[Document] = []
        for r in results.get("results", []):
            documents.append(
                Document(
                    title=r.get("title", "") or "Untitled",
                    abstract=(r.get("content", "") or "")[:1500],
                    full_text=r.get("raw_content", "") or None,
                    url=r.get("url", ""),
                    source="tavily",
                    fetched_at=datetime.now(timezone.utc),
                    retrieval_tier=2,
                )
            )
        logger.info(f"[Tier 2] Tavily returned {len(documents)} results")
        return documents
    except Exception as e:  # noqa: BLE001
        logger.error(f"[Tier 2] Tavily failed: {e}")
        return []


def retrieve_from_arxiv(query: str, max_results: int = 5) -> List[Document]:
    """Search arXiv for academic papers."""
    try:
        search = arxiv.Search(
            query=query,
            max_results=max_results,
            sort_by=arxiv.SortCriterion.Relevance,
        )
        documents: List[Document] = []
        for result in arxiv.Client().results(search):
            documents.append(
                Document(
                    doc_id=result.entry_id.split("/")[-1],
                    title=result.title,
                    abstract=result.summary,
                    authors=[str(a) for a in result.authors],
                    url=result.pdf_url or result.entry_id,
                    source="arxiv",
                    year=result.published.year if result.published else None,
                    fetched_at=datetime.now(timezone.utc),
                    retrieval_tier=2,
                )
            )
        logger.info(f"[Tier 2] arXiv returned {len(documents)} papers")
        return documents
    except Exception as e:  # noqa: BLE001
        logger.error(f"[Tier 2] arXiv failed: {e}")
        return []


def retrieve_from_semantic_scholar(query: str, limit: int = 5) -> List[Document]:
    """Search Semantic Scholar (free, no key required)."""
    url = "https://api.semanticscholar.org/graph/v1/paper/search"
    params = {
        "query": query,
        "limit": limit,
        "fields": "title,abstract,authors,year,url,externalIds",
    }
    try:
        resp = requests.get(url, params=params, timeout=10)
        resp.raise_for_status()
        data = resp.json()
        documents: List[Document] = []
        for paper in data.get("data", []):
            if not paper.get("abstract"):
                continue
            paper_id = paper.get("paperId", "")
            documents.append(
                Document(
                    doc_id=paper_id or None,
                    title=paper.get("title", "") or "Untitled",
                    abstract=paper.get("abstract", ""),
                    authors=[a.get("name", "") for a in paper.get("authors", [])],
                    url=paper.get("url")
                    or f"https://www.semanticscholar.org/paper/{paper_id}",
                    source="semantic_scholar",
                    year=paper.get("year"),
                    fetched_at=datetime.now(timezone.utc),
                    retrieval_tier=2,
                )
            )
        logger.info(f"[Tier 2] Semantic Scholar returned {len(documents)} papers")
        return documents
    except Exception as e:  # noqa: BLE001
        logger.error(f"[Tier 2] Semantic Scholar failed: {e}")
        return []


def retrieve_live_web(query: str) -> List[Document]:
    """Combine all Tier 2 sources and deduplicate by URL."""
    results: List[Document] = []
    results.extend(retrieve_from_tavily(query))
    results.extend(retrieve_from_arxiv(query))
    results.extend(retrieve_from_semantic_scholar(query))

    seen_urls: set[str] = set()
    unique: List[Document] = []
    for doc in results:
        if doc.url and doc.url in seen_urls:
            continue
        if doc.url:
            seen_urls.add(doc.url)
        unique.append(doc)
    return unique
