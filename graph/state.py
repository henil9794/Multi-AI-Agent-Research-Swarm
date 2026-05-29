"""Shared LangGraph state for the Research Swarm.

``ResearchState`` is a ``TypedDict`` that every agent node reads from and writes
to. Fields annotated with ``operator.add`` are *reducers*: when multiple nodes
return values for them, LangGraph concatenates the lists instead of overwriting.
"""

import operator
from typing import Annotated, List, Optional, TypedDict

from models.schemas import AuditResult, Document, ResearchReport


class ResearchState(TypedDict):
    session_id: str
    query: str

    # Scout output ---------------------------------------------------------
    retrieved_documents: Annotated[List[Document], operator.add]
    retrieval_tiers_used: Annotated[List[int], operator.add]

    # Archivist output -----------------------------------------------------
    embedded_doc_ids: Annotated[List[str], operator.add]

    # Synthesizer output ---------------------------------------------------
    draft_summary: Optional[str]
    key_findings: Optional[List[str]]

    # Auditor output -------------------------------------------------------
    audit_result: Optional[AuditResult]
    final_report: Optional[ResearchReport]

    # Control --------------------------------------------------------------
    error: Optional[str]
    current_agent: Optional[str]
