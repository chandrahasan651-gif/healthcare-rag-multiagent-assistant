"""
LangGraph Multi-Agent Orchestration Graph.

Defines the clinical document processing workflow as a directed state graph:

  Triage Agent  →  RAG Retrieval Agent  →  Reasoning Agent  →  Summary Agent
       ↓                                          ↓
  [classify doc type]              [validate / auth decision]

Each node is a typed async function. State is passed as a TypedDict.
"""

from __future__ import annotations

import json
import os
from typing import Any, TypedDict

from app.core.indexer import DocumentIndexer
from app.core.llm import get_llm
from app.utils.logger import get_logger

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# State schema
# ---------------------------------------------------------------------------

class ClinicalState(TypedDict, total=False):
    document: str
    doc_type: str
    question: str
    retrieved_chunks: list[dict]
    summary: str
    decision: str
    rationale: str
    confidence: float
    evidence: list[str]
    tokens_used: int
    faithfulness_score: float
    trace_id: str
    # Authorization-specific
    patient_id: str
    procedure_code: str
    payer: str
    diagnosis_codes: list[str]
    clinical_notes: str


# ---------------------------------------------------------------------------
# Agent node implementations
# ---------------------------------------------------------------------------

async def triage_node(state: ClinicalState) -> ClinicalState:
    """Classify the document and extract key entities."""
    llm = get_llm(temperature=0.0)
    doc_snippet = (state.get("document") or "")[:1000]

    prompt = f"""You are a clinical document classifier.
Analyse this document snippet and return JSON with:
  - "doc_type": one of clinical_note | prior_auth | payer_contract | discharge_summary
  - "key_entities": list of up to 5 key medical entities

Document:
{doc_snippet}

Respond ONLY with valid JSON."""

    response = llm.invoke(prompt)
    try:
        parsed = json.loads(response.content)
        state["doc_type"] = parsed.get("doc_type", state.get("doc_type", "clinical_note"))
    except (json.JSONDecodeError, AttributeError):
        pass  # Keep existing doc_type

    logger.debug("triage_complete", doc_type=state.get("doc_type"), trace_id=state.get("trace_id"))
    return state


async def retrieval_node(state: ClinicalState) -> ClinicalState:
    """Retrieve relevant context from the FAISS vector store."""
    indexer = DocumentIndexer()

    query = state.get("question") or state.get("document", "")[:500]
    doc_filter = [state["doc_type"]] if state.get("doc_type") else None

    chunks = indexer.search(query=query, top_k=5, doc_type_filter=doc_filter)
    state["retrieved_chunks"] = chunks

    logger.debug("retrieval_complete", chunks_found=len(chunks), trace_id=state.get("trace_id"))
    return state


async def reasoning_node(state: ClinicalState) -> ClinicalState:
    """Apply clinical reasoning over retrieved context."""
    llm = get_llm(temperature=0.1)

    context = "\n\n---\n\n".join(
        c.get("content", "") for c in (state.get("retrieved_chunks") or [])
    )
    document = state.get("document") or ""

    # Prior authorization path
    if state.get("procedure_code"):
        prompt = f"""You are a clinical authorization reviewer.

Payer: {state.get('payer', 'Unknown')}
Procedure Code (CPT): {state.get('procedure_code')}
Diagnosis Codes (ICD-10): {', '.join(state.get('diagnosis_codes') or [])}
Clinical Notes: {state.get('clinical_notes') or 'Not provided'}

Relevant payer policy context:
{context}

Determine authorization. Return JSON with:
  - "decision": approved | denied | pending_additional_info | referred_to_medical_director
  - "rationale": clear clinical rationale (2-3 sentences)
  - "confidence": float 0.0–1.0
  - "evidence": list of supporting policy citations

Respond ONLY with valid JSON."""

        response = llm.invoke(prompt)
        try:
            parsed = json.loads(response.content)
            state["decision"] = parsed.get("decision", "pending_additional_info")
            state["rationale"] = parsed.get("rationale", "")
            state["confidence"] = float(parsed.get("confidence", 0.5))
            state["evidence"] = parsed.get("evidence", [])
        except (json.JSONDecodeError, AttributeError, ValueError):
            state["decision"] = "pending_additional_info"
            state["rationale"] = "Unable to determine — manual review required."
            state["confidence"] = 0.0

    else:
        # General reasoning for summarization
        prompt = f"""You are a senior clinical analyst.

Document:
{document[:3000]}

Relevant context from knowledge base:
{context}

Extract the key clinical facts, findings, and action items. Be concise and precise."""

        response = llm.invoke(prompt)
        state["summary"] = getattr(response, "content", str(response))
        state["tokens_used"] = getattr(getattr(response, "usage_metadata", None), "total_tokens", 0) or 0

    return state


async def summary_node(state: ClinicalState) -> ClinicalState:
    """Polish and structure the final summary output."""
    if state.get("summary"):
        llm = get_llm(temperature=0.0)
        prompt = f"""Reformat this clinical summary into a clean, structured output.
Use plain English. No jargon unless clinically necessary.
Keep it under 200 words.

Summary:
{state['summary']}"""
        response = llm.invoke(prompt)
        state["summary"] = getattr(response, "content", state["summary"])

    return state


# ---------------------------------------------------------------------------
# Graph runner
# ---------------------------------------------------------------------------

class ClinicalAgentGraph:
    """
    Orchestrates the multi-agent LangGraph workflow.

    In production this uses langgraph.graph.StateGraph. This implementation
    provides a direct async runner that mirrors the graph execution pattern,
    so it works without langgraph installed (useful for CI/testing).
    """

    async def run_summarization(
        self,
        document: str,
        doc_type: str,
        max_tokens: int,
        trace_id: str,
    ) -> dict:
        state: ClinicalState = {
            "document": document,
            "doc_type": doc_type,
            "trace_id": trace_id,
            "tokens_used": 0,
        }
        state = await triage_node(state)
        state = await retrieval_node(state)
        state = await reasoning_node(state)
        state = await summary_node(state)

        return {
            "summary": state.get("summary", "Summary unavailable."),
            "tokens_used": state.get("tokens_used", 0),
            "faithfulness_score": state.get("faithfulness_score"),
        }

    async def run_authorization(
        self,
        patient_id: str,
        procedure_code: str,
        payer: str,
        diagnosis_codes: list[str],
        clinical_notes: str | None,
        trace_id: str,
    ) -> dict:
        state: ClinicalState = {
            "patient_id": patient_id,
            "procedure_code": procedure_code,
            "payer": payer,
            "diagnosis_codes": diagnosis_codes,
            "clinical_notes": clinical_notes or "",
            "doc_type": "prior_auth",
            "trace_id": trace_id,
        }
        state = await retrieval_node(state)
        state = await reasoning_node(state)

        return {
            "decision": state.get("decision", "pending_additional_info"),
            "rationale": state.get("rationale", ""),
            "confidence": state.get("confidence", 0.0),
            "evidence": state.get("evidence", []),
        }

    async def run_query(
        self,
        question: str,
        top_k: int,
        doc_type_filter: list[str] | None,
        trace_id: str,
    ) -> dict:
        from app.core.indexer import DocumentIndexer
        from app.core.llm import get_llm
        from app.api.schemas import SourceChunk, DocType

        indexer = DocumentIndexer()
        chunks = indexer.search(query=question, top_k=top_k, doc_type_filter=doc_type_filter)

        context = "\n\n---\n\n".join(c.get("content", "") for c in chunks)
        llm = get_llm(temperature=0.1)

        prompt = f"""You are a clinical knowledge base assistant.

Question: {question}

Context:
{context}

Answer the question based only on the provided context. If the answer is not in the context, say so."""

        response = llm.invoke(prompt)
        answer = getattr(response, "content", str(response))

        source_chunks = [
            SourceChunk(
                content=c.get("content", ""),
                doc_type=c.get("doc_type", "clinical_note"),
                relevance_score=min(max(c.get("relevance_score", 0.0), 0.0), 1.0),
                source_id=c.get("source_id", "unknown"),
            )
            for c in chunks
        ]

        return {
            "answer": answer,
            "source_chunks": source_chunks,
            "answer_relevancy": None,
            "context_precision": None,
        }
