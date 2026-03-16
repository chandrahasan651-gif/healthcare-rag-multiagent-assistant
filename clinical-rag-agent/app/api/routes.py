"""
API route definitions for Clinical RAG Agent.
"""

import uuid
from fastapi import APIRouter, HTTPException, Request
from app.api.schemas import (
    SummarizeRequest, SummarizeResponse,
    AuthRequest, AuthResponse,
    QueryRequest, QueryResponse,
    AgentStatus,
)
from app.core.graph import ClinicalAgentGraph
from app.core.redactor import PIIRedactor
from app.utils.logger import get_logger

logger = get_logger(__name__)
router = APIRouter()

redactor = PIIRedactor()
agent_graph = ClinicalAgentGraph()


@router.post("/summarize", response_model=SummarizeResponse, tags=["clinical"])
async def summarize_document(request: SummarizeRequest):
    """
    Summarize a clinical document with PII/PHI redaction.
    Supports clinical notes, prior authorizations, and discharge summaries.
    """
    trace_id = str(uuid.uuid4())
    logger.info("summarize_request", trace_id=trace_id, doc_type=request.doc_type)

    try:
        # Step 1: Redact PII/PHI before any LLM call
        redacted_text, entities_found = redactor.redact(request.document)

        # Step 2: Run the multi-agent graph
        result = await agent_graph.run_summarization(
            document=redacted_text,
            doc_type=request.doc_type,
            max_tokens=request.max_summary_tokens,
            trace_id=trace_id,
        )

        return SummarizeResponse(
            summary=result["summary"],
            redacted_entities=entities_found,
            doc_type=request.doc_type,
            tokens_used=result["tokens_used"],
            faithfulness_score=result.get("faithfulness_score"),
            status=AgentStatus.SUCCESS,
            trace_id=trace_id,
        )

    except Exception as exc:
        logger.error("summarize_failed", trace_id=trace_id, error=str(exc))
        raise HTTPException(status_code=500, detail=f"Summarization failed: {exc}")


@router.post("/authorize", response_model=AuthResponse, tags=["clinical"])
async def check_prior_authorization(request: AuthRequest):
    """
    Evaluate a prior authorization request using RAG-based policy retrieval
    and multi-agent clinical reasoning.
    """
    trace_id = str(uuid.uuid4())
    logger.info("auth_request", trace_id=trace_id, procedure=request.procedure_code, payer=request.payer)

    try:
        # Redact clinical notes if provided
        redacted_notes = None
        if request.clinical_notes:
            redacted_notes, _ = redactor.redact(request.clinical_notes)

        result = await agent_graph.run_authorization(
            patient_id=request.patient_id,
            procedure_code=request.procedure_code,
            payer=request.payer,
            diagnosis_codes=request.diagnosis_codes,
            clinical_notes=redacted_notes,
            trace_id=trace_id,
        )

        return AuthResponse(
            patient_id=request.patient_id,
            procedure_code=request.procedure_code,
            payer=request.payer,
            decision=result["decision"],
            rationale=result["rationale"],
            supporting_evidence=result.get("evidence", []),
            confidence=result["confidence"],
            status=AgentStatus.SUCCESS,
            trace_id=trace_id,
        )

    except Exception as exc:
        logger.error("auth_failed", trace_id=trace_id, error=str(exc))
        raise HTTPException(status_code=500, detail=f"Authorization check failed: {exc}")


@router.post("/query", response_model=QueryResponse, tags=["clinical"])
async def query_knowledge_base(request: QueryRequest):
    """
    Ask a natural language question against the indexed clinical document corpus.
    Returns an answer with source chunks and RAGAS quality metrics.
    """
    trace_id = str(uuid.uuid4())
    logger.info("query_request", trace_id=trace_id, question=request.question[:80])

    try:
        result = await agent_graph.run_query(
            question=request.question,
            top_k=request.top_k,
            doc_type_filter=request.doc_types,
            trace_id=trace_id,
        )

        return QueryResponse(
            answer=result["answer"],
            source_chunks=result["source_chunks"],
            answer_relevancy=result.get("answer_relevancy"),
            context_precision=result.get("context_precision"),
            status=AgentStatus.SUCCESS,
            trace_id=trace_id,
        )

    except Exception as exc:
        logger.error("query_failed", trace_id=trace_id, error=str(exc))
        raise HTTPException(status_code=500, detail=f"Query failed: {exc}")
