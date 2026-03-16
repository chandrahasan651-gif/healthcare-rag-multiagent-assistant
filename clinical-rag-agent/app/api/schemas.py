"""
Pydantic v2 schemas for Clinical RAG Agent API.
Typed request/response models with validation and versioning.
"""

from __future__ import annotations

from enum import Enum
from typing import Any
from pydantic import BaseModel, Field, field_validator
import re


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------

class DocType(str, Enum):
    CLINICAL_NOTE = "clinical_note"
    PRIOR_AUTH = "prior_auth"
    PAYER_CONTRACT = "payer_contract"
    DISCHARGE_SUMMARY = "discharge_summary"


class AgentStatus(str, Enum):
    SUCCESS = "success"
    PARTIAL = "partial"
    FAILED = "failed"
    GUARDRAIL_TRIGGERED = "guardrail_triggered"


# ---------------------------------------------------------------------------
# Summarization
# ---------------------------------------------------------------------------

class SummarizeRequest(BaseModel):
    document: str = Field(..., min_length=10, max_length=50_000, description="Raw clinical document text")
    doc_type: DocType = Field(default=DocType.CLINICAL_NOTE)
    patient_id: str | None = Field(default=None, description="Optional patient identifier (will be redacted)")
    max_summary_tokens: int = Field(default=512, ge=64, le=2048)

    @field_validator("document")
    @classmethod
    def strip_whitespace(cls, v: str) -> str:
        return v.strip()


class SummarizeResponse(BaseModel):
    summary: str
    redacted_entities: list[str] = Field(default_factory=list, description="List of PII/PHI entity types found and redacted")
    doc_type: DocType
    tokens_used: int
    faithfulness_score: float | None = Field(default=None, ge=0.0, le=1.0)
    status: AgentStatus
    trace_id: str


# ---------------------------------------------------------------------------
# Prior Authorization
# ---------------------------------------------------------------------------

class AuthRequest(BaseModel):
    patient_id: str = Field(..., description="Internal patient identifier")
    procedure_code: str = Field(..., pattern=r"^\d{5}$", description="CPT procedure code")
    payer: str = Field(..., min_length=2, max_length=100)
    diagnosis_codes: list[str] = Field(default_factory=list, description="ICD-10 diagnosis codes")
    clinical_notes: str | None = Field(default=None, max_length=10_000)

    @field_validator("diagnosis_codes")
    @classmethod
    def validate_icd10(cls, codes: list[str]) -> list[str]:
        pattern = re.compile(r"^[A-Z]\d{2}(\.\d{1,4})?$")
        for code in codes:
            if not pattern.match(code):
                raise ValueError(f"Invalid ICD-10 code: {code}")
        return codes


class AuthDecision(str, Enum):
    APPROVED = "approved"
    DENIED = "denied"
    PENDING_INFO = "pending_additional_info"
    REFERRED = "referred_to_medical_director"


class AuthResponse(BaseModel):
    patient_id: str
    procedure_code: str
    payer: str
    decision: AuthDecision
    rationale: str
    supporting_evidence: list[str] = Field(default_factory=list)
    confidence: float = Field(ge=0.0, le=1.0)
    status: AgentStatus
    trace_id: str


# ---------------------------------------------------------------------------
# RAG Query
# ---------------------------------------------------------------------------

class QueryRequest(BaseModel):
    question: str = Field(..., min_length=5, max_length=2000)
    top_k: int = Field(default=5, ge=1, le=20)
    doc_types: list[DocType] | None = Field(default=None, description="Filter retrieval by document types")
    patient_id: str | None = None


class SourceChunk(BaseModel):
    content: str
    doc_type: DocType
    relevance_score: float = Field(ge=0.0, le=1.0)
    source_id: str


class QueryResponse(BaseModel):
    answer: str
    source_chunks: list[SourceChunk]
    answer_relevancy: float | None = Field(default=None, ge=0.0, le=1.0)
    context_precision: float | None = Field(default=None, ge=0.0, le=1.0)
    status: AgentStatus
    trace_id: str


# ---------------------------------------------------------------------------
# Health check
# ---------------------------------------------------------------------------

class HealthResponse(BaseModel):
    status: str
    version: str
    components: dict[str, Any]
