# 🏥 Clinical RAG Agent

> A production-grade Multi-Agent RAG system for processing clinical notes, prior authorizations, and payer contracts — with PII/PHI redaction and HIPAA-aligned guardrails.

![Python](https://img.shields.io/badge/Python-3.11-blue) ![LangChain](https://img.shields.io/badge/LangChain-0.2-green) ![FastAPI](https://img.shields.io/badge/FastAPI-0.111-teal) ![Docker](https://img.shields.io/badge/Docker-Ready-blue) ![License](https://img.shields.io/badge/License-MIT-yellow)

---

## 📌 Overview

This project implements an **end-to-end Generative AI platform** for healthcare document intelligence. It ingests clinical notes, prior authorization requests, and payer contracts, then uses a **multi-agent LangGraph workflow** with **RAG (Retrieval-Augmented Generation)** to produce structured, PII-masked summaries and decision outputs.

### Key Capabilities

| Feature | Details |
|---|---|
| **RAG Pipeline** | LLaMA3 / GPT-4o + FAISS vector store for relationship-aware retrieval |
| **Multi-Agent Orchestration** | LangGraph + CrewAI agents for claim validation and authorization |
| **PII/PHI Redaction** | Presidio-based redaction before all LLM inference |
| **Explainability** | RAGAS metrics + SHAP-based answer attribution |
| **REST API** | FastAPI with typed Pydantic schemas and versioned endpoints |
| **Observability** | LangSmith tracing + structured logging |
| **CI/CD** | GitHub Actions with automated tests and Docker build |

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        FastAPI Gateway                          │
│              /v1/summarize  |  /v1/authorize  |  /v1/query      │
└──────────────────────────┬──────────────────────────────────────┘
                           │
              ┌────────────▼────────────┐
              │    PII/PHI Redaction    │  ← Presidio Engine
              │  (pre-inference layer)  │
              └────────────┬────────────┘
                           │
        ┌──────────────────▼──────────────────┐
        │         LangGraph Orchestrator       │
        │                                      │
        │  ┌──────────┐    ┌───────────────┐  │
        │  │  Triage  │───▶│ RAG Retrieval │  │
        │  │  Agent   │    │    Agent      │  │
        │  └──────────┘    └──────┬────────┘  │
        │                         │            │
        │  ┌──────────┐    ┌──────▼────────┐  │
        │  │ Summary  │◀───│  Reasoning    │  │
        │  │  Agent   │    │    Agent      │  │
        │  └──────────┘    └───────────────┘  │
        └──────────────────────────────────────┘
                           │
              ┌────────────▼────────────┐
              │      FAISS Vector DB    │  ← Chunked clinical docs
              │   + Neo4j (optional)    │  ← Relationship graph
              └─────────────────────────┘
```

---

## 🚀 Quick Start

### Prerequisites
- Python 3.11+
- Docker & Docker Compose
- OpenAI API key (or Ollama for local LLaMA3)

### 1. Clone & Install

```bash
git clone https://github.com/YOUR_USERNAME/clinical-rag-agent.git
cd clinical-rag-agent

python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure Environment

```bash
cp .env.example .env
# Edit .env with your API keys
```

### 3. Run with Docker Compose

```bash
docker-compose up --build
```

### 4. Run Locally

```bash
# Index sample clinical documents
python -m app.core.indexer --docs data/sample/

# Start FastAPI server
uvicorn app.api.main:app --reload --port 8000
```

### 5. Test the API

```bash
# Summarize a clinical note
curl -X POST http://localhost:8000/v1/summarize \
  -H "Content-Type: application/json" \
  -d '{"document": "Patient John D. (DOB 01/01/1970) presents with...", "doc_type": "clinical_note"}'

# Run prior auth check
curl -X POST http://localhost:8000/v1/authorize \
  -H "Content-Type: application/json" \
  -d '{"patient_id": "P-001", "procedure_code": "90837", "payer": "BlueCross"}'
```

---

## 📂 Project Structure

```
clinical-rag-agent/
├── app/
│   ├── agents/
│   │   ├── triage_agent.py       # Document classification agent
│   │   ├── retrieval_agent.py    # RAG retrieval agent
│   │   ├── reasoning_agent.py    # Clinical reasoning agent
│   │   └── summary_agent.py      # Final summary agent
│   ├── api/
│   │   ├── main.py               # FastAPI app entry point
│   │   ├── routes.py             # API route definitions
│   │   └── schemas.py            # Pydantic request/response models
│   ├── core/
│   │   ├── indexer.py            # Document chunking + FAISS indexing
│   │   ├── graph.py              # LangGraph workflow definition
│   │   ├── llm.py                # LLM provider abstraction
│   │   └── redactor.py           # PII/PHI redaction engine
│   └── utils/
│       ├── metrics.py            # RAGAS evaluation metrics
│       └── logger.py             # Structured logging
├── data/sample/                  # Sample clinical documents
├── notebooks/
│   └── 01_rag_exploration.ipynb  # End-to-end demo notebook
├── tests/
│   ├── test_redactor.py
│   ├── test_rag_pipeline.py
│   └── test_api.py
├── .github/workflows/
│   └── ci.yml                    # GitHub Actions CI/CD
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── .env.example
```

---

## 🔬 Evaluation & Metrics

The pipeline is evaluated using **RAGAS** (Retrieval Augmented Generation Assessment):

| Metric | Description | Target |
|---|---|---|
| `faithfulness` | Answer grounded in retrieved context | > 0.85 |
| `answer_relevancy` | Answer relevant to the question | > 0.80 |
| `context_recall` | Relevant chunks retrieved | > 0.75 |
| `context_precision` | Precision of retrieved chunks | > 0.80 |

Run evaluation:
```bash
python -m app.utils.metrics --eval-set data/sample/eval_set.json
```

---

## 🔒 HIPAA & Responsible AI

- **PII/PHI Redaction**: All documents are scrubbed of 18 HIPAA identifiers before LLM inference using Microsoft Presidio
- **Prompt Guardrails**: Adversarial prompt injection detection via LangSmith
- **Audit Logging**: Every inference call is logged with redacted inputs for compliance review
- **Red Teaming**: Prompt adversarial tests included in `tests/test_guardrails.py`
- **No PHI Storage**: Vector embeddings are computed on redacted text only

---

## 🛠️ Tech Stack

| Layer | Technologies |
|---|---|
| LLM | OpenAI GPT-4o / LLaMA3 via Ollama |
| Orchestration | LangChain, LangGraph, CrewAI |
| Vector Store | FAISS (local), Pinecone (cloud) |
| Redaction | Microsoft Presidio |
| API | FastAPI, Pydantic v2 |
| Observability | LangSmith, structlog |
| Evaluation | RAGAS |
| Infra | Docker, GitHub Actions |

---

## 📊 Demo Notebook

See [`notebooks/01_rag_exploration.ipynb`](notebooks/01_rag_exploration.ipynb) for a full walkthrough including:
- Document ingestion and chunking
- FAISS index construction
- Multi-agent workflow execution
- PII redaction before/after comparison
- RAGAS evaluation results

---

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.
