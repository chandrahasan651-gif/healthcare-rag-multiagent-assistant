"""
Clinical RAG Agent — FastAPI Application Entry Point
"""

from contextlib import asynccontextmanager
import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import router
from app.core.indexer import DocumentIndexer
from app.utils.logger import get_logger

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup and shutdown lifecycle events."""
    logger.info("Initialising Clinical RAG Agent...")
    # Warm up the vector index on startup
    indexer = DocumentIndexer()
    app.state.indexer = indexer
    logger.info("Vector index ready.", index_size=indexer.index_size())
    yield
    logger.info("Shutting down Clinical RAG Agent.")


app = FastAPI(
    title="Clinical RAG Agent",
    description=(
        "Multi-agent RAG system for clinical document intelligence. "
        "Processes clinical notes, prior authorizations, and payer contracts "
        "with PII/PHI redaction and HIPAA-aligned guardrails."
    ),
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router, prefix="/v1")


@app.get("/health", tags=["system"])
async def health():
    return {"status": "ok", "version": "1.0.0"}


if __name__ == "__main__":
    uvicorn.run("app.api.main:app", host="0.0.0.0", port=8000, reload=True)
