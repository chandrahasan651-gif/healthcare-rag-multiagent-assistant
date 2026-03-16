"""
Integration tests for the RAG indexing and retrieval pipeline.
Uses random embeddings so no API key is required.
"""

import os
import pytest

os.environ.setdefault("LLM_PROVIDER", "random")  # triggers _RandomEmbedder

from app.core.indexer import DocumentIndexer


@pytest.fixture
def indexer(tmp_path, monkeypatch):
    """Fresh indexer pointing to a temp directory."""
    monkeypatch.setattr("app.core.indexer.INDEX_PATH", tmp_path / "test_index")
    monkeypatch.setattr("app.core.indexer.METADATA_PATH", tmp_path / "test_meta.pkl")
    return DocumentIndexer()


def test_index_and_search(indexer):
    n = indexer.index_text(
        text="Hypertensive urgency requires immediate blood pressure management. "
             "Consider IV labetalol or oral nifedipine.",
        doc_type="clinical_note",
        source_id="test_doc_001",
    )
    assert n >= 1
    assert indexer.index_size() >= 1

    results = indexer.search("blood pressure treatment", top_k=3)
    assert isinstance(results, list)
    assert len(results) >= 1
    assert "content" in results[0]
    assert "relevance_score" in results[0]


def test_index_empty_index_returns_empty(indexer):
    results = indexer.search("anything")
    assert results == []


def test_doc_type_filter(indexer):
    indexer.index_text("Prior auth required for CPT 90837.", "prior_auth", "pa_001")
    indexer.index_text("Patient presents with chest pain.", "clinical_note", "cn_001")

    pa_results = indexer.search("authorization", top_k=5, doc_type_filter=["prior_auth"])
    assert all(r["doc_type"] == "prior_auth" for r in pa_results)


def test_index_size_increases(indexer):
    assert indexer.index_size() == 0
    indexer.index_text("First document content here.", "clinical_note", "doc1")
    assert indexer.index_size() >= 1
    indexer.index_text("Second document content here.", "clinical_note", "doc2")
    assert indexer.index_size() >= 2


def test_search_returns_top_k(indexer):
    for i in range(10):
        indexer.index_text(f"Clinical finding number {i} about patient health.", "clinical_note", f"doc_{i}")
    results = indexer.search("patient health", top_k=3)
    assert len(results) <= 3
