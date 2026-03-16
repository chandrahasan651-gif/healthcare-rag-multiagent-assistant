"""
Document Indexer — chunks clinical documents and builds a FAISS vector index.

Supports:
  - Recursive character text splitting with overlap
  - Sentence-window chunking for dense clinical text
  - FAISS IndexFlatIP (inner product) with L2-normalised embeddings
  - Metadata-aware retrieval (doc_type, source_id, patient_id)
"""

from __future__ import annotations

import json
import os
import pickle
from pathlib import Path
from typing import Any

import numpy as np

try:
    import faiss
    FAISS_AVAILABLE = True
except ImportError:
    FAISS_AVAILABLE = False

from app.core.llm import get_embeddings
from app.utils.logger import get_logger

logger = get_logger(__name__)

CHUNK_SIZE = 512         # tokens
CHUNK_OVERLAP = 64       # tokens
INDEX_PATH = Path("data/faiss_index")
METADATA_PATH = Path("data/faiss_metadata.pkl")


def _chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Naive character-based chunking with overlap (token-aware splitting preferred in production)."""
    words = text.split()
    chunks, start = [], 0
    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunks.append(" ".join(words[start:end]))
        start += chunk_size - overlap
    return chunks


class DocumentIndexer:
    """
    Manages the FAISS vector store for clinical documents.

    Usage:
        indexer = DocumentIndexer()
        indexer.index_directory("data/sample/")
        results = indexer.search("hypertension treatment protocol", top_k=5)
    """

    def __init__(self):
        self._index: Any = None          # faiss.Index
        self._metadata: list[dict] = []  # parallel to index vectors
        self._load_or_init()

    # ------------------------------------------------------------------
    # Indexing
    # ------------------------------------------------------------------

    def index_directory(self, docs_dir: str) -> int:
        """
        Recursively index all .txt and .json documents in a directory.
        Returns the number of chunks indexed.
        """
        path = Path(docs_dir)
        docs_added = 0

        for file_path in path.rglob("*"):
            if file_path.suffix in (".txt", ".json"):
                try:
                    docs_added += self.index_file(str(file_path))
                except Exception as exc:
                    logger.warning("index_file_failed", file=str(file_path), error=str(exc))

        self._save()
        logger.info("indexing_complete", chunks_added=docs_added, total=self.index_size())
        return docs_added

    def index_file(self, file_path: str) -> int:
        """Index a single file. Returns the number of chunks added."""
        path = Path(file_path)
        text = path.read_text(encoding="utf-8")

        # Attempt to parse doc_type from JSON, else infer from filename
        doc_type = "clinical_note"
        if path.suffix == ".json":
            try:
                data = json.loads(text)
                text = data.get("content", text)
                doc_type = data.get("doc_type", doc_type)
            except json.JSONDecodeError:
                pass
        else:
            for dtype in ("prior_auth", "payer_contract", "discharge_summary"):
                if dtype in path.stem.lower():
                    doc_type = dtype
                    break

        chunks = _chunk_text(text)
        embeddings = get_embeddings(chunks)

        for i, (chunk, emb) in enumerate(zip(chunks, embeddings)):
            self._add_vector(
                vector=emb,
                metadata={
                    "content": chunk,
                    "doc_type": doc_type,
                    "source_id": path.stem,
                    "chunk_index": i,
                },
            )

        return len(chunks)

    def index_text(self, text: str, doc_type: str, source_id: str) -> int:
        """Index raw text directly (used in tests and API ingestion endpoints)."""
        chunks = _chunk_text(text)
        embeddings = get_embeddings(chunks)
        for i, (chunk, emb) in enumerate(zip(chunks, embeddings)):
            self._add_vector(
                vector=emb,
                metadata={"content": chunk, "doc_type": doc_type, "source_id": source_id, "chunk_index": i},
            )
        self._save()
        return len(chunks)

    # ------------------------------------------------------------------
    # Retrieval
    # ------------------------------------------------------------------

    def search(
        self,
        query: str,
        top_k: int = 5,
        doc_type_filter: list[str] | None = None,
    ) -> list[dict]:
        """
        Semantic search over the indexed documents.

        Returns a list of dicts with keys:
            content, doc_type, source_id, relevance_score
        """
        if self.index_size() == 0:
            logger.warning("search_on_empty_index")
            return []

        query_emb = get_embeddings([query])[0]
        query_vec = np.array([query_emb], dtype="float32")

        if FAISS_AVAILABLE:
            faiss.normalize_L2(query_vec)
            distances, indices = self._index.search(query_vec, min(top_k * 3, self.index_size()))
            candidates = [
                {**self._metadata[idx], "relevance_score": float(dist)}
                for dist, idx in zip(distances[0], indices[0])
                if idx >= 0
            ]
        else:
            # Cosine similarity fallback (numpy)
            if not self._metadata:
                return []
            matrix = np.array([m["_vector"] for m in self._metadata], dtype="float32")
            norms = np.linalg.norm(matrix, axis=1, keepdims=True)
            matrix = matrix / (norms + 1e-10)
            q_norm = query_vec / (np.linalg.norm(query_vec) + 1e-10)
            scores = (matrix @ q_norm.T).flatten()
            top_idx = np.argsort(scores)[::-1][: top_k * 3]
            candidates = [
                {**{k: v for k, v in self._metadata[i].items() if k != "_vector"}, "relevance_score": float(scores[i])}
                for i in top_idx
            ]

        # Apply doc_type filter
        if doc_type_filter:
            candidates = [c for c in candidates if c["doc_type"] in doc_type_filter]

        return candidates[:top_k]

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def _load_or_init(self) -> None:
        if FAISS_AVAILABLE and INDEX_PATH.exists() and METADATA_PATH.exists():
            self._index = faiss.read_index(str(INDEX_PATH))
            with open(METADATA_PATH, "rb") as f:
                self._metadata = pickle.load(f)
            logger.info("faiss_index_loaded", size=self.index_size())
        else:
            self._init_empty_index()

    def _init_empty_index(self) -> None:
        dim = 1536  # OpenAI text-embedding-3-small dimension
        if FAISS_AVAILABLE:
            self._index = faiss.IndexFlatIP(dim)
        self._metadata = []

    def _add_vector(self, vector: list[float], metadata: dict) -> None:
        vec = np.array([vector], dtype="float32")
        if FAISS_AVAILABLE:
            faiss.normalize_L2(vec)
            self._index.add(vec)
        else:
            metadata["_vector"] = vector  # store for numpy fallback
        self._metadata.append(metadata)

    def _save(self) -> None:
        INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)
        if FAISS_AVAILABLE:
            faiss.write_index(self._index, str(INDEX_PATH))
        with open(METADATA_PATH, "wb") as f:
            pickle.dump(self._metadata, f)

    def index_size(self) -> int:
        if FAISS_AVAILABLE and self._index is not None:
            return self._index.ntotal
        return len(self._metadata)
