"""
LLM Provider Abstraction Layer.

Supports:
  - OpenAI GPT-4o (default)
  - LLaMA3 via Ollama (local, zero cost)
  - Azure OpenAI (enterprise)

Set LLM_PROVIDER in .env to switch between providers.
"""

from __future__ import annotations

import os
from functools import lru_cache
from typing import Any

from app.utils.logger import get_logger

logger = get_logger(__name__)

LLM_PROVIDER = os.getenv("LLM_PROVIDER", "openai")   # openai | ollama | azure
OPENAI_MODEL  = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
OLLAMA_MODEL  = os.getenv("OLLAMA_MODEL", "llama3")
EMBED_MODEL   = os.getenv("EMBED_MODEL", "text-embedding-3-small")


# ---------------------------------------------------------------------------
# Chat completion
# ---------------------------------------------------------------------------

def get_llm(temperature: float = 0.0) -> Any:
    """
    Return a LangChain-compatible chat model for the configured provider.

    Examples
    --------
    llm = get_llm()
    response = llm.invoke("Summarise this clinical note: ...")
    """
    if LLM_PROVIDER == "openai":
        try:
            from langchain_openai import ChatOpenAI
            return ChatOpenAI(model=OPENAI_MODEL, temperature=temperature)
        except ImportError:
            raise ImportError("Install langchain-openai: pip install langchain-openai")

    if LLM_PROVIDER == "ollama":
        try:
            from langchain_ollama import ChatOllama
            return ChatOllama(model=OLLAMA_MODEL, temperature=temperature)
        except ImportError:
            raise ImportError("Install langchain-ollama: pip install langchain-ollama")

    if LLM_PROVIDER == "azure":
        try:
            from langchain_openai import AzureChatOpenAI
            return AzureChatOpenAI(
                azure_deployment=os.environ["AZURE_DEPLOYMENT"],
                azure_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"],
                api_version=os.getenv("AZURE_API_VERSION", "2024-02-01"),
                temperature=temperature,
            )
        except ImportError:
            raise ImportError("Install langchain-openai: pip install langchain-openai")

    raise ValueError(f"Unknown LLM_PROVIDER: {LLM_PROVIDER}. Choose openai | ollama | azure")


# ---------------------------------------------------------------------------
# Embeddings
# ---------------------------------------------------------------------------

@lru_cache(maxsize=1)
def _get_embedding_model() -> Any:
    """Cached embedding model instance."""
    if LLM_PROVIDER in ("openai", "azure"):
        try:
            from langchain_openai import OpenAIEmbeddings
            return OpenAIEmbeddings(model=EMBED_MODEL)
        except ImportError:
            raise ImportError("Install langchain-openai: pip install langchain-openai")

    if LLM_PROVIDER == "ollama":
        try:
            from langchain_ollama import OllamaEmbeddings
            return OllamaEmbeddings(model=OLLAMA_MODEL)
        except ImportError:
            raise ImportError("Install langchain-ollama: pip install langchain-ollama")

    # Fallback: random vectors (useful for unit tests without API keys)
    logger.warning("embedding_fallback", reason="No embedding model configured — using random vectors")
    return _RandomEmbedder()


def get_embeddings(texts: list[str]) -> list[list[float]]:
    """Embed a batch of texts. Returns list of float vectors."""
    model = _get_embedding_model()
    if isinstance(model, _RandomEmbedder):
        return model.embed_documents(texts)
    return model.embed_documents(texts)


# ---------------------------------------------------------------------------
# Test / CI fallback
# ---------------------------------------------------------------------------

class _RandomEmbedder:
    """Deterministic random embedder for tests — no API key required."""
    import hashlib

    DIM = 1536

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        import hashlib, struct
        results = []
        for text in texts:
            seed = int(hashlib.md5(text.encode()).hexdigest(), 16) % (2**32)
            rng = __import__("random").Random(seed)
            vec = [rng.gauss(0, 1) for _ in range(self.DIM)]
            norm = sum(x**2 for x in vec) ** 0.5
            results.append([x / norm for x in vec])
        return results

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]
