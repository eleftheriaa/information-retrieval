"""Pydantic models for API requests and responses."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

# =========================================================
# Core Search Models
# =========================================================


class SearchQuery(BaseModel):
    """Basic search query."""

    query: str = Field(..., min_length=1, description="Search query")
    top_k: int = Field(20, ge=1, le=100, description="Number of results")


class SearchResult(BaseModel):
    """Single search result."""

    doc_id: int
    title: str
    text_snippet: str
    score: float
    url: str

    # --- AI scores (optional depending on pipeline stage) ---
    neural_score: float | None = None
    bm25_score: float | None = None
    semantic_score: float | None = None


class SearchResponse(BaseModel):
    """Unified Search Response (Smart Search)

    Used by:
    - /search  (Smart pipeline)
    - /search/rerank
    - /search/semantic/similar
    """

    query: str

    # Query Expansion (Did you mean?)
    did_you_mean: str | None = None

    # RAG Answer
    answer: str | None = None

    total_results: int
    results: list[SearchResult]
    search_time: float

    # Optional metadata (kept for compatibility)
    parameters: dict[str, Any] | None = None


# =========================================================
# Neural Reranking
# =========================================================


class RerankQuery(BaseModel):
    """Neural reranking query."""

    query: str = Field(..., min_length=1, description="Search query")
    retrieve_k: int = Field(100, ge=10, le=500, description="BM25 candidates to retrieve")
    rerank_top_k: int = Field(10, ge=1, le=50, description="Top results after reranking")


# =========================================================
# RAG Answer Generation
# =========================================================


class AnswerQuery(BaseModel):
    """RAG answer generation query."""

    query: str = Field(..., min_length=1, description="Question to answer")
    retrieve_k: int = Field(100, ge=10, le=500)
    rerank_top_k: int = Field(3, ge=1, le=10)
    max_context_chars: int = Field(2000, ge=500, le=5000)


class AnswerResponse(BaseModel):
    """Answer generation response."""

    query: str
    answer: str
    source_documents: list[SearchResult]
    search_time: float
    answer_generation_time: float
    parameters: dict[str, Any]


# =========================================================
# Embedding-Based Semantic Search (More Like This)
# =========================================================


class EmbeddingSearchQuery(BaseModel):
    """Query for embedding-based semantic search."""

    doc_id: int = Field(..., description="Source document ID")
    top_k: int = Field(10, ge=1, le=50)


# =========================================================
# Query Expansion (LLM)
# =========================================================


class QueryExpansionRequest(BaseModel):
    """Request for LLM-based query expansion."""

    query: str = Field(..., min_length=1)


class QueryExpansionResponse(BaseModel):
    """Response with expanded query."""

    original_query: str
    expanded_query: str
    expansion_time: float


# =========================================================
# Semantic Snippet Extraction
# =========================================================


class SemanticSnippetQuery(BaseModel):
    """Query for extracting semantic snippets from a document."""

    doc_id: int = Field(..., description="Document ID")
    query: str = Field(..., min_length=1)
    top_n: int = Field(3, ge=1, le=10)


# =========================================================
# Relevance Feedback (Term-Based - legacy)
# =========================================================


class RelevanceFeedbackQuery(BaseModel):
    """Term-based relevance feedback query (legacy)."""

    doc_id: int
    top_k: int = Field(10, ge=1, le=100)
    num_terms: int = Field(10, ge=1, le=50)
    k1: float = Field(1.2, ge=0.0, le=3.0)
    b: float = Field(0.75, ge=0.0, le=1.0)


# =========================================================
# Health & Monitoring
# =========================================================


class IndexStats(BaseModel):
    """Index statistics."""

    num_documents: int
    num_terms: int
    avg_doc_length: float
    index_size_mb: float | None = None


class HealthResponse(BaseModel):
    """Health check response."""

    status: str
    components: dict[str, bool]
    models: dict[str, str]
    index_loaded: bool = True
