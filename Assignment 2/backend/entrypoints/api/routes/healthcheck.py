"""Health check endpoints."""

from __future__ import annotations

import os

from fastapi import APIRouter

import backend.entrypoints.asgi as asgi_module
from backend.entrypoints.api.model import HealthResponse, IndexStats

router = APIRouter(prefix="/health", tags=["Health"])


@router.get("", response_model=HealthResponse)
async def health_check() -> HealthResponse:
    """Health check endpoint."""

    return HealthResponse(
        status="ok",
        index_loaded=asgi_module.searcher is not None,
        components={
            "bm25": asgi_module.searcher is not None,
            "relevance_feedback": asgi_module.relevance_feedback is not None,
            "neural_reranker": asgi_module.neural_reranker is not None,
            "rag_generator": asgi_module.rag_generator is not None,
            "embedding_searcher": asgi_module.embedding_searcher is not None,
            "query_expander": asgi_module.query_expander is not None,
            "snippet_extractor": asgi_module.snippet_extractor is not None,
        },
        models={
            "reranker": os.getenv("RERANKER_MODEL", "mmarco-mMiniLMv2-L12-H384-v1"),
            "llm": os.getenv("LLM_PROVIDER", "groq"),
        },
    )


@router.get("/stats", response_model=IndexStats)
async def get_index_stats() -> IndexStats:
    """Get index statistics."""

    if asgi_module.searcher is None:
        return IndexStats(
            num_documents=0,
            num_terms=0,
            avg_doc_length=0.0,
            index_size_mb=None,
        )

    stats = asgi_module.searcher.get_statistics()

    return IndexStats(
        num_documents=int(stats["num_documents"]),
        num_terms=int(stats["num_terms"]),
        avg_doc_length=float(stats["avg_doc_length"]),
        index_size_mb=None,
    )
