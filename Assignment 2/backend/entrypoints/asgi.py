"""ASGI application setup with all AI components.

This file initializes the FastAPI app and loads all search components:
- BM25 searcher
- Neural reranker
- RAG generator
- Embedding searcher
- Query expander
- Snippet extractor
"""

from __future__ import annotations

import json
import logging
import os

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from backend.entrypoints.api.routes.healthcheck import router as health_router
from backend.entrypoints.api.routes.search import router as search_router
from backend.src.optional.embedding_searcher import EmbeddingSearcher
from backend.src.optional.query_expansion import LLMQueryExpander
from backend.src.optional.snippet_extractor import SnippetExtractor
from backend.src.rag.llm_client import RAGGenerator
from backend.src.searcher.bm25_searcher import FastBM25Searcher
from backend.src.searcher.neural_reranker import NeuralReranker
from backend.src.searcher.relevance_feedback import RelevanceFeedback
from backend.src.searcher.searcher_AI import EnhancedSearcher

logger = logging.getLogger(__name__)


# keep non-ASCII like "História"
class UTF8JSONResponse(JSONResponse):
    media_type = "application/json; charset=utf-8"

    def render(self, content) -> bytes:
        return json.dumps(
            content,
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
        ).encode("utf-8")


# ==================== Global Components ====================
# These are loaded once at startup and shared across requests

# Original components
searcher: FastBM25Searcher | None = None
relevance_feedback: RelevanceFeedback | None = None

# AI components
neural_reranker: NeuralReranker | None = None
rag_generator: RAGGenerator | None = None

# Enhanced searcher (combines all features)
enhanced_searcher: EnhancedSearcher | None = None

# Optional AI enhancements
embedding_searcher: EmbeddingSearcher | None = None
query_expander: LLMQueryExpander | None = None
snippet_extractor: SnippetExtractor | None = None


# ==================== FastAPI App ====================

app = FastAPI(
    title="AI-Enhanced Search Engine",
    description="BM25 + Neural Reranking + RAG + Semantic Search",
    version="2.0.0",
    default_response_class=UTF8JSONResponse,
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Adjust for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ==================== Startup Event ====================


@app.on_event("startup")
async def startup_event() -> None:
    """Initialize all search components on startup."""
    global searcher, relevance_feedback, neural_reranker, rag_generator
    global enhanced_searcher, embedding_searcher, query_expander, snippet_extractor

    logger.info("=" * 70)
    logger.info("Starting AI-Enhanced Search Engine...")
    logger.info("=" * 70)

    index_dir = os.getenv("INDEX_DIR", "index_data")

    # 1. BM25 Searcher (required)
    try:
        searcher = FastBM25Searcher(index_dir=index_dir)
        logger.info("BM25 searcher loaded (%d docs)", searcher.num_documents)
    except Exception as e:
        logger.error("Failed to load BM25 searcher: %s", e)
        raise

    # 2. Relevance Feedback (original)
    try:
        relevance_feedback = RelevanceFeedback()
        logger.info("✓ Relevance feedback loaded")
    except (RuntimeError, ValueError, TypeError) as e:
        logger.warning(" Relevance feedback not available: %s", e)
        relevance_feedback = None

    # 3. Neural Reranker
    try:
        reranker_model = os.getenv("RERANKER_MODEL", "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1")
        neural_reranker = NeuralReranker(model_name=reranker_model)
        logger.info("✓ Neural reranker loaded (%s)", reranker_model)
    except (RuntimeError, ValueError, TypeError) as e:
        logger.warning("Neural reranker not available: %s", e)
        logger.warning("    Neural reranking endpoints will be disabled")
        neural_reranker = None

    # 4. RAG Generator
    try:
        llm_provider = os.getenv("LLM_PROVIDER", "groq")
        llm_model = os.getenv("LLM_MODEL")
        rag_generator = RAGGenerator(api_provider=llm_provider, model=llm_model)
        logger.info("✓ RAG generator loaded (%s)", llm_provider)
    except ValueError as e:
        logger.warning("RAG generator not available: %s", e)
        logger.warning("    Answer generation endpoints will be disabled")
        logger.warning("    Set GROQ_API_KEY or GEMINI_API_KEY to enable")
        rag_generator = None

    # 5. Embedding Searcher (semantic search)
    try:
        embedding_searcher = EmbeddingSearcher(index_dir=index_dir)
        if embedding_searcher.embeddings is not None:
            logger.info(
                "Embedding searcher loaded (%d embeddings)", len(embedding_searcher.embeddings)
            )
        else:
            logger.warning("Embeddings not found, semantic search disabled")
            embedding_searcher = None
    except (RuntimeError, ValueError, TypeError) as e:
        logger.warning("Embedding searcher not available: %s", e)
        embedding_searcher = None

    # 6. Query Expander (requires RAG generator)
    if rag_generator is not None:
        try:
            query_expander = LLMQueryExpander(llm_config=rag_generator)
            logger.info("Query expander loaded")
        except (RuntimeError, ValueError, TypeError) as e:
            logger.warning("Query expander not available: %s", e)
            query_expander = None
    else:
        query_expander = None

    # 7. Snippet Extractor (requires neural reranker)
    if neural_reranker is not None:
        try:
            snippet_extractor = SnippetExtractor(reranker_instance=neural_reranker)
            logger.info("Snippet extractor loaded")
        except (RuntimeError, ValueError, TypeError) as e:
            logger.warning("Snippet extractor not available: %s", e)
            snippet_extractor = None
    else:
        snippet_extractor = None

    # 8. Enhanced Searcher (combines all features)
    try:
        enhanced_searcher = EnhancedSearcher(
            index_dir=index_dir,
            reranker_model=os.getenv(
                "RERANKER_MODEL", "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
            ),
            llm_provider=llm_provider if rag_generator else None,
            llm_model=llm_model,
        )
        logger.info("✓ Enhanced searcher initialized")
    except (RuntimeError, ValueError, TypeError) as e:
        logger.warning("Enhanced searcher not available: %s", e)
        enhanced_searcher = None

    logger.info("=" * 70)
    logger.info("Startup complete!")
    logger.info(
        "Components: BM25=%s, Reranker=%s, RAG=%s, Embeddings=%s",
        searcher is not None,
        neural_reranker is not None,
        rag_generator is not None,
        embedding_searcher is not None,
    )
    logger.info("=" * 70)


@app.on_event("shutdown")
async def shutdown_event() -> None:
    """Cleanup on shutdown."""
    logger.info("Shutting down search engine")


# ==================== Include Routers ====================


app.include_router(health_router)
app.include_router(search_router)


# ==================== Health Check ====================


@app.get("/health")
async def health_check() -> dict:
    """Health check endpoint."""
    return {
        "status": "ok",
        "components": {
            "bm25": searcher is not None,
            "relevance_feedback": relevance_feedback is not None,
            "neural_reranker": neural_reranker is not None,
            "rag_generator": rag_generator is not None,
            "embedding_searcher": embedding_searcher is not None,
            "query_expander": query_expander is not None,
            "snippet_extractor": snippet_extractor is not None,
            "enhanced_searcher": enhanced_searcher is not None,
        },
        "models": {
            "reranker": os.getenv("RERANKER_MODEL", "mmarco-mMiniLMv2-L12-H384-v1"),
            "llm": os.getenv("LLM_PROVIDER", "groq"),
        },
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "backend.entrypoints.asgi:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info",
    )
