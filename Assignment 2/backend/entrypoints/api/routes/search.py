"""API routes for search engine with AI enhancements."""

from __future__ import annotations

import sys
import time
from contextlib import suppress
from pathlib import Path

from fastapi import APIRouter, HTTPException

import backend.entrypoints.asgi as asgi_module
from backend.entrypoints.api.model import (
    AnswerQuery,
    AnswerResponse,
    EmbeddingSearchQuery,
    QueryExpansionRequest,
    QueryExpansionResponse,
    RelevanceFeedbackQuery,
    RerankQuery,
    SearchResponse,
    SearchResult,
    SemanticSnippetQuery,
)

sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent))


router = APIRouter(prefix="/search", tags=["Search"])


# ==================== Original BM25 Search ====================


@router.get("", response_model=SearchResponse)
async def search_documents(search_query: str, top_k: int = 20) -> SearchResponse:
    """Search documents using BM25 (original endpoint)."""

    searcher = asgi_module.searcher
    if searcher is None:
        raise HTTPException(status_code=503, detail="Search engine not initialized")

    if not search_query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty")

    try:
        start_time = time.time()

        results = searcher.search(query=search_query, top_k=top_k)

        search_time = round(time.time() - start_time, 4)

        formatted_results = []
        for r in results:
            snippet = r["text"][:300].replace("\n", " ").strip()
            if len(r["text"]) > 300:
                snippet += "..."
            formatted_results.append(
                SearchResult(
                    doc_id=r["doc_id"],
                    title=r["title"],
                    text_snippet=snippet,
                    score=round(r["score"], 4),
                    url=r["url"],
                )
            )

        return SearchResponse(
            query=search_query,
            total_results=len(formatted_results),
            results=formatted_results,
            search_time=search_time,
            parameters={"k1": 1.2, "b": 0.75, "top_k": len(results)},
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Search error: {str(e)}") from e


# ==================== Neural Reranked Search ====================


@router.post("/rerank", response_model=SearchResponse)
async def search_with_reranking(query_data: RerankQuery) -> SearchResponse:
    """Search with neural reranking for improved precision.

    This endpoint:
    1. Retrieves top-K candidates using BM25
    2. Reranks them using a neural cross-encoder
    3. Returns the top results based on neural scores
    """

    searcher = asgi_module.searcher
    reranker = asgi_module.neural_reranker

    if searcher is None:
        raise HTTPException(status_code=503, detail="Search engine not initialized")

    if reranker is None:
        raise HTTPException(
            status_code=503,
            detail="Neural reranker not available. Install sentence-transformers.",
        )

    try:
        start_time = time.time()

        # STAGE 1: BM25 Retrieval
        bm25_start = time.time()
        bm25_results = searcher.search(
            query=query_data.query,
            top_k=query_data.retrieve_k,
        )
        bm25_time = time.time() - bm25_start

        if not bm25_results:
            return SearchResponse(
                query=query_data.query,
                total_results=0,
                results=[],
                search_time=round(time.time() - start_time, 4),
                parameters={
                    "method": "neural_reranking",
                    "retrieve_k": query_data.retrieve_k,
                    "rerank_top_k": query_data.rerank_top_k,
                },
            )

        # STAGE 2: Neural Reranking
        rerank_start = time.time()
        reranked_results = reranker.rerank(
            query=query_data.query,
            documents=bm25_results,
            top_k=query_data.rerank_top_k,
        )
        rerank_time = time.time() - rerank_start

        total_time = time.time() - start_time

        # Format results
        formatted_results = []
        for r in reranked_results:
            snippet = r["text"][:300].replace("\n", " ").strip()
            if len(r["text"]) > 300:
                snippet += "..."

            formatted_results.append(
                SearchResult(
                    doc_id=r["doc_id"],
                    title=r["title"],
                    text_snippet=snippet,
                    score=round(r["neural_score"], 4),
                    neural_score=round(r["neural_score"], 4),
                    bm25_score=round(r.get("bm25_score", 0), 4),
                    url=r["url"],
                )
            )

        return SearchResponse(
            query=query_data.query,
            total_results=len(formatted_results),
            results=formatted_results,
            search_time=round(total_time, 4),
            parameters={
                "method": "neural_reranking",
                "retrieve_k": query_data.retrieve_k,
                "rerank_top_k": query_data.rerank_top_k,
                "bm25_time": round(bm25_time, 4),
                "rerank_time": round(rerank_time, 4),
            },
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Reranking error: {str(e)}") from e


# ==================== RAG Answer Generation ====================


@router.post("/answer", response_model=AnswerResponse)
async def generate_answer(query_data: AnswerQuery) -> AnswerResponse:
    """Generate a natural language answer using RAG.

    This endpoint:
    1. Retrieves relevant documents using BM25
    2. Reranks them using neural model (if available)
    3. Uses top documents as context for LLM
    4. Generates a natural language answer
    """

    searcher = asgi_module.searcher
    reranker = asgi_module.neural_reranker
    rag_gen = asgi_module.rag_generator

    if searcher is None:
        raise HTTPException(status_code=503, detail="Search engine not initialized")

    if rag_gen is None:
        raise HTTPException(
            status_code=503,
            detail="RAG generator not available. Set GROQ_API_KEY or GEMINI_API_KEY.",
        )

    try:
        search_start = time.time()

        # STAGE 1: Retrieve documents
        bm25_results = searcher.search(
            query=query_data.query,
            top_k=query_data.retrieve_k,
        )

        if not bm25_results:
            raise HTTPException(
                status_code=404, detail="No relevant documents found to answer the question."
            )

        # STAGE 2: Rerank (if available)
        if reranker is not None:
            results = reranker.rerank(
                query=query_data.query,
                documents=bm25_results,
                top_k=query_data.rerank_top_k,
            )
        else:
            results = bm25_results[: query_data.rerank_top_k]

        search_time = time.time() - search_start

        # STAGE 3: Generate answer
        answer_start = time.time()
        answer = rag_gen.generate_answer(
            query=query_data.query,
            documents=results,
            max_context_chars=query_data.max_context_chars,
        )
        answer_time = time.time() - answer_start

        # Format source documents
        source_docs = []
        for r in results[:3]:  # Top 3 sources
            snippet = r["text"][:200].replace("\n", " ").strip()
            if len(r["text"]) > 200:
                snippet += "..."

            source_docs.append(
                SearchResult(
                    doc_id=r["doc_id"],
                    title=r["title"],
                    text_snippet=snippet,
                    score=round(r.get("neural_score", r.get("score", 0)), 4),
                    url=r["url"],
                )
            )

        return AnswerResponse(
            query=query_data.query,
            answer=answer,
            source_documents=source_docs,
            search_time=round(search_time, 4),
            answer_generation_time=round(answer_time, 4),
            parameters={
                "method": "rag",
                "retrieve_k": query_data.retrieve_k,
                "rerank_top_k": query_data.rerank_top_k,
                "max_context_chars": query_data.max_context_chars,
                "llm_provider": rag_gen.api_provider,
            },
        )

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Answer generation error: {str(e)}") from e


# ==================== Embedding-Based Semantic Search ====================


@router.post("/semantic/similar", response_model=SearchResponse)
async def find_similar_documents(query_data: EmbeddingSearchQuery) -> SearchResponse:
    """Find semantically similar documents using embeddings (More Like This).

    This endpoint:
    1. Takes a document ID as input
    2. Uses pre-computed embeddings to find similar documents
    3. Returns top-K most similar documents by cosine similarity
    """

    enhanced_searcher = asgi_module.enhanced_searcher
    embedding_searcher = asgi_module.embedding_searcher

    if enhanced_searcher is None or embedding_searcher is None:
        raise HTTPException(
            status_code=503,
            detail="Embedding searcher not available. Check if embeddings are loaded.",
        )

    try:
        start_time = time.time()

        # Call the embedding searcher's more_like_this method
        similar_results = embedding_searcher.more_like_this(
            target_doc_id=query_data.doc_id, top_k=query_data.top_k
        )

        if not similar_results:
            raise HTTPException(
                status_code=404,
                detail=f"Document ID {query_data.doc_id} not found or no similar documents.",
            )

        # Get source document info
        bm25 = enhanced_searcher.bm25
        source_doc = bm25.doc_mapping.get(query_data.doc_id, {})
        source_title = source_doc.get("title", f"Document {query_data.doc_id}")

        # Format results
        formatted_results = []
        for doc_id, similarity_score in similar_results:
            # Get document metadata
            doc_info = bm25.doc_mapping.get(doc_id, {})
            title = doc_info.get("title", f"Document {doc_id}")
            url = f"https://pt.wikipedia.org/wiki/{title.replace(' ', '_')}" if title else ""

            # Get document text for snippet
            doc_text = bm25.get_document_text(doc_id) or ""
            snippet = doc_text[:300].replace("\n", " ").strip()
            if len(doc_text) > 300:
                snippet += "..."

            formatted_results.append(
                SearchResult(
                    doc_id=doc_id,
                    title=title,
                    text_snippet=snippet,
                    score=round(similarity_score, 4),
                    semantic_score=round(similarity_score, 4),
                    url=url,
                )
            )

        search_time = time.time() - start_time

        return SearchResponse(
            query=f"Similar to: {source_title}",
            total_results=len(formatted_results),
            results=formatted_results,
            search_time=round(search_time, 4),
            parameters={
                "method": "embedding_similarity",
                "source_doc_id": query_data.doc_id,
                "top_k": query_data.top_k,
            },
        )

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Semantic search error: {str(e)}") from e


# ==================== Query Expansion ====================


@router.post("/expand", response_model=QueryExpansionResponse)
async def expand_query(request: QueryExpansionRequest) -> QueryExpansionResponse:
    """Expand a query using LLM for better retrieval.

    This endpoint:
    1. Takes a user query
    2. Uses LLM to generate an expanded/reformulated query
    3. Returns both original and expanded queries
    """

    query_expander = asgi_module.query_expander

    if query_expander is None:
        raise HTTPException(
            status_code=503,
            detail="Query expansion not available. Check LLM configuration.",
        )

    try:
        start_time = time.time()

        expanded_query = query_expander.expand_query(request.query)

        expansion_time = time.time() - start_time

        return QueryExpansionResponse(
            original_query=request.query,
            expanded_query=expanded_query,
            expansion_time=round(expansion_time, 4),
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Query expansion error: {str(e)}") from e


# ==================== Semantic Snippet Extraction ====================


@router.post("/snippets", response_model=dict)
async def extract_semantic_snippets(query_data: SemanticSnippetQuery) -> dict:
    """Extract the most relevant snippets from a document using neural reranking.

    This endpoint:
    1. Takes a document ID and query
    2. Splits document into passages
    3. Ranks passages by relevance to query
    4. Returns top-N most relevant snippets
    """

    enhanced_searcher = asgi_module.enhanced_searcher
    snippet_extractor = asgi_module.snippet_extractor

    if enhanced_searcher is None or snippet_extractor is None:
        raise HTTPException(
            status_code=503, detail="Snippet extractor not available. Check configuration."
        )

    try:
        start_time = time.time()

        # Get document text
        bm25 = enhanced_searcher.bm25
        doc_text = bm25.get_document_text(query_data.doc_id)

        if not doc_text:
            raise HTTPException(
                status_code=404, detail=f"Document ID {query_data.doc_id} not found."
            )

        # Extract snippets
        snippets = snippet_extractor.extract_snippets(
            query=query_data.query,
            document_text=doc_text,
            top_n=query_data.top_n,
        )

        extraction_time = time.time() - start_time

        # Get document metadata
        doc_info = bm25.doc_mapping.get(query_data.doc_id, {})
        title = doc_info.get("title", f"Document {query_data.doc_id}")

        return {
            "doc_id": query_data.doc_id,
            "title": title,
            "query": query_data.query,
            "snippets": snippets,
            "extraction_time": round(extraction_time, 4),
        }

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Snippet extraction error: {str(e)}") from e


# ==================== Original Relevance Feedback ====================


@router.post("/similar", response_model=SearchResponse)
async def search_similar_documents(
    feedback_query: RelevanceFeedbackQuery,
) -> SearchResponse:
    """Find similar documents using term-based relevance feedback (original)."""

    searcher = asgi_module.searcher
    relevance_feedback = asgi_module.relevance_feedback

    if searcher is None or relevance_feedback is None:
        raise HTTPException(status_code=503, detail="Search engine not initialized")

    try:
        start_time = time.time()

        # Update parameters
        original_k1, original_b = searcher.k1, searcher.b
        searcher.k1, searcher.b = feedback_query.k1, feedback_query.b

        # Find similar
        results = relevance_feedback.find_similar(
            searcher=searcher,
            doc_id=feedback_query.doc_id,
            top_k=feedback_query.top_k,
            num_terms=feedback_query.num_terms,
        )

        # Restore parameters
        searcher.k1, searcher.b = original_k1, original_b

        search_time = time.time() - start_time

        # Get source document
        source_doc = searcher.doc_mapping.get(feedback_query.doc_id, {})
        source_title = source_doc.get("title", f"Document {feedback_query.doc_id}")

        # Format results
        formatted_results = []
        for result in results:
            text_snippet = result["text"][:300].replace("\n", " ").strip()
            if len(result["text"]) > 300:
                text_snippet += "..."

            formatted_results.append(
                SearchResult(
                    doc_id=result["doc_id"],
                    title=result["title"],
                    text_snippet=text_snippet,
                    score=round(result["score"], 4),
                    url=result["url"],
                )
            )

        return SearchResponse(
            query=f"Similar to: {source_title}",
            total_results=len(formatted_results),
            results=formatted_results,
            search_time=round(search_time, 4),
            parameters={
                "method": "term_based_relevance_feedback",
                "doc_id": feedback_query.doc_id,
                "k1": feedback_query.k1,
                "b": feedback_query.b,
                "top_k": feedback_query.top_k,
                "num_terms": feedback_query.num_terms,
            },
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error: {str(e)}") from e


# ==================== Get Document ====================


@router.get("/document/{doc_id}")
async def get_document(doc_id: int) -> dict:
    """Get full document by ID."""

    searcher = asgi_module.searcher

    if searcher is None:
        raise HTTPException(status_code=503, detail="Search engine not initialized")

    try:
        if doc_id not in searcher.doc_mapping:
            raise HTTPException(status_code=404, detail=f"Document {doc_id} not found")

        doc_info = searcher.doc_mapping[doc_id]
        doc_text = searcher.get_document_text(doc_id)

        return {
            "doc_id": doc_id,
            "title": doc_info["title"],
            "text": doc_text,
            "length": searcher.doc_lengths.get(doc_id, 0),
            "url": f"https://pt.wikipedia.org/wiki/{doc_info['title'].replace(' ', '_')}",
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) from e


# ==================== SMART SEARCH (FULL PIPELINE) ====================


@router.get("/smart", response_model=SearchResponse)
async def smart_search(
    search_query: str,
    retrieve_k: int = 500,
    rerank_top_k: int = 10,
    use_query_expansion: bool = False,
) -> SearchResponse:
    """Smart Search endpoint (Google-style).

    Pipeline:
    1. Query Expansion (LLM) -> Did You Mean
    2. BM25 Retrieval
    3. Neural Reranking
    4. Semantic Snippet Extraction
    5. RAG Answer (Top-1 doc)
    """

    searcher = asgi_module.searcher
    reranker = asgi_module.neural_reranker
    query_expander = asgi_module.query_expander
    snippet_extractor = asgi_module.snippet_extractor
    rag_gen = asgi_module.rag_generator

    if searcher is None:
        raise HTTPException(status_code=503, detail="Search engine not initialized")

    if not search_query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty")

    start_time = time.time()

    # -------------------------------------------------
    # 1️QUERY EXPANSION (Did you mean?)
    # -------------------------------------------------
    used_query = search_query
    did_you_mean = None

    if use_query_expansion and query_expander is not None:
        with suppress(Exception):
            expanded_query = query_expander.expand_query(search_query)
            if expanded_query.strip().lower() != search_query.strip().lower():
                used_query = expanded_query
                did_you_mean = expanded_query
    # -------------------------------------------------
    # 2️BM25 RETRIEVAL
    # -------------------------------------------------
    bm25_results = searcher.search(
        query=used_query,
        top_k=retrieve_k,
    )

    if not bm25_results:
        return SearchResponse(
            query=search_query,
            total_results=0,
            results=[],
            search_time=round(time.time() - start_time, 4),
            parameters={"used_query": used_query},
        )

    # -------------------------------------------------
    # 3️NEURAL RERANKING
    # -------------------------------------------------
    if reranker is not None:
        reranked_results = reranker.rerank(
            query=used_query,
            documents=bm25_results,
            top_k=rerank_top_k,
        )
    else:
        reranked_results = bm25_results[:rerank_top_k]

    # -------------------------------------------------
    # 4️SEMANTIC SNIPPETS
    # -------------------------------------------------
    formatted_results = []
    for r in reranked_results:
        snippet_text = r["text"]

        if snippet_extractor is not None:
            snippets = snippet_extractor.extract_snippets(
                query=used_query,
                document_text=r["text"],
                top_n=1,
            )
            if snippets:
                snippet_text = snippets[0]

        formatted_results.append(
            SearchResult(
                doc_id=r["doc_id"],
                title=r["title"],
                text_snippet=snippet_text,
                score=round(r.get("neural_score", r.get("score", 0)), 4),
                neural_score=r.get("neural_score"),
                bm25_score=r.get("bm25_score"),
                url=r["url"],
            )
        )

    # -------------------------------------------------
    # 5️ RAG ANSWER (Top-1)
    # -------------------------------------------------
    answer = None
    if rag_gen is not None:
        with suppress(Exception):
            answer = rag_gen.generate_answer(
                query=search_query,
                documents=reranked_results[:1],
            )
    # -------------------------------------------------
    # FINAL RESPONSE

    total_time = time.time() - start_time

    return SearchResponse(
        query=search_query,
        total_results=len(formatted_results),
        results=formatted_results,
        search_time=round(total_time, 4),
        answer=answer,
        parameters={
            "used_query": used_query,
            "did_you_mean": did_you_mean,
            "pipeline": "query_expansion → bm25 → neural_rerank → snippets → rag",
        },
    )
