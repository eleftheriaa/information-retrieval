# GROQ_API_KEY = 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, saved in the environment
#  variables.
"""Enhanced BM25 Searcher with AI capabilities.

Integrates neural reranking and answer generation with the existing BM25 searcher.
"""

from __future__ import annotations

import logging
import time

from backend.src.optional.embedding_searcher import EmbeddingSearcher
from backend.src.optional.query_expansion import LLMQueryExpander
from backend.src.optional.snippet_extractor import SnippetExtractor
from backend.src.rag.llm_client import RAGGenerator
from backend.src.searcher.bm25_searcher import FastBM25Searcher
from backend.src.searcher.neural_reranker import NeuralReranker

logger = logging.getLogger(__name__)


class EnhancedSearcher:
    """AI-enhanced search engine combining BM25, neural reranking, and answer generation.

    This implements a three-stage pipeline:
    1. Retrieve: Fast BM25 to get top-K candidates
    2. Rerank: Neural cross-encoder for better ranking
    3. Generate: Optional LLM-based answer generation (RAG)

    Args:
        index_dir: Directory containing BM25 index files.
        reranker_model: HuggingFace model for reranking.
        llm_provider: 'groq' or 'gemini' for answer generation.
        k1: BM25 k1 parameter.
        b: BM25 b parameter.
    """

    def __init__(
        self,
        index_dir: str = "index_data",
        reranker_model: str = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1",
        llm_provider: str = "groq",
        llm_model: str | None = None,
        k1: float = 1.2,
        b: float = 0.75,
    ) -> None:
        logger.info("Initializing Enhanced Searcher...")

        # Stage 1: BM25 Retriever
        self.bm25 = FastBM25Searcher(index_dir=index_dir, k1=k1, b=b)
        logger.info("BM25 searcher loaded")

        # Stage 2: Neural Reranker
        self.reranker = NeuralReranker(model_name=reranker_model)
        logger.info("Neural reranker loaded")

        # Stage 3: Answer Generator (lazy initialization)
        self._rag_generator: RAGGenerator | None = None  # FIXED: UP007 on line 55
        self.llm_provider = llm_provider
        self.llm_model = llm_model  # Store model name for lazy loading

        # Extra Stage: Snippet Extractor, Relevance Feedback with Embeddings
        self.embedding_searcher = EmbeddingSearcher(index_dir=index_dir)
        self.snippet_extractor = SnippetExtractor(reranker_instance=self.reranker)

        self.query_expander: LLMQueryExpander | None = None
        if self.llm_provider:
            try:
                # 1. Initialize RAGGenerator: This creates the instance and loads the API key/URL.
                rag_config_instance = RAGGenerator(
                    api_provider=self.llm_provider, model=self.llm_model
                )

                # 2. Pass the RAGGenerator instance to the Query Expander
                # The expander reuses the settings (api_key, api_url, model) from this instance.
                self.query_expander = LLMQueryExpander(llm_config=rag_config_instance)

                # 3. Store this instance for later RAG use (lazy loading container)
                self._rag_generator = rag_config_instance
            except ValueError as e:
                logger.error(
                    "LLM Initialization Failed for RAG/Query Expansion: %s. "
                    "LLM features disabled.",
                    e,
                )
                # If it fails (e.g., no API key), both are left as None/inactive.

        logger.info("Enhanced searcher ready!")

    @property
    def rag_generator(self) -> RAGGenerator:
        """Lazy-load the RAG generator (only when needed)."""
        if self._rag_generator is None:
            try:
                self._rag_generator = RAGGenerator(
                    api_provider=self.llm_provider, model=self.llm_model
                )
                logger.info("✓ RAG generator loaded")
            except ValueError as e:
                logger.error("Failed to initialize RAG generator: %s", e)
                raise
        return self._rag_generator

    def search(
        self,
        query: str,
        retrieve_k: int = 500,
        rerank_top_k: int = 10,
        generate_answer: bool = False,
        expand_query: bool = False,
        verbose: bool = False,
    ) -> dict:
        """Execute the complete search pipeline.

        Args:
            query: User's search query.
            retrieve_k: Number of candidates to retrieve with BM25.
            rerank_top_k: Number of top results after neural reranking.
            generate_answer: Whether to generate a direct answer using RAG.
            verbose: Print detailed timing information.

        Returns:
            Dictionary containing:
                - query: Original query
                - results: List of reranked documents
                - answer: Generated answer (if generate_answer=True)
                - timings: Execution time for each stage
        """
        timings = {}

        if verbose:
            logger.info("%s", "=" * 70)
            logger.info("Query: '%s'", query)
            logger.info("=" * 70)

        # STAGE 1: BM25 Retrieval
        start = time.time()
        bm25_results = self.bm25.search(query, top_k=retrieve_k)
        timings["bm25_retrieval"] = time.time() - start

        if verbose:
            logger.info(
                "[1/3] BM25 Retrieval: %d docs in %.3fs",
                len(bm25_results),
                timings["bm25_retrieval"],
            )

        if not bm25_results:
            return {
                "query": query,
                "results": [],
                "answer": None,
                "timings": timings,
            }

        # STAGE 2: Neural Reranking
        start = time.time()
        reranked_results = self.reranker.rerank(
            query=query,
            documents=bm25_results,
            top_k=rerank_top_k,
        )
        timings["neural_reranking"] = time.time() - start

        if verbose:
            logger.info(
                "[2/3] Neural Reranking: top %d in %.3fs",
                len(reranked_results),
                timings["neural_reranking"],
            )

        # STAGE 3: Answer Generation (optional)
        answer = None
        if generate_answer:
            start = time.time()
            try:
                answer = self.rag_generator.generate_answer(
                    query=query,
                    documents=reranked_results,
                )
                timings["answer_generation"] = time.time() - start

                if verbose:
                    logger.info(
                        "[3/3] Answer Generation: %.3fs",
                        timings["answer_generation"],
                    )
            except (RuntimeError, ValueError, TypeError) as e:
                logger.error("Answer generation failed: %s", e)
                answer = f"Erro ao gerar resposta: {e}"
                timings["answer_generation"] = 0.0

        total_time = sum(timings.values())
        timings["total"] = total_time

        if verbose:
            logger.info("\nTotal time: %.3fs", total_time)

        return {
            "query": query,
            "results": reranked_results,
            "answer": answer,
            "timings": timings,
        }

    def display_results(self, search_output: dict, show_snippets: bool = True) -> None:
        """Pretty-print search results.

        Args:
            search_output: Output from search() method.
            show_snippets: Whether to show text snippets.
        """
        print("\n" + "=" * 80)
        print(f"QUERY: {search_output['query']}")
        print("=" * 80)

        # Display generated answer (if available)
        if search_output.get("answer"):
            print("\nRESPOSTA GERADA:")
            print("-" * 80)
            print(search_output["answer"])
            print("-" * 80)

        # Display documents
        results = search_output["results"]
        if results:
            print(f"\nTOP {len(results)} DOCUMENTOS:")
            print("-" * 80)

            for i, doc in enumerate(results, 1):
                print(f"\n{i}. {doc.get('title', 'Sem título')} (ID: {doc.get('doc_id', 'N/A')})")
                print(f"   Neural Score: {doc.get('neural_score', 0):.4f}", end="")

                if "bm25_score" in doc:
                    print(f" | BM25 Score: {doc['bm25_score']:.2f}")
                else:
                    print()

                if doc.get("url"):
                    print(f"   URL: {doc['url']}")

                if show_snippets and doc.get("text"):
                    snippet = self.snippet_extractor.extract_snippets(
                        query=search_output["query"],
                        document_text=doc["text"],
                        top_n=2,
                    )
                    # snippet = doc["text"][:200].replace("\n", " ")
                    print(f"   Preview: {snippet[0]}...")  # Print only the first snippet
        else:
            print("\nNenhum resultado encontrado.")

        # Display timings
        if "timings" in search_output:
            print("\n⏱️  TIMINGS:")
            print("-" * 80)
            timings = search_output["timings"]
            for stage, duration in timings.items():
                if stage != "total":
                    print(f"   {stage}: {duration:.3f}s")
            print(f"   Total: {timings.get('total', 0):.3f}s")

        print("=" * 80)

    def find_similar_for_user_doc(
        self, target_doc_id: int, top_k_similar: int = 4, query=""
    ) -> list[dict]:
        """Executes the 'More Like This' semantic search for a user-specified document ID.

        It retrieves the top K semantically similar documents, fetching their titles
        and generating a preview snippet for console printing.

        Args:
            target_doc_id: The ID of the document the user is interested in.
            top_k_similar: The number of similar documents to return (e.g., 4).

        Returns:
            A list of similar document results, sorted by highest semantic score first.
        """

        # 1. VECTOR SEARCH: Get similar doc_id's and scores
        # This method already returns results sorted by score (highest first).
        similar_docs = self.embedding_searcher.more_like_this(
            target_doc_id=target_doc_id, top_k=top_k_similar
        )

        final_results = []

        # We need the title of the original document for the print header
        original_doc_title = self.bm25.doc_mapping.get(target_doc_id, {}).get(
            "title", f"Document ID {target_doc_id}"
        )

        # Process the similar documents
        for doc_id, score in similar_docs:
            # 2. RETRIEVE METADATA AND TEXT

            # Fetch Title and URL
            title = self.bm25.doc_mapping.get(doc_id, {}).get("title", f"Document ID {doc_id}")
            url = f"https://pt.wikipedia.org/wiki/{title.replace(' ', '_')}" if title else ""

            # Fetch full text for snippet extraction (using your implemented method)
            full_text = self.bm25.get_document_text(doc_id)

            # 3. CREATE SNIPPET/PREVIEW
            # Pass an empty list for query_tokens since this is a semantic search
            snippet = self.snippet_extractor.extract_snippets(query, full_text)

            final_results.append(
                {
                    "doc_id": doc_id,
                    "semantic_score": score,
                    "title": title,
                    "snippet": snippet[0],
                    "url": url,
                }
            )

        return {"original_title": original_doc_title, "similar_documents": final_results}


def interactive_search() -> None:
    """Interactive console for the enhanced searcher."""

    logging.basicConfig(
        level=logging.INFO,
        format="%(message)s",
    )
    logger = logging.getLogger(__name__)

    print("\n" + "=" * 80)
    print("AI-ENHANCED SEARCH ENGINE")
    print(
        "BM25 + Neural Reranking + Semantic Expansion + Embedding-DBased Relevance Feedback"
    )  # Updated feature list
    print("=" * 80)

    # Initialize
    try:
        # NOTE: Using the correct class name for initialization
        searcher = EnhancedSearcher(
            index_dir="index_data",
            # Assuming these parameters are handled correctly in CoreSearcherAI.__init__
            # reranker_model="cross-encoder/mmarco-mMiniLMv2-L12-H384-v1",
            # llm_provider="groq",
        )
    except (RuntimeError, ValueError, TypeError) as e:
        logger.error("Failed to initialize searcher: %s", e)
        return

    # Show statistics
    stats = searcher.bm25.get_statistics()
    print(f"\nIndex: {int(stats['num_documents'])} docs, {int(stats['num_terms'])} terms")

    print("\nCommands:")
    print("  - Enter query to search (add '!' at end for AI answer)")
    # --- NEW COMMAND INSTRUCTION ---
    print("  - Type 'similar: [doc_id]' to find 4 similar documents")
    print("  - Type 'expand: [your query]' to expand your query using LLM")
    print("  - Type 'quit' to exit")
    print()

    try:
        while True:
            # We need to accept both the query AND the 'similar:' command here
            query = input("🔍 Search/Command: ").strip()

            if query.lower() in {"quit", "exit", "q"}:
                print("Goodbye!")
                break

            if not query:
                continue

            search_start = time.time()

            # ------------------------------------------------------------------
            # 1. NEW: Check for the SEMANTIC SEARCH command ('similar: 123')
            # ------------------------------------------------------------------
            if query.lower().startswith("similar:"):
                try:
                    # Extract the document ID
                    target_id_str = query.split(":", 1)[1].strip()
                    target_doc_id = int(target_id_str)

                    # Call the dedicated method in the searcher object
                    results = searcher.find_similar_for_user_doc(
                        target_doc_id, top_k_similar=4, query=query
                    )

                    search_time = time.time() - search_start

                    print("\n" + "*" * 80)
                    print(f"4 DOCUMENTS SIMILAR TO: {results['original_title']}")
                    print(f"Search time: {search_time:.3f} seconds")
                    print("*" * 80)

                    if not results["similar_documents"]:
                        print(f"No similar documents found for ID {target_doc_id}.")
                        continue

                    # Print the results, already sorted by highest score first
                    for i, doc in enumerate(results["similar_documents"]):
                        print(f"\n[{i+1}] TITLE: {doc['title']}")
                        print(f"      Score: {doc['semantic_score']:.6f} (Highest = Most Similar)")
                        print(f"      Preview: {doc['snippet']}")

                except ValueError:
                    logger.warning("Invalid 'similar:' format. Use: similar: [integer doc_id]")
            # ------------------------------------------------------------------
            # 2. NEW: Check for QUERY EXPANSION command ('expand: your query')
            # ------------------------------------------------------------------
            elif query.lower().startswith("expand:"):
                user_query = query.split(":", 1)[1].strip()
                if not user_query:
                    logger.warning("Please provide a query to expand after 'expand:'.")
                    continue

                expanded_query = searcher.query_expander.expand_query(user_query)
                print("\n" + "-" * 80)
                print(f"Original Query: {user_query}")
                print(f"Expanded Query: {expanded_query}")
                print("-" * 80)
                results = searcher.search(
                    query=expanded_query,  # Use the expanded query for the search
                    retrieve_k=500,
                    rerank_top_k=10,
                    generate_answer=False,
                    expand_query=False,  # Expansion already performed
                    verbose=True,
                )

                # Display results of the search
                searcher.display_results(results, show_snippets=True)
                print()

            # ------------------------------------------------------------------
            # 3. EXISTING: Handle Standard Search (BM25 -> Rerank -> RAG)
            # ------------------------------------------------------------------
            else:
                # Check if user wants AI answer
                generate_answer = query.endswith("!")
                if generate_answer:
                    query = query[:-1].strip()

                # Execute search (You'll need to check the arguments for your search method)
                results = searcher.search(  # Assuming searcher.search is the method name
                    query=query,
                    # Your existing search parameters:
                    retrieve_k=500,
                    rerank_top_k=10,
                    generate_answer=generate_answer,
                    verbose=True,
                )

                # Display results (Assuming this is a method on your searcher)
                searcher.display_results(results, show_snippets=True)
                print()

    except KeyboardInterrupt:
        print("\n\nExited by user")

    except (RuntimeError, ValueError, TypeError) as e:
        logger.exception("Error during search: %s", e)


if __name__ == "__main__":
    interactive_search()
