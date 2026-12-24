"""Semantic snippet extraction using a neural cross-encoder.

This module provides the SnippetExtractor class, which leverages the same
Cross-Encoder model used by the NeuralReranker to identify and extract the
most semantically relevant paragraphs (snippets) from a document given a
user query.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from sentence_transformers import CrossEncoder

# TYPE_CHECKING is used to avoid circular dependency issues during runtime
if TYPE_CHECKING:
    from backend.src.searcher.neural_reranker import NeuralReranker


logger = logging.getLogger(__name__)


class SnippetExtractor:
    """Uses the Neural Reranker's Cross-Encoder model to find and extract
    the most semantically relevant paragraphs (snippets) from documents based on
    a user query.

    This class manages the logic for segmenting documents and scoring those segments
    against the user query using a high-quality cross-encoder model.
    """  # noqa: D205

    def __init__(self, reranker_instance: "NeuralReranker") -> None:
        """Initializes the extractor by taking the active NeuralReranker instance.

        Args:
            reranker_instance: An initialized instance of the NeuralReranker class.
        """
        self.reranker = reranker_instance
        self.model: CrossEncoder | None = self.reranker.model
        self.device = self.reranker.device
        self.batch_size = self.reranker.predict_batch_size

        if self.model is None:
            logger.warning(
                "SnippetExtractor is active but the neural model failed to load, variable disabled."
            )

    def _split_text_into_snippets(self, text: str) -> list[str]:
        """Splits a large block of text into meaningful, manageable snippets.

        Splitting by double newline (paragraph break) is generally robust for web content.

        Args:
            text: The full text of the document.

        Returns:
            List of clean, non-empty text snippets (paragraphs).
        """
        # Basic paragraph splitting
        snippets = [s.strip() for s in text.split("\n\n")]

        # Filter out very short or empty strings
        return [s for s in snippets if len(s) > 50]

    def _score_snippets(self, query: str, snippets: list[str]) -> list[tuple[str, float]]:
        """Scores the query against each snippet using the Cross-Encoder.

        Args:
            query: The user query.
            snippets: List of text snippets (paragraphs).

        Returns:
            List of (snippet_text, score) tuples, sorted by score descending.
        """
        if self.model is None or not snippets:
            return []

        # Prepare pairs for prediction: [[query, snippet 1], [query, snippet 2], ...]
        pairs = [[query, snippet] for snippet in snippets]

        try:
            logger.debug("Scoring %d snippets for query: %s", len(snippets), query)

            # Use the model's predict method (same as reranking)
            scores = self.model.predict(
                pairs,
                batch_size=self.batch_size,
                show_progress_bar=False,
            )

            # Combine snippets and scores, and sort them
            scored_snippets = list(zip(snippets, scores))

            # Sort by score (descending)
            scored_snippets.sort(key=lambda x: x[1], reverse=True)

            return scored_snippets

        except (RuntimeError, ValueError, TypeError) as exc:
            logger.error("Failed to score snippets using Cross-Encoder: %s", exc)
            return []

    def extract_snippets(self, query: str, document_text: str, top_n: int = 2) -> list[str]:
        """Main method to split, score, and extract the top N snippets from a document.

        Args:
            query: The user query.
            document_text: The full text of the document.
            top_n: The number of best snippets to return.

        Returns:
            List of the top N most relevant text snippets.
        """
        if self.model is None:
            return []

        # 1. Split the text
        snippets = self._split_text_into_snippets(document_text)

        if not snippets:
            return []

        # 2. Score the snippets
        scored_snippets = self._score_snippets(query, snippets)

        if not scored_snippets:
            return []

        # 3. Return the text of the top N snippets

        top_snippets = [snippet for snippet, score in scored_snippets[:top_n]]
        return top_snippets
