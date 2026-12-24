"""Neural reranker using a cross-encoder.

Improvements:
- device selection (cpu/cuda)
- batch_size for model.predict
- robust error handling (falls back to BM25 order on failure)
- preserves bm25_score and original rank
- lint/ruff/pylint-friendly types and style
"""

from __future__ import annotations

import logging
from typing import Any

import torch
from sentence_transformers import CrossEncoder

logger = logging.getLogger(__name__)


class NeuralReranker:
    """Neural reranker using a cross-encoder.

    The reranker scores (query, document) pairs with a cross-encoder and
    returns the top-k documents ordered by neural score. If the model is not
    available or prediction fails, it falls back to BM25 ordering.

    Args:
        model_name: HuggingFace model id for CrossEncoder.
        max_length: Maximum token length (handled by CrossEncoder).
        device: "cpu", "cuda" or None (auto-detect).
        predict_batch_size: Batch size for model.predict().
    """

    def __init__(
        self,
        model_name: str = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1",
        max_length: int = 512,
        device: str | None = None,
        predict_batch_size: int = 32,
    ) -> None:
        self.model_name = model_name
        self.max_length = max_length
        self.predict_batch_size = predict_batch_size

        if device is None:
            try:
                self.device = "cuda" if torch.cuda.is_available() else "cpu"
            except (RuntimeError, ValueError, TypeError):
                self.device = "cpu"
        else:
            self.device = device

        logger.info(
            "Loading cross-encoder %s (device=%s, max_len=%s)",
            model_name,
            self.device,
            max_length,
        )
        self.model: CrossEncoder | None
        try:
            self.model = CrossEncoder(model_name, max_length=max_length, device=self.device)
            logger.info("Cross-encoder loaded successfully")
        except (
            RuntimeError,
            ValueError,
            TypeError,
        ) as exc:  # pragma: no cover - model load may fail in CI
            logger.exception("Failed to load cross-encoder model: %s", exc)
            self.model = None

    def rerank(
        self,
        query: str,
        documents: list[dict[str, Any]],
        top_k: int = 10,
        text_key: str = "text",
    ) -> list[dict[str, Any]]:
        """Rerank documents using the cross-encoder.

        Parameters
        ----------
        query:
            User query string.
        documents:
            List of document dicts. Expected keys: text_key (or title) and optionally 'score'.
        top_k:
            Number of top documents to return after reranking.
        text_key:
            Key to extract document text from each dict.

        Returns
        -------
        List[Dict[str, Any]]
            Reranked documents (top_k). Each returned dict will have 'neural_score'
            and 'bm25_score' (if available).
        """
        if not documents:
            return []

        for i, doc in enumerate(documents):
            doc.setdefault("original_rank", i)
            doc.setdefault("bm25_score", doc.get("score", 0.0))

        if not query or not query.strip():
            logger.warning("Empty query passed to reranker; returning BM25 order")
            sorted_by_bm25 = sorted(documents, key=lambda x: x["bm25_score"], reverse=True)
            return sorted_by_bm25[:top_k]

        if self.model is None:
            logger.warning("No neural model available — returning BM25 top results")
            sorted_by_bm25 = sorted(documents, key=lambda x: x["bm25_score"], reverse=True)
            return sorted_by_bm25[:top_k]

        pairs: list[list[str]] = []
        valid_docs: list[dict[str, Any]] = []
        for doc in documents:
            text = doc.get(text_key) or doc.get("title") or ""
            if not text:
                logger.debug("Document missing text/title, skipping doc_id=%s", doc.get("doc_id"))
                continue
            # CrossEncoder handles tokenization/truncation via max_length
            pairs.append([query, text])
            valid_docs.append(doc)

        if not pairs:
            return []

        try:
            logger.debug(
                "Predicting neural scores for %d pairs (batch_size=%d)",
                len(pairs),
                self.predict_batch_size,
            )
            neural_scores = self.model.predict(
                pairs, batch_size=self.predict_batch_size, show_progress_bar=False
            )
        except (RuntimeError, ValueError, TypeError) as exc:
            logger.exception("Neural prediction failed (%s). Falling back to BM25.", exc)
            sorted_by_bm25 = sorted(documents, key=lambda x: x["bm25_score"], reverse=True)
            return sorted_by_bm25[:top_k]

        for doc, score in zip(valid_docs, neural_scores):
            doc["neural_score"] = float(score)

        if len(valid_docs) < len(documents):
            logger.debug("Skipped %d docs without text", len(documents) - len(valid_docs))

        reranked = sorted(
            valid_docs,
            key=lambda x: (x.get("neural_score", float("-inf")), x.get("bm25_score", 0.0)),
            reverse=True,
        )

        logger.info("Reranked: returning top %d of %d", min(top_k, len(reranked)), len(reranked))
        return reranked[:top_k]
