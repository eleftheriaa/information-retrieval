# =========================================================================
# File: optional/embedding_searcher.py
# Implements the semantic search ("More Like This") feature.
# =========================================================================

import json
import logging
from pathlib import Path

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

logger = logging.getLogger(__name__)


class EmbeddingSearcher:
    """Performs semantic search (More Like This) using pre-computed document embeddings
    and the explicit ID-to-Index JSON map.
    """  # noqa: D205

    def __init__(self, index_dir: str = "index_data"):
        """Loads the embedding array (.npy) and the doc_id to array index map (.json)."""
        self.embeddings: np.ndarray = None
        self.id_to_index_map: dict[int, int] = {}

        try:
            # 1. Load the large 2D vector array (M x 384)
            embedding_path = Path(index_dir) / "document_embeddings.npy"
            self.embeddings = np.load(embedding_path)

            # 2. Load the explicit ID-to-Index map
            map_path = Path(index_dir) / "doc_id_to_embedding_index.json"

            with open(map_path, encoding="utf-8") as f:
                # Keys are strings in JSON, convert them back to integers
                raw_map: dict[str, int] = json.load(f)
                self.id_to_index_map = {int(k): v for k, v in raw_map.items()}

            logger.info(
                "Loaded embedding index with %d documents from %s",
                self.embeddings.shape[0],
                len(self.id_to_index_map),
            )

        except FileNotFoundError:
            logger.error("Embedding files not found in %s. Semantic search disabled.", index_dir)
        except (RuntimeError, ValueError, TypeError) as e:
            logger.error("Failed to load embedding index: %s", e)
            self.embeddings = None
            self.id_to_index_map = {}

    def more_like_this(self, target_doc_id: int, top_k: int = 10) -> list[tuple[int, float]]:
        """Performs the Vector Search (k-NN) to find semantically similar documents.

        NOTE: This function uses the id_to_index_map, NOT the obsolete start_id.
        """
        if self.embeddings is None:
            return []

        # 1. QUERY/FEEDBACK: Get the target document's embedding vector
        target_index = self.id_to_index_map.get(target_doc_id)

        if target_index is None:
            logger.warning("Target Doc ID %s not found in the index map.", target_doc_id)
            return []

        # Get the target vector and reshape it for comparison
        target_vector = self.embeddings[target_index].reshape(1, -1)

        # 2. VECTOR SEARCH: Calculate Cosine Similarity between target and all embeddings
        similarity_scores = cosine_similarity(target_vector, self.embeddings)[0]

        # 3. FINAL RESULTS (Ranking)
        ranked_indices = np.argsort(similarity_scores)[::-1]

        results: list[tuple[int, float]] = []
        count = 0

        # Invert the map for final result lookup (Index -> Doc ID)
        index_to_id_map = {v: k for k, v in self.id_to_index_map.items()}

        for index in ranked_indices:
            doc_id = index_to_id_map.get(index)
            score = similarity_scores[index]

            if doc_id is None:
                continue

            # Skip the query document itself
            if doc_id == target_doc_id:
                continue

            results.append((doc_id, score))
            count += 1

            if count >= top_k:
                break

        logger.info("Found %d similar documents for ID %s.", len(results), target_doc_id)
        return results
