"""Fast BM25 searcher (on-demand index loading).

This module provides a lightweight BM25 searcher that does not load the
entire inverted index into memory. Postings are read from disk on demand.
"""

from __future__ import annotations

import json
import logging
import math
import sqlite3
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from backend.src.indexer.tokenizer import Tokenizer

logger = logging.getLogger(__name__)


class FastBM25Searcher:
    """Fast BM25 searcher which loads terms and postings on demand.

    Args:
        index_dir: Directory containing index artifacts.
        k1: BM25 k1 parameter.
        b: BM25 b parameter.
    """

    def __init__(
        self,
        index_dir: str = "index_data",
        k1: float = 1.2,
        b: float = 0.75,
    ) -> None:
        self.index_dir = Path(index_dir)
        self.k1 = float(k1)
        self.b = float(b)

        self._validate_index_files()
        self._load_term_offset_map()
        self._load_doc_mapping()
        self._load_tokenizer()

        logger.info("FastBM25Searcher initialized (on-demand index loading)")

    # ------------------------------------------------------------------
    # Initialization helpers
    # ------------------------------------------------------------------

    def _validate_index_files(self) -> None:
        required_files = [
            "final_index.json",
            "doc_map.json",
            "tokenizer_config.json",
        ]

        for file_name in required_files:
            path = self.index_dir / file_name
            if not path.exists():
                raise FileNotFoundError(f"Required index file not found: {path}")

    def _load_tokenizer(self) -> None:
        config_path = self.index_dir / "tokenizer_config.json"
        with open(config_path, encoding="utf-8") as fh:
            tokenizer_config = json.load(fh)

        self.tokenizer = Tokenizer.from_config(tokenizer_config)
        logger.info("Tokenizer loaded successfully")

    # ------------------------------------------------------------------
    # Term offset map
    # ------------------------------------------------------------------

    def _load_term_offset_map(self) -> None:
        offset_path = self.index_dir / "term_offsets.json"

        if offset_path.exists():
            start = time.time()
            with open(offset_path, encoding="utf-8") as fh:
                self.term_offsets = {k: int(v) for k, v in json.load(fh).items()}

            logger.info(
                "Loaded %d term offsets in %.2fs",
                len(self.term_offsets),
                time.time() - start,
            )
        else:
            logger.warning("term_offsets.json not found – rebuilding (slow)")
            self._build_term_offset_map()
            self._save_term_offset_map(offset_path)

    def _save_term_offset_map(self, path: Path) -> None:
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(self.term_offsets, fh)

        logger.info("Saved term offset map to %s", path)

    def _build_term_offset_map(self) -> None:
        index_path = self.index_dir / "final_index.json"
        self.term_offsets: dict[str, int] = {}

        logger.info("Building term offset map from %s", index_path)

        with open(index_path, encoding="utf-8") as fh:
            while True:
                offset = fh.tell()
                line = fh.readline()
                if not line:
                    break
                try:
                    term = json.loads(line)[0]
                    self.term_offsets[term] = offset
                except (ValueError, IndexError):
                    continue

        logger.info("Indexed %d terms", len(self.term_offsets))

    # ------------------------------------------------------------------
    # Document mapping
    # ------------------------------------------------------------------

    def _load_doc_mapping(self) -> None:
        doc_map_path = self.index_dir / "doc_map.json"

        with open(doc_map_path, encoding="utf-8") as fh:
            data = json.load(fh)

        self.doc_mapping: dict[int, dict[str, Any]] = {}
        self.doc_lengths: dict[int, int] = {}

        for doc_id_str, info in data.items():
            doc_id = int(doc_id_str)
            self.doc_mapping[doc_id] = {"title": info["title"]}
            self.doc_lengths[doc_id] = int(info["length"])

        self.num_documents = len(self.doc_mapping)
        self.avg_doc_length = (
            sum(self.doc_lengths.values()) / self.num_documents if self.num_documents > 0 else 0.0
        )

        logger.info(
            "Loaded %d documents (avg length %.1f)",
            self.num_documents,
            self.avg_doc_length,
        )

    # ------------------------------------------------------------------
    # Core search logic
    # ------------------------------------------------------------------

    def tokenize(self, text: str) -> list[str]:
        """Tokenize query using index-time tokenizer."""
        return list(self.tokenizer.tokenize(text))

    def _get_postings(self, term: str) -> list[tuple[int, list[int]]]:
        if term not in self.term_offsets:
            return []

        index_path = self.index_dir / "final_index.json"
        with open(index_path, encoding="utf-8") as fh:
            fh.seek(self.term_offsets[term])
            try:
                _, postings = json.loads(fh.readline())
                return postings
            except (ValueError, IndexError):
                return []

    def search(self, query: str, top_k: int = 20) -> list[dict[str, Any]]:
        if not query:
            return []

        tokens = self.tokenize(query)
        if not tokens:
            return []

        scores: dict[int, float] = defaultdict(float)

        for term in tokens:
            postings = self._get_postings(term)
            if not postings:
                continue

            df = len(postings)
            idf = math.log((self.num_documents - df + 0.5) / (df + 0.5) + 1.0)

            for doc_id, positions in postings:
                tf = len(positions)
                doc_len = self.doc_lengths.get(doc_id, self.avg_doc_length or 1.0)

                numerator = tf * (self.k1 + 1.0)
                denominator = tf + self.k1 * (
                    1.0 - self.b + self.b * (doc_len / (self.avg_doc_length or 1.0))
                )

                scores[doc_id] += idf * (numerator / denominator)

        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_k]

        results: list[dict[str, Any]] = []
        for doc_id, score in ranked:
            title = self.doc_mapping.get(doc_id, {}).get("title", "")
            results.append(
                {
                    "doc_id": doc_id,
                    "title": title,
                    "score": score,
                    "text": self.get_document_text(doc_id),
                    "url": f"https://pt.wikipedia.org/wiki/{title.replace(' ', '_')}",
                }
            )

        return results

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def get_document_text(self, doc_id: int) -> str | None:
        """Fetch full document text from SQLite forward index."""
        db_path = self.index_dir / "forward_index.db"
        if not db_path.exists():
            logger.debug("Forward index DB not found: %s", db_path)
            return None

        conn = sqlite3.connect(db_path)
        try:
            cur = conn.cursor()
            cur.execute("SELECT text FROM documents WHERE doc_id = ?", (doc_id,))
            row = cur.fetchone()
            return row[0] if row else None
        finally:
            conn.close()

    def get_statistics(self) -> dict[str, float]:
        """Return index statistics."""
        return {
            "num_documents": float(self.num_documents),
            "num_terms": float(len(self.term_offsets)),
            "avg_doc_length": float(self.avg_doc_length),
            "k1": self.k1,
            "b": self.b,
        }
