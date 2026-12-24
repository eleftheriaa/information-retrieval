"""Relevance feedback utilities.

This module builds a pseudo-query from a document using the forward
index (forward_index.jsonl) and can ask a BM25 searcher for similar
documents based on that pseudo-query.
"""

from __future__ import annotations

import json
import logging
from collections import Counter
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


class RelevanceFeedback:
    """Build pseudo-queries from forward index entries.

    The forward_index.jsonl file is expected to contain one JSON line per
    document in the format:
        [doc_id, {term: [pos, ...], ...}]
    """

    def __init__(self, index_dir: str = "index_data", top_terms: int = 20) -> None:
        """Initialize RelevanceFeedback.

        Args:
            index_dir: Directory containing forward_index.jsonl.
            top_terms: Default number of terms to include in pseudo-queries.
        """
        self.index_dir = Path(index_dir)
        self.forward_path = self.index_dir / "forward_index.jsonl"
        self.top_terms = int(top_terms)
        self._cache: dict[int, Counter] = {}
        self._offsets: dict[int, int] = {}

        if not self.forward_path.exists():
            raise FileNotFoundError(f"Forward index not found: {self.forward_path!s}")

        # Build doc_id -> offset map for fast random access
        try:
            with open(self.forward_path, encoding="utf-8") as fh:
                pos = 0
                while True:
                    line = fh.readline()
                    if not line:
                        break
                    try:
                        doc_id = json.loads(line)[0]
                        self._offsets[int(doc_id)] = pos
                    except (ValueError, IndexError, TypeError) as exc:
                        # Skip malformed lines but continue scanning
                        logger.debug(
                            "Skipping malformed forward_index line at pos %d: %s", pos, exc
                        )
                    pos = fh.tell()
        except OSError as exc:
            logger.exception("Failed to read forward index: %s", exc)
            raise

    def _get_doc_counter(self, doc_id: int) -> Counter:
        """Return a Counter(term -> frequency) for the given doc_id.

        Uses an in-memory cache and random-access via stored offsets.
        """
        doc_id = int(doc_id)
        if doc_id in self._cache:
            return self._cache[doc_id]

        term_positions = {}
        try:
            with open(self.forward_path, encoding="utf-8") as fh:
                off = self._offsets.get(doc_id)
                if off is not None:
                    fh.seek(off)
                    line = fh.readline()
                    if not line:
                        return Counter()
                    try:
                        did, term_positions = json.loads(line)
                    except (ValueError, IndexError, TypeError):
                        # Fallback to scanning if the line was malformed
                        off = None

                if off is None:
                    # No offset or malformed line — scan file
                    fh.seek(0)
                    for line in fh:
                        try:
                            did2, term_positions = json.loads(line)
                        except (ValueError, IndexError, TypeError):
                            continue
                        if int(did2) == doc_id:
                            break
                    else:
                        return Counter()
        except OSError as exc:
            logger.exception("Failed to access forward index when reading doc %s: %s", doc_id, exc)
            return Counter()

        # term_positions is {term: [pos, ...], ...}
        cnt = Counter({t: len(poss) for t, poss in term_positions.items()})
        self._cache[doc_id] = cnt
        return cnt

    def build_pseudo_query(self, doc_id: int, num_terms: Optional[int] = None) -> str:
        """Build a pseudo-query string from the top terms of a document.

        Args:
            doc_id: Document identifier.
            num_terms: Number of top terms to include (defaults to top_terms).

        Returns:
            Space-separated pseudo-query string (may be empty).
        """
        num_terms = int(num_terms) if num_terms is not None else self.top_terms
        cnt = self._get_doc_counter(doc_id)
        if not cnt:
            return ""
        terms: list[str] = [t for t, _ in cnt.most_common(num_terms)]
        return " ".join(terms)

    def find_similar(
        self, searcher, doc_id: int, top_k: int = 10, num_terms: Optional[int] = None
    ) -> list[dict]:
        """Find documents similar to `doc_id` using a pseudo-query.

        Args:
            searcher: An object exposing `search(query, top_k=...) -> List[dict]`.
            doc_id: Document id to expand from.
            top_k: Number of similar documents to return.
            num_terms: Number of top terms to use in pseudo-query.

        Returns:
            List of search results (dictionaries). The original doc_id is
            excluded from results.
        """
        pseudo = self.build_pseudo_query(doc_id, num_terms)
        if not pseudo:
            return []

        # Ask the provided searcher for results; expect dicts with 'doc_id'.
        try:
            res = searcher.search(pseudo, top_k=top_k + 1)
        except (RuntimeError, ValueError, TypeError) as exc:
            logger.exception("Searcher failed on pseudo-query: %s", exc)
            return []

        # Exclude the original document, preserve ordering, and limit to top_k
        filtered: list[dict] = [r for r in res if int(r.get("doc_id", -1)) != int(doc_id)]
        return filtered[:top_k]
