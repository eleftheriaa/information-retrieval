"""CLI entrypoint for the indexing engine.

This module configures logging and memory monitoring, then runs the
IndexBuilder to create forward and inverted indexes from the corpus.
"""

import logging
import sys
from typing import Final

from backend.core.limit_memory import start_memory_monitor
from backend.core.logging import setup_logging
from backend.src.indexer.indexer import IndexBuilder

# Module-level logger
logger = logging.getLogger(__name__)


def main() -> int:
    """Configure logging, start memory monitor, and build the index.

    Returns:
        int: exit code (0 on success, non-zero on error).
    """
    # Configure logging early so subsequent calls are logged correctly.
    setup_logging(level=logging.INFO)
    logger.info("Starting the Indexer Engine")

    # Start memory monitor (non-blocking)
    start_memory_monitor(show_memory_updates=True)
    logger.info("Memory monitor started (2GB limit)")

    corpus_path: Final[str] = r"/Users/nihalfateen/Downloads/ptwiki-articles-with-redirects.arrow"

    builder = IndexBuilder(corpus_path=corpus_path, output_dir="index_data")

    try:
        # Build index with minimum term frequency of 3
        builder.build_index(min_term_freq=3)
    except (IOError, ValueError) as e:  # Catch specific exceptions
        logger.exception("Indexing failed due to an error: %s", e)
        return 1

    logger.info("Indexing process finished successfully")
    return 0


if __name__ == "__main__":
    sys.exit(main())
