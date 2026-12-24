"""Portuguese tokenizer utility.

This module provides a flexible Tokenizer for Portuguese text. It supports:
- optional stemming (Snowball)
- stopword filtering (NLTK)
- number/date handling
- filtering for repetitive or low-diversity tokens
"""

import re

from nltk.corpus import stopwords
from nltk.stem.snowball import SnowballStemmer
from nltk.tokenize import RegexpTokenizer


class Tokenizer:
    """Tokenizer for Portuguese with flexible configuration.

    Args:
        min_len (int): Minimum token length to keep.
        use_stem (bool): Apply Snowball stemming when True.
        use_stopwords (bool): Filter NLTK Portuguese stopwords.
        remove_numbers (bool): Remove numeric-only tokens (unless dates).
        remove_alphanumerics (bool): Remove tokens that mix letters and digits.
        use_dates (bool): Treat valid dates/years as valid tokens.
        filter_repetitive (bool): Filter tokens that are overly repetitive.
        custom_stopwords (iterable[str] | None): Extra stopwords to add.
    """

    def __init__(
        self,
        min_len: int = 2,
        use_stem: bool = True,
        use_stopwords: bool = True,
        remove_numbers: bool = True,
        remove_alphanumerics: bool = True,
        use_dates: bool = True,
        filter_repetitive: bool = True,
        custom_stopwords=None,
    ):
        self.tokenizer = RegexpTokenizer(r"[A-Za-zÀ-ÿ0-9]+(?:[/\-][A-Za-zÀ-ÿ0-9]+)*")

        # Configuration flags
        self.min_len = min_len
        self.use_stem = use_stem
        self.use_stopwords = use_stopwords
        self.remove_numbers = remove_numbers
        self.remove_alphanumerics = remove_alphanumerics
        self.use_dates = use_dates
        self.filter_repetitive = filter_repetitive

        # Stopwords: use NLTK's Portuguese list (NLTK data must be installed).
        base_stopwords = set(stopwords.words("portuguese")) if use_stopwords else set()
        if custom_stopwords:
            base_stopwords |= set(custom_stopwords)
        self.stop_words = base_stopwords

        # Stemmer
        self.stemmer = SnowballStemmer("portuguese") if use_stem else None

        # Regex definitions
        self.num_re = re.compile(r"^\d+$")  # numeric-only tokens
        self.year_re = re.compile(r"^(1[0-9]{3}|20[0-9]{2})$")  # 1000-2099
        self.date_re = re.compile(
            r"^(?:0?[1-9]|[12]\d|3[01])([/\-])(0?[1-9]|1[0-2])\1(1|2)\d{3}$"
        )  # dd/mm/yyyy or dd-mm-yyyy
        self.word_re = re.compile(r"^[a-zA-ZÀ-ÿ]+$")  # alphabetic words
        self.alnum_re = re.compile(
            r"^(?=.*[a-zA-ZÀ-ÿ])(?=.*\d)[A-Za-zÀ-ÿ0-9]+$"
        )  # mixes letters & digits
        self.repetitive_re = re.compile(r"^([a-z])\1{2,}$")  # e.g., "aaaaaa"

    def is_valid_token(self, token: str) -> bool:
        """Determine whether a token should be kept.

        Returns True for valid tokens, False to filter them out.
        """
        # Accept valid years and dates (when enabled)
        if self.use_dates and (self.year_re.match(token) or self.date_re.match(token)):
            return True

        # Keep pure alphabetic words (with extra repetitive checks)
        if self.word_re.match(token):
            if self.filter_repetitive:
                unique_chars = set(token)
                if len(unique_chars) <= 3 and len(token) > 8:
                    return False
                if self.repetitive_re.match(token):
                    return False
            return True

        # Optionally remove alphanumeric mixes like "a400m"
        if self.remove_alphanumerics and self.alnum_re.match(token):
            return False

        return False

    def tokenize(self, text: str):
        """Yield cleaned tokens from `text` according to configuration.

        Tokens are lowercased, filtered, optionally stemmed, and yielded one by one.
        """
        if not text:
            return

        text = text.lower()

        for t in self.tokenizer.tokenize(text):
            # Minimum length enforcement
            if len(t) < self.min_len:
                continue

            # Stopword filtering
            if t in self.stop_words:
                continue

            # Numeric-only tokens: allow valid year/date when requested
            if (
                self.remove_numbers
                and self.num_re.match(t)
                and not (self.use_dates and (self.year_re.match(t) or self.date_re.match(t)))
            ):
                continue

            # Remove tokens that start with digits (except valid dates/years)
            if (
                self.remove_numbers
                and re.match(r"^\d", t)
                and not (self.use_dates and (self.year_re.match(t) or self.date_re.match(t)))
            ):
                continue

            # Validate token shape
            if not self.is_valid_token(t):
                continue

            # Skip tokens with too many separators
            if t.count("-") + t.count("/") > 2:
                continue

            # Apply stemming if enabled
            if self.stemmer:
                t = self.stemmer.stem(t)

            yield t

    def get_config(self) -> dict:
        """Return a configuration dictionary for saving tokenizer settings."""
        return {
            "min_len": self.min_len,
            "use_stem": self.use_stem,
            "use_stopwords": self.use_stopwords,
            "remove_numbers": self.remove_numbers,
            "remove_alphanumerics": self.remove_alphanumerics,
            "use_dates": self.use_dates,
            "filter_repetitive": self.filter_repetitive,
            "custom_stopwords": list(self.stop_words) if self.stop_words else None,
        }

    @classmethod
    def from_config(cls, config: dict):
        """Recreate a Tokenizer from a saved configuration dictionary."""
        return cls(
            min_len=config.get("min_len", 2),
            use_stem=config.get("use_stem", True),
            use_stopwords=config.get("use_stopwords", True),
            remove_numbers=config.get("remove_numbers", True),
            remove_alphanumerics=config.get("remove_alphanumerics", True),
            use_dates=config.get("use_dates", True),
            filter_repetitive=config.get("filter_repetitive", True),
            custom_stopwords=config.get("custom_stopwords"),
        )
