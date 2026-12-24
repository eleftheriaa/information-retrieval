# =========================================================================
# File: optional/query_expander.py
# Purpose: Handles query expansion via LLM (Groq) using HTTP requests.
# =========================================================================

import json
import logging
from typing import Any

import requests

logger = logging.getLogger(__name__)


class LLMQueryExpander:
    """Handles query expansion using a Large Language Model (LLM) configured for
    the Groq API. Expands a user query into relevant synonyms and concepts.
    """  # noqa: D205

    def __init__(self, llm_config: Any):
        """Initializes the expander using configuration parameters.

        Args:
            llm_config: An object containing api_provider, api_key, api_url, and model.
        """
        self.llm_config = llm_config
        self.api_key: str | None = None
        self.api_url: str | None = None
        self.model: str | None = None
        self.is_ready: bool = False
        self._initialize_client()

    def _initialize_client(self):
        """Sets up the connection parameters from the provided configuration."""

        if self.llm_config.api_provider == "groq":
            self.api_key = self.llm_config.api_key
            self.api_url = self.llm_config.api_url
            self.model = self.llm_config.model

            if self.api_key and self.api_url and self.model:
                self.is_ready = True
                logger.info("LLMQueryExpander initialized for Groq (Model: %s)", self.model)
            else:
                logger.error(
                    "Groq API key, URL, or model is missing in configuration.\
                     Query expansion disabled."
                )
        else:
            logger.warning(
                "Unsupported LLM provider: %s. Query expansion disabled.",
                self.llm_config.api_provider,
            )

    def _get_llm_response(self, prompt_content: str) -> str:
        """Sends the content to the Groq Chat Completions endpoint via HTTP request."""
        if not self.is_ready:
            return ""

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        # System prompt instructs the LLM on its role for reliable keyword generation
        system_prompt = (
            "You are an expert search term generator. Given a user query, "
            "generate 5-7 highly relevant synonyms and technical concepts,"
            "and related concepts IN PORTUGUESE, separated by commas. "
            "DO NOT include the original query, or any explanations, headings, or numbering. "
            "Respond only with the comma-separated list of terms."
        )

        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},  # System prompt
                {"role": "user", "content": prompt_content},  # User query
            ],
            "temperature": 0.0,  # Use low temperature for deterministic keyword generation
            "max_tokens": 100,  # Limit response length
        }

        try:
            # Send the request to the Groq API endpoint
            response = requests.post(
                self.api_url, headers=headers, data=json.dumps(payload), timeout=15
            )
            response.raise_for_status()  # Raise HTTPError for bad status codes

            data = response.json()

            # Extract the content from the standard OpenAI-compatible response structure
            if data and "choices" in data and data["choices"]:
                return data["choices"][0]["message"][
                    "content"
                ].strip()  # Return the generated terms

            return ""

        except requests.exceptions.RequestException as e:
            logger.error("LLM API request failed: %s", e)
            return ""
        except json.JSONDecodeError:
            logger.error("Failed to decode JSON response from LLM API.")
            return ""

    def expand_query(self, query: str) -> str:
        """Uses the LLM to generate semantic keywords to augment the user's query.

        Args:
            query: The original user query.

        Returns:
            The expanded query (original + new terms) or just the original query on failure.
        """
        if not self.is_ready:
            return query

        logger.info("Attempting to expand query: '%s'", query)

        # Get LLM response (e.g., "affordable, budget, inexpensive, notebook")
        #  all comma-separated terms
        llm_response = self._get_llm_response(query)

        if not llm_response:
            logger.warning(
                "LLM response was empty or API call failed.\
                 Running with original query."
            )
            return query

        # Clean and filter the expanded terms
        try:
            expanded_terms = [
                term.strip().lower()
                for term in llm_response.split(",")
                if len(term.strip()) > 2 and term.strip().lower() != query.lower()
            ]

            if not expanded_terms:
                logger.info("LLM returned no usable expansion terms.")
                return query

            # Combine the original query with the generated terms
            expanded_query = query + " " + " ".join(expanded_terms)
            logger.info("Expanded query: '%s'", expanded_query)
            return expanded_query

        except (RuntimeError, ValueError, TypeError) as e:
            logger.error("Error processing LLM response:'%s'", e)
            return query  # Fallback to original query
