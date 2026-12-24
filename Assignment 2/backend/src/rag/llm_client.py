# src/rag/llm_client.py
"""RAG (Retrieval-Augmented Generation) Answer Generator.

Generates natural language answers based on retrieved documents using LLMs.
Supports both Groq and Gemini APIs.
"""

from __future__ import annotations

import logging
import os

import requests

logger = logging.getLogger(__name__)


class RAGGenerator:
    """Generates answers using retrieved documents and an LLM.

    Implements the RAG pattern: retrieve relevant documents first,
    then use them as context for generating a natural language answer.
    """

    def __init__(
        self,
        api_provider: str = "groq",
        model: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 500,
    ) -> None:
        self.api_provider = api_provider.lower()
        self.temperature = temperature
        self.max_tokens = max_tokens

        if self.api_provider == "groq":
            self.api_key = os.getenv("GROQ_API_KEY")
            self.api_url = "https://api.groq.com/openai/v1/chat/completions"
            self.model = model or "llama-3.3-70b-versatile"

        elif self.api_provider == "gemini":
            self.api_key = os.getenv("GEMINI_API_KEY")
            self.api_url = (
                "https://generativelanguage.googleapis.com/v1beta/models/"
                "gemini-pro:generateContent"
            )
            self.model = model or "gemini-pro"

        else:
            raise ValueError("Unsupported API provider: %s" % api_provider)

        if not self.api_key:
            raise ValueError(
                f"API key not found. Please set {self.api_provider.upper()}_API_KEY "
                "environment variable."
            )

        logger.info(
            "RAG Generator initialized with %s (%s)",
            self.api_provider,
            self.model,
        )

    # ------------------------------------------------------------------
    # PROMPT BUILDERS
    # ------------------------------------------------------------------

    def create_prompt(
        self,
        query: str,
        documents: list[dict],
        max_context_chars: int = 2000,
        num_docs: int = 1,
    ) -> str:
        """Strict RAG prompt: answer ONLY from documents."""

        top_docs = documents[:num_docs]
        context_parts: list[str] = []
        total_chars = 0

        for i, doc in enumerate(top_docs, start=1):
            title = doc.get("title", f"Documento {i}")
            text = doc.get("text", "")

            remaining = max_context_chars - total_chars
            if remaining <= 100:
                break

            doc_text = text[: max(0, remaining - len(title) - 20)]
            context_parts.append(f"[Documento {i}: {title}]\n{doc_text}")
            total_chars += len(context_parts[-1])

        context = "\n\n".join(context_parts)

        return f"""Com base nos documentos fornecidos,
responda à pergunta do utilizador de forma clara e precisa.

Se a resposta não estiver presente nos documentos,
diga "Não tenho informação suficiente para responder a esta pergunta."

Documentos:
{context}

Pergunta: {query}

Resposta:"""

    def create_prompt_allow_fallback(
        self,
        query: str,
        documents: list[dict],
        max_context_chars: int = 2000,
        num_docs: int = 1,
    ) -> str:
        """RAG prompt with fallback to model knowledge if docs are insufficient."""

        context_parts: list[str] = []
        total_chars = 0

        if documents:
            top_doc = documents[0]
            title = top_doc.get(
                "title",
                "Primeiro documento mais relevante com base na busca neural",
            )
            text = top_doc.get("text", "")

            remaining = max_context_chars - total_chars
            if remaining >= 100:
                doc_text = text[: max(0, remaining - len(title) - 20)]
                context_parts.append(f"[Documento: {title}]\n{doc_text}")
                total_chars += len(context_parts[-1])

        context = "\n\n".join(context_parts)

        return f"""Com base nos documentos fornecidos,
responda à pergunta do utilizador de forma clara e precisa.

Se a resposta estiver claramente presente nos documentos, use-os e cite-os.
Se NÃO estiver presente, você PODE responder usando seu conhecimento geral,
mas DEVE informar que a resposta não foi encontrada nos documentos
e indicar que é um complemento do modelo.

Documentos:
{context}

Pergunta: {query}

Resposta:"""

    # ------------------------------------------------------------------
    # ANSWER GENERATION
    # ------------------------------------------------------------------

    def generate_answer(
        self,
        query: str,
        documents: list[dict],
        max_context_chars: int = 2000,
        num_docs: int = 1,
        allow_fallback: bool = False,
    ) -> str:
        """Generate a natural language answer using RAG."""

        if not documents:
            if not allow_fallback:
                return (
                    "Não foram encontrados documentos relevantes para responder " "a esta pergunta."
                )

            prompt = self.create_prompt_allow_fallback(
                query,
                [],
                max_context_chars,
                num_docs,
            )

            return self._safe_call_llm(prompt)

        prompt_fn = self.create_prompt_allow_fallback if allow_fallback else self.create_prompt

        prompt = prompt_fn(query, documents, max_context_chars, num_docs)

        logger.debug("Prompt length: %d characters", len(prompt))

        return self._safe_call_llm(prompt)

    # ------------------------------------------------------------------
    # LLM CALLS
    # ------------------------------------------------------------------

    def _safe_call_llm(self, prompt: str) -> str:
        try:
            if self.api_provider == "groq":
                return self._call_groq(prompt)

            if self.api_provider == "gemini":
                return self._call_gemini(prompt)

            raise ValueError("Unknown provider")

        except requests.exceptions.RequestException as exc:
            logger.error("API request failed: %s", exc)
            return f"Erro ao gerar resposta: {exc}"

        except (RuntimeError, ValueError, TypeError) as exc:  # noqa: BLE001
            logger.error("Unexpected error in answer generation: %s", exc)
            return f"Erro inesperado: {exc}"

    def _call_groq(self, prompt: str) -> str:
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        data = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }

        response = requests.post(
            self.api_url,
            headers=headers,
            json=data,
            timeout=30,
        )
        response.raise_for_status()

        result = response.json()
        return result["choices"][0]["message"]["content"]

    def _call_gemini(self, prompt: str) -> str:
        url = f"{self.api_url}?key={self.api_key}"

        data = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature": self.temperature,
                "maxOutputTokens": self.max_tokens,
            },
        }

        response = requests.post(url, json=data, timeout=30)
        response.raise_for_status()

        result = response.json()
        return result["candidates"][0]["content"]["parts"][0]["text"]
