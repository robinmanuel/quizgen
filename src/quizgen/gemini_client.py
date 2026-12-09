"""Google Gemini client wrapper for structured text generation and embeddings."""

from __future__ import annotations

import json
from typing import Any, Protocol, TypeVar

from google import genai
from google.genai import types
from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)


class LLMClient(Protocol):
    """Protocol implemented by GeminiClient and test doubles."""

    def generate_json(
        self,
        prompt: str,
        response_schema: type[T],
        system_instruction: str | None = None,
    ) -> T:
        ...

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        ...


class GeminiClient:
    """Thin wrapper around the google-genai SDK."""

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-2.5-flash",
        embedding_model: str = "gemini-embedding-001",
    ) -> None:
        if not api_key or not api_key.strip():
            raise ValueError(
                "GEMINI_API_KEY is required. Set it in .env or enter it in the sidebar."
            )
        self.model = model
        self.embedding_model = embedding_model
        self._client = genai.Client(api_key=api_key.strip())

    def generate_json(
        self,
        prompt: str,
        response_schema: type[T],
        system_instruction: str | None = None,
    ) -> T:
        """Generate structured JSON matching a Pydantic schema."""
        config_kwargs: dict[str, Any] = {
            "response_mime_type": "application/json",
            "response_schema": response_schema,
            "temperature": 0.3,
        }
        if system_instruction:
            config_kwargs["system_instruction"] = system_instruction

        response = self._client.models.generate_content(
            model=self.model,
            contents=prompt,
            config=types.GenerateContentConfig(**config_kwargs),
        )
        raw_text = response.text or "{}"
        data = json.loads(raw_text)
        return response_schema.model_validate(data)

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Generate dense vector embeddings for a list of strings."""
        if not texts:
            return []
        result = self._client.models.embed_content(
            model=self.embedding_model,
            contents=texts,
        )
        embeddings = getattr(result, "embeddings", None) or []
        return [list(emb.values) for emb in embeddings]

