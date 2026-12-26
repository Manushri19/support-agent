"""LiteLLM-compatible configurable embedding provider adapter."""

from __future__ import annotations

import os
from typing import Any

from support_platform.core.ports.knowledge import EmbeddingModelInfo
from support_platform.shared.errors import (
    DomainValidationError,
    ExternalTransientError,
    RateLimitExceededError,
)


class LiteLLMEmbeddingProvider:
    """Generates embeddings using LiteLLM (`aembedding`) with dimension & model tracking."""

    def __init__(
        self,
        *,
        model: str,
        dimensions: int,
        version: str = "v1",
        api_base: str | None = None,
        api_key: str | None = None,
        timeout_seconds: int = 30,
        batch_size: int = 32,
    ) -> None:
        self._model_info = EmbeddingModelInfo(
            model_name=model,
            dimension=dimensions,
            version=version,
        )
        self._api_base = api_base or None
        self._api_key = api_key or None
        self._timeout_seconds = timeout_seconds
        self._batch_size = batch_size

    @property
    def dimensions(self) -> int:
        return self._model_info.dimension

    @property
    def model_info(self) -> EmbeddingModelInfo:
        return self._model_info

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
        import litellm

        vectors: list[list[float]] = []
        for start in range(0, len(texts), self._batch_size):
            batch = texts[start : start + self._batch_size]
            kwargs: dict[str, Any] = {
                "model": self._model_info.model_name,
                "input": batch,
                "timeout": self._timeout_seconds,
            }
            if self._api_base:
                kwargs["api_base"] = self._api_base
            if self._api_key:
                kwargs["api_key"] = self._api_key
            elif self._api_base and self._model_info.model_name.startswith("openai/"):
                # Self-hosted OpenAI-compatible endpoints require a non-empty key.
                kwargs["api_key"] = "self-hosted"
            if "text-embedding-3" in self._model_info.model_name:
                kwargs["dimensions"] = self._model_info.dimension

            try:
                response = await litellm.aembedding(**kwargs)
            except Exception as exc:
                status_code = getattr(exc, "status_code", None)
                if status_code == 429:
                    raise RateLimitExceededError(
                        f"Embedding provider rate limit exceeded: {exc}"
                    ) from exc
                raise ExternalTransientError(f"Embedding generation failed: {exc}") from exc

            data_items = sorted(response.data, key=lambda item: item["index"])
            for item in data_items:
                vec = [float(x) for x in item["embedding"]]
                if len(vec) != self._model_info.dimension:
                    raise DomainValidationError(
                        f"Embedding dimension mismatch: expected {self._model_info.dimension}, "
                        f"got {len(vec)} from model '{self._model_info.model_name}'."
                    )
                vectors.append(vec)
        return vectors

    async def embed_query(self, text: str) -> list[float]:
        result = await self.embed_documents([text])
        if not result:
            raise DomainValidationError("Embedding provider returned empty query embedding.")
        return result[0]
