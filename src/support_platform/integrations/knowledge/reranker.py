"""Optional reranker adapters implementing the core Reranker protocol."""

from __future__ import annotations

import asyncio
import random
import re
from typing import Any

import httpx

from support_platform.core.ports.knowledge import RerankCandidate, RerankResult
from support_platform.shared.errors import (
    ExternalPermanentError,
    ExternalTransientError,
    RateLimitExceededError,
)

_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")


def _tokenize(text: str) -> list[str]:
    return [tok.lower() for tok in _TOKEN_RE.findall(text)]


class LexicalOverlapReranker:
    """Zero-dependency CPU reranker blending token/bigram coverage with initial RRF score."""

    def __init__(self, *, name: str = "lexical-overlap-v1", coverage_weight: float = 0.65) -> None:
        self._name = name
        self._coverage_weight = max(0.0, min(1.0, coverage_weight))

    @property
    def name(self) -> str:
        return self._name

    async def rerank(
        self,
        *,
        query_text: str,
        candidates: list[RerankCandidate],
        top_n: int,
    ) -> list[RerankResult]:
        if not candidates or top_n <= 0:
            return []

        query_tokens = _tokenize(query_text)
        query_set = set(query_tokens)
        query_bigrams = (
            {f"{query_tokens[i]} {query_tokens[i + 1]}" for i in range(len(query_tokens) - 1)}
            if len(query_tokens) > 1
            else set()
        )

        scored: list[tuple[float, RerankCandidate]] = []
        for candidate in candidates:
            doc_tokens = _tokenize(f"{candidate.document_title} {candidate.content}")
            doc_set = set(doc_tokens)
            if not query_set:
                lexical_score = 0.0
            else:
                unigram_cov = len(query_set & doc_set) / len(query_set)
                if query_bigrams and len(doc_tokens) > 1:
                    doc_bigrams = {
                        f"{doc_tokens[i]} {doc_tokens[i + 1]}" for i in range(len(doc_tokens) - 1)
                    }
                    bigram_cov = len(query_bigrams & doc_bigrams) / len(query_bigrams)
                else:
                    bigram_cov = unigram_cov
                lexical_score = 0.7 * unigram_cov + 0.3 * bigram_cov

            blended = (
                self._coverage_weight * lexical_score
                + (1.0 - self._coverage_weight) * candidate.initial_score
            )
            scored.append((max(0.0, min(1.0, blended)), candidate))

        scored.sort(key=lambda item: (-item[0], -item[1].initial_score))
        return [
            RerankResult(
                chunk_id=cand.chunk_id,
                score=score,
                rank=idx + 1,
            )
            for idx, (score, cand) in enumerate(scored[:top_n])
        ]


class HttpReranker:
    """HTTP reranker client compatible with HuggingFace TEI /rerank and Cohere-style APIs."""

    def __init__(
        self,
        *,
        endpoint_url: str,
        model: str = "BAAI/bge-reranker-base",
        api_key: str | None = None,
        timeout_seconds: float = 15.0,
        max_retries: int = 2,
    ) -> None:
        self._endpoint_url = endpoint_url.rstrip("/")
        self._model = model
        self._api_key = api_key or None
        self._timeout_seconds = timeout_seconds
        self._max_retries = max_retries

    @property
    def name(self) -> str:
        return f"http:{self._model}"

    async def rerank(
        self,
        *,
        query_text: str,
        candidates: list[RerankCandidate],
        top_n: int,
    ) -> list[RerankResult]:
        if not candidates or top_n <= 0:
            return []

        headers: dict[str, str] = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"

        payload: dict[str, Any] = {
            "model": self._model,
            "query": query_text,
            "texts": [c.content for c in candidates],
            "top_n": min(top_n, len(candidates)),
            "truncate": True,
        }

        last_exc: Exception | None = None
        for attempt in range(self._max_retries + 1):
            try:
                async with httpx.AsyncClient(timeout=self._timeout_seconds) as client:
                    response = await client.post(self._endpoint_url, json=payload, headers=headers)
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_exc = exc
                if attempt < self._max_retries:
                    await asyncio.sleep(min(2.0, (0.25 * (2**attempt)) + random.uniform(0.0, 0.1)))
                    continue
                raise ExternalTransientError(f"Reranker request failed: {exc}") from exc

            if response.status_code == 429:
                retry_after = int(response.headers.get("Retry-After", "60") or "60")
                if attempt < self._max_retries:
                    await asyncio.sleep(min(float(retry_after), 2.0))
                    continue
                raise RateLimitExceededError(
                    "Reranker rate limit exceeded.",
                    retry_after_seconds=retry_after,
                )
            if response.status_code >= 500:
                last_exc = ExternalTransientError(f"Reranker upstream error {response.status_code}")
                if attempt < self._max_retries:
                    await asyncio.sleep(min(2.0, (0.25 * (2**attempt)) + random.uniform(0.0, 0.1)))
                    continue
                raise last_exc
            if response.status_code >= 400:
                raise ExternalPermanentError(
                    f"Reranker rejected request ({response.status_code}): {response.text[:256]}"
                )

            data = response.json()
            raw_items = data.get("results", data) if isinstance(data, dict) else data
            if not isinstance(raw_items, list):
                raise ExternalPermanentError("Reranker returned invalid response payload.")

            results: list[RerankResult] = []
            for rank_idx, item in enumerate(raw_items):
                if not isinstance(item, dict) or "index" not in item:
                    continue
                cand_idx = int(item["index"])
                if cand_idx < 0 or cand_idx >= len(candidates):
                    continue
                raw_score_val = (
                    item.get("score") if "score" in item else item.get("relevance_score", 0.0)
                )
                raw_score = float(raw_score_val if raw_score_val is not None else 0.0)
                clamped = max(0.0, min(1.0, raw_score))
                results.append(
                    RerankResult(
                        chunk_id=candidates[cand_idx].chunk_id,
                        score=clamped,
                        rank=rank_idx + 1,
                    )
                )
            results.sort(key=lambda r: (-r.score, r.rank))
            return [
                RerankResult(chunk_id=r.chunk_id, score=r.score, rank=idx + 1)
                for idx, r in enumerate(results[:top_n])
            ]

        raise ExternalTransientError(f"Reranker request exhausted retries: {last_exc}")
