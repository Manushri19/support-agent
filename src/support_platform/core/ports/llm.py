"""Provider-agnostic LLM gateway ports and structured output contracts."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal, Protocol, TypeVar, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field

OutputModelT = TypeVar("OutputModelT", bound=BaseModel)


class LLMMessage(BaseModel):
    """Provider-independent prompt message passed to an LLMProvider."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    role: Literal["system", "user", "assistant"]
    content: str = Field(min_length=1)


class LLMUsage(BaseModel):
    """Token and latency telemetry emitted by an LLMProvider call."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    latency_ms: int = Field(default=0, ge=0)


class LLMStructuredResult[T: BaseModel](BaseModel):
    """Validated Pydantic structured output and telemetry returned by LLMProvider."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    parsed: T
    provider: str = Field(min_length=1)
    model: str = Field(min_length=1)
    usage: LLMUsage = Field(default_factory=LLMUsage)


@runtime_checkable
class LLMProvider(Protocol):
    """Provider-agnostic structured LLM generation port."""

    @property
    def provider_name(self) -> str: ...

    @property
    def model_name(self) -> str: ...

    async def generate_structured(
        self,
        *,
        messages: Sequence[LLMMessage],
        response_model: type[OutputModelT],
        temperature: float = 0.0,
        max_tokens: int | None = None,
        idempotency_key: str | None = None,
    ) -> LLMStructuredResult[OutputModelT]:
        """Generate and validate a Pydantic-structured response from the configured LLM."""
        ...
