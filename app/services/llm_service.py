import logging
import time
from abc import ABC, abstractmethod
from typing import TypeVar

from openai import (
    APIError,
    AsyncOpenAI,
    ContentFilterFinishReasonError,
    LengthFinishReasonError,
)
from pydantic import BaseModel, ValidationError

from app.config import Settings
from app.errors import DiscoveryError

T = TypeVar("T", bound=BaseModel)
logger = logging.getLogger(__name__)


class StructuredLLM(ABC):
    """Provider-neutral structured-output transport; prompts live in their services."""

    @abstractmethod
    async def structured(self, prompt: str, data: str, schema: type[T]) -> T: ...


class LLMService(StructuredLLM):
    def __init__(self, client: AsyncOpenAI, settings: Settings) -> None:
        self.client = client
        self.settings = settings

    async def structured(self, prompt: str, data: str, schema: type[T]) -> T:
        models = [self.settings.openai_model]
        if self.settings.openai_fallback_model:
            models.append(self.settings.openai_fallback_model)
        for index, model in enumerate(models):
            try:
                started = time.monotonic()
                completion = await self.client.beta.chat.completions.parse(
                    model=model,
                    messages=[
                        {"role": "system", "content": prompt},
                        {"role": "user", "content": data},
                    ],
                    response_format=schema,
                    max_completion_tokens=10000,
                    reasoning_effort="none",
                )
                usage = completion.usage
                logger.info(
                    "llm_completion model=%s seconds=%.2f input_tokens=%d output_tokens=%d",
                    model,
                    time.monotonic() - started,
                    usage.prompt_tokens if usage else 0,
                    usage.completion_tokens if usage else 0,
                )
                if not completion.choices:
                    raise DiscoveryError("llm_invalid_response", "LLM returned no completion")
                message = completion.choices[0].message
                if message.refusal:
                    raise DiscoveryError("llm_refusal", "The model declined this request", 422)
                if message.parsed is None:
                    raise DiscoveryError(
                        "llm_invalid_response", "LLM returned invalid structured data"
                    )
                return message.parsed
            except (
                APIError,
                ValidationError,
                LengthFinishReasonError,
                ContentFilterFinishReasonError,
            ) as error:
                logger.warning("llm_failed model=%s error_type=%s", model, type(error).__name__)
                if index == len(models) - 1:
                    raise DiscoveryError(
                        "llm_unavailable", "Query understanding or evidence classification failed"
                    ) from error
        raise DiscoveryError("llm_unavailable", "No LLM model configured")
