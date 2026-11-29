import asyncio
import logging
import time

import httpx
from pydantic import BaseModel, Field, ValidationError

from app.config import Settings
from app.errors import DiscoveryError
from app.services.llm_service import StructuredLLM, T

logger = logging.getLogger(__name__)

# Policy stops (including SPII, sensitive personal information) are refusals: they are
# surfaced as such and never retried on the fallback model.
REFUSAL_REASONS = frozenset(
    {"SAFETY", "BLOCKLIST", "PROHIBITED_CONTENT", "SPII", "IMAGE_SAFETY", "RECITATION"}
)


class GeminiPart(BaseModel):
    text: str = ""
    thought: bool = False


class GeminiContent(BaseModel):
    parts: list[GeminiPart] = Field(default_factory=list)


class GeminiCandidate(BaseModel):
    content: GeminiContent | None = None
    finish_reason: str = Field(alias="finishReason")


class GeminiFeedback(BaseModel):
    block_reason: str | None = Field(default=None, alias="blockReason")


class GeminiUsage(BaseModel):
    input_tokens: int = Field(default=0, alias="promptTokenCount")
    output_tokens: int = Field(default=0, alias="candidatesTokenCount")
    thinking_tokens: int = Field(default=0, alias="thoughtsTokenCount")


class GeminiResponse(BaseModel):
    candidates: list[GeminiCandidate] = Field(default_factory=list)
    feedback: GeminiFeedback | None = Field(default=None, alias="promptFeedback")
    usage: GeminiUsage | None = Field(default=None, alias="usageMetadata")


class GeminiService(StructuredLLM):
    ROOT = "https://generativelanguage.googleapis.com/v1beta/models/"

    def __init__(self, client: httpx.AsyncClient, settings: Settings) -> None:
        self.client = client
        self.settings = settings

    async def structured(self, prompt: str, data: str, schema: type[T]) -> T:
        models = [self.settings.gemini_model]
        if self.settings.gemini_fallback_model:
            models.append(self.settings.gemini_fallback_model)
        for index, model in enumerate(models):
            try:
                return await self.generate(model, prompt, data, schema)
            except DiscoveryError as error:
                # A refusal is a policy outcome; a different model must not be used to evade it.
                if error.code == "llm_refusal" or index == len(models) - 1:
                    raise
                logger.warning("llm_fallback from=%s to=%s", model, models[index + 1])
        raise DiscoveryError("llm_unavailable", "No LLM model configured")

    async def generate(self, model: str, prompt: str, data: str, schema: type[T]) -> T:
        started = time.monotonic()
        for attempt in range(2):
            try:
                response = await self.client.post(
                    self.ROOT + model + ":generateContent",
                    headers={"x-goog-api-key": self.settings.gemini_api_key.get_secret_value()},
                    json={
                        "systemInstruction": {"parts": [{"text": prompt}]},
                        "contents": [{"role": "user", "parts": [{"text": data}]}],
                        "generationConfig": {
                            "responseMimeType": "application/json",
                            "responseJsonSchema": schema.model_json_schema(),
                            "maxOutputTokens": 10000,
                        },
                    },
                )
                if response.status_code in {429, 500, 502, 503, 504} and attempt == 0:
                    raw = response.headers.get("Retry-After", "1")
                    delay = min(float(raw), 5.0) if raw.isdigit() else 1.0
                    await asyncio.sleep(max(0.1, delay))
                    continue
                response.raise_for_status()
                parsed = GeminiResponse.model_validate(response.json())
                if parsed.feedback and parsed.feedback.block_reason:
                    raise DiscoveryError("llm_refusal", "The model declined this request", 422)
                if not parsed.candidates:
                    raise DiscoveryError("llm_invalid_response", "LLM returned no completion")
                candidate = parsed.candidates[0]
                if candidate.finish_reason in REFUSAL_REASONS:
                    raise DiscoveryError("llm_refusal", "The model declined this request", 422)
                if candidate.finish_reason != "STOP" or candidate.content is None:
                    raise DiscoveryError("llm_invalid_response", "LLM completion was incomplete")
                text = "".join(part.text for part in candidate.content.parts if not part.thought)
                result = schema.model_validate_json(text)
                usage = parsed.usage
                logger.info(
                    "llm_completion model=%s seconds=%.2f input_tokens=%d output_tokens=%d",
                    model,
                    time.monotonic() - started,
                    usage.input_tokens if usage else 0,
                    usage.output_tokens + usage.thinking_tokens if usage else 0,
                )
                return result
            except (httpx.HTTPError, ValidationError, ValueError) as error:
                logger.warning(
                    "llm_failed model=%s error_type=%s",
                    model,
                    type(error).__name__,
                )
                raise DiscoveryError(
                    "llm_unavailable", "Query understanding or evidence classification failed"
                ) from error
        raise DiscoveryError("llm_unavailable", "LLM retry budget exhausted")
