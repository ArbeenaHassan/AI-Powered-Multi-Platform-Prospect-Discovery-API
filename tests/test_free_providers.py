import json

import httpx
import pytest
import respx
from fastapi.testclient import TestClient
from pydantic import SecretStr, ValidationError

from app.config import Settings
from app.errors import DiscoveryError
from app.main import create_app
from app.schemas import Intent, Location, ProfileClaim
from app.services.gemini_service import GeminiService
from app.services.llm_service import LLMService
from app.services.prospect_service import ProspectService
from app.services.query_service import QueryService
from app.services.search_service import SearchService
from tests.conftest import QUERIES


def gemini_response(data: object) -> dict[str, object]:
    return {
        "candidates": [
            {
                "content": {"parts": [{"text": json.dumps(data)}]},
                "finishReason": "STOP",
            }
        ],
        "usageMetadata": {"promptTokenCount": 200, "candidatesTokenCount": 100},
    }


@pytest.fixture
def free_settings() -> Settings:
    return Settings(
        _env_file=None,
        gemini_api_key=SecretStr("test-gemini"),
        tavily_api_key=SecretStr("test-tavily"),
        gemini_fallback_model="",
        search_requests_per_second=20,
    )


@pytest.mark.parametrize("query,interest,audience,city,state,country,code,role", QUERIES)
def test_free_provider_pipeline_for_assignment_queries(
    free_settings: Settings,
    query: str,
    interest: str,
    audience: str,
    city: str,
    state: str | None,
    country: str,
    code: str,
    role: str,
) -> None:
    intent = Intent(
        allowed=True,
        reason="",
        interest=interest,
        audience=audience,
        location=Location(
            city=city, state=state, country=country, country_code=code, aliases=[city]
        ),
        target_type="individual",
        interest_terms=[interest],
        audience_terms=[role],
    )
    claim = ProfileClaim(
        source_id=0,
        name="Synthetic Free Test Person",
        name_quote="Synthetic Free Test Person",
        location=city,
        location_quote=city,
        location_country_code=code,
        organization=None,
        organization_quote="",
        interest_quote=interest,
        audience_quote=role,
        target_type="individual",
        is_profile=True,
        relevant=True,
        contacts=[],
        identity_links=[],
    )

    def callback(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        schema = body["generationConfig"]["responseJsonSchema"]
        assert schema["additionalProperties"] is False
        data = json.loads(body["contents"][0]["parts"][0]["text"])
        answer = intent.model_dump() if "query" in data else {"profiles": [claim.model_dump()]}
        assert request.headers["x-goog-api-key"] == "test-gemini"
        assert "key=" not in str(request.url)
        return httpx.Response(200, json=gemini_response(answer))

    with respx.mock() as router, TestClient(create_app(free_settings)) as client:
        gemini = router.post(
            GeminiService.ROOT + free_settings.gemini_model + ":generateContent"
        ).mock(side_effect=callback)
        tavily = router.post(SearchService.TAVILY_ENDPOINT).respond(
            200,
            json={
                "results": [
                    {
                        "title": "Synthetic Free Test Person",
                        "url": "https://www.linkedin.com/in/synthetic-free-test-person",
                        "content": f"Synthetic Free Test Person: {interest} {role} in {city}.",
                    }
                ],
                "answer": "This generated answer must never be used as profile evidence",
            },
        )
        response = client.post("/prospect-discovery", json={"query": query})
        assert response.status_code == 200
        assert response.json()["total_prospects"] == 1
        assert response.json()["prospects"][0]["name"] == "Synthetic Free Test Person"
        assert gemini.call_count == 2
        assert tavily.call_count == 9
        for call in tavily.calls:
            request_body = json.loads(call.request.content)
            assert request_body["search_depth"] == "basic"
            assert request_body["auto_parameters"] is False
            assert request_body["include_answer"] is False
            assert request_body["include_raw_content"] is False
            assert call.request.headers["Authorization"] == "Bearer test-tavily"
        assert client.post("/prospect-discovery", json={"query": query}).json() == response.json()
        assert tavily.call_count == 9


@pytest.mark.parametrize(
    "payload,code",
    [
        ({"promptFeedback": {"blockReason": "SAFETY"}}, "llm_refusal"),
        ({"candidates": []}, "llm_invalid_response"),
        ({"candidates": [{"finishReason": "MAX_TOKENS"}]}, "llm_invalid_response"),
        ({"candidates": [{"finishReason": "SAFETY"}]}, "llm_refusal"),
        ({"candidates": [{"finishReason": "SPII"}]}, "llm_refusal"),
        ({"candidates": [{"finishReason": "IMAGE_SAFETY"}]}, "llm_refusal"),
        (
            {
                "candidates": [
                    {
                        "finishReason": "STOP",
                        "content": {
                            "parts": [{"text": "invalid json"}],
                        },
                    }
                ]
            },
            "llm_unavailable",
        ),
    ],
)
async def test_gemini_failures_are_explicit(
    free_settings: Settings, payload: object, code: str
) -> None:
    with respx.mock() as router:
        router.post(GeminiService.ROOT + free_settings.gemini_model + ":generateContent").respond(
            200, json=payload
        )
        async with httpx.AsyncClient() as client:
            with pytest.raises(DiscoveryError) as captured:
                await QueryService(GeminiService(client, free_settings)).understand(
                    "Startup founders in London"
                )
            assert captured.value.code == code


async def test_gemini_quota_retry_and_thought_filtering(
    free_settings: Settings, intent: Intent
) -> None:
    payload = gemini_response(intent.model_dump())
    payload["candidates"] = [
        {
            "finishReason": "STOP",
            "content": {
                "parts": [
                    {"text": "This is not the JSON answer", "thought": True},
                    {"text": json.dumps(intent.model_dump())},
                ]
            },
        }
    ]
    with respx.mock() as router:
        route = router.post(
            GeminiService.ROOT + free_settings.gemini_model + ":generateContent"
        ).mock(
            side_effect=[
                httpx.Response(429, headers={"Retry-After": "0"}),
                httpx.Response(200, json=payload),
            ]
        )
        async with httpx.AsyncClient() as client:
            assert (
                await QueryService(GeminiService(client, free_settings)).understand(
                    "Startup founders in London"
                )
                == intent
            )
        assert route.call_count == 2


async def test_tavily_exhausted_credits_are_not_empty_success(
    free_settings: Settings, intent: Intent
) -> None:
    with respx.mock() as router:
        router.post(SearchService.TAVILY_ENDPOINT).respond(432, json={"detail": "Quota exceeded"})
        async with httpx.AsyncClient() as client:
            with pytest.raises(DiscoveryError, match="All authorized"):
                await SearchService(client, free_settings).discover(intent)


def test_production_checks_selected_providers_only(free_settings: Settings) -> None:
    data = free_settings.model_dump()
    data.update(environment="production", discovery_api_key=SecretStr("a" * 32))
    assert Settings(_env_file=None, **data).providers_configured
    data["gemini_api_key"] = SecretStr("")
    with pytest.raises(ValidationError, match="selected LLM"):
        Settings(_env_file=None, **data)


def test_gemini_model_cannot_change_destination() -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, gemini_model="gemini-../attacker/path")


async def test_brave_result_cache_requires_storage_rights(settings: Settings) -> None:
    from openai import AsyncOpenAI

    settings.brave_storage_allowed = False
    async with httpx.AsyncClient() as client, AsyncOpenAI(api_key="test") as llm_client:
        service = ProspectService(
            LLMService(llm_client, settings), SearchService(client, settings), settings
        )
        assert service.result_cache_allowed is False


async def test_gemini_fallback_model_on_failure_but_not_on_refusal(
    free_settings: Settings, intent: Intent
) -> None:
    free_settings.gemini_fallback_model = "gemini-3.6-flash"
    primary = GeminiService.ROOT + free_settings.gemini_model + ":generateContent"
    fallback = GeminiService.ROOT + free_settings.gemini_fallback_model + ":generateContent"
    with respx.mock() as router:
        router.post(primary).respond(404, json={"error": {"message": "model unavailable"}})
        backup = router.post(fallback).respond(200, json=gemini_response(intent.model_dump()))
        async with httpx.AsyncClient() as client:
            result = await QueryService(GeminiService(client, free_settings)).understand(
                "Startup founders in London"
            )
        assert result == intent
        assert backup.call_count == 1
    with respx.mock(assert_all_called=False) as router:
        router.post(primary).respond(200, json={"promptFeedback": {"blockReason": "SAFETY"}})
        backup = router.post(fallback).respond(200, json=gemini_response(intent.model_dump()))
        async with httpx.AsyncClient() as client:
            with pytest.raises(DiscoveryError, match="declined"):
                await QueryService(GeminiService(client, free_settings)).understand("query text")
        assert backup.call_count == 0
