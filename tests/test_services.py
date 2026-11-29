import asyncio
from unittest.mock import AsyncMock

import httpx
import pytest
import respx
from openai import AsyncOpenAI
from pydantic import ValidationError

from app.config import Settings
from app.errors import DiscoveryError
from app.platforms import ADAPTERS
from app.schemas import Extraction, Intent, ProfileClaim
from app.security import AdmissionControl
from app.services.llm_service import LLMService
from app.services.prospect_service import ProspectService
from app.services.query_service import QueryService
from app.services.search_service import BraveItem, SearchService
from tests.conftest import completion


async def test_search_rate_limit_retry(settings: Settings, intent: Intent) -> None:
    with respx.mock() as router:
        route = router.get(SearchService.ENDPOINT).mock(
            side_effect=[
                httpx.Response(429, headers={"Retry-After": "0"}),
                httpx.Response(200, json={"type": "search", "web": {"results": []}}),
            ]
        )
        async with httpx.AsyncClient() as client:
            assert await SearchService(client, settings).search(ADAPTERS[0], intent) == []
        assert route.call_count == 2


def test_search_query_keeps_interest_when_audience_is_only_a_role(intent: Intent) -> None:
    intent.interest = "Digital marketing"
    intent.audience = "Agency owners"
    intent.location.city = "New York"
    query = ADAPTERS[1].search_query(intent)
    assert "Digital marketing" in query
    assert "Agency owners" in query
    assert "New York" in query
    assert "site:linkedin.com/in" in query


async def test_invalid_search_payload_is_visible(settings: Settings, intent: Intent) -> None:
    with respx.mock() as router:
        router.get(SearchService.ENDPOINT).respond(
            200, json={"type": "search", "web": {"results": [{"url": 123}]}}
        )
        async with httpx.AsyncClient() as client:
            with pytest.raises(DiscoveryError, match="discovery search failed"):
                await SearchService(client, settings).search(ADAPTERS[0], intent)


async def test_brave_error_envelope_is_not_empty_success(
    settings: Settings, intent: Intent
) -> None:
    with respx.mock() as router:
        router.get(SearchService.ENDPOINT).respond(
            200, json={"type": "ErrorResponse", "error": {"code": "QUOTA_LIMITED"}}
        )
        async with httpx.AsyncClient() as client:
            with pytest.raises(DiscoveryError, match="discovery search failed"):
                await SearchService(client, settings).search(ADAPTERS[0], intent)


async def test_cache_hit_not_blocked_by_unrelated_discovery(
    settings: Settings, intent: Intent
) -> None:
    async with httpx.AsyncClient() as http, AsyncOpenAI(api_key="test") as openai:
        llm = LLMService(openai, settings)
        understand = AsyncMock(return_value=intent)
        search = SearchService(http, settings)
        search.discover = AsyncMock(return_value=([], []))
        service = ProspectService(llm, search, settings)
        service.query.understand = understand
        await service.discover("cached query")
        started, release = asyncio.Event(), asyncio.Event()

        async def slow(_: Intent) -> tuple[list[object], list[str]]:
            started.set()
            await release.wait()
            return [], []

        search.discover = AsyncMock(side_effect=slow)
        blocked = asyncio.create_task(service.discover("different query"))
        await asyncio.wait_for(started.wait(), 1)
        hit = await asyncio.wait_for(service.discover("cached query"), 1)
        assert hit.prospects == []
        release.set()
        await blocked


async def test_search_alias_dedup_preserves_original_source(
    settings: Settings, intent: Intent
) -> None:
    original = BraveItem(
        title="Alex Example",
        url="https://twitter.com/alex_example",
        description="Alex Example is a startup founder in London.",
    )
    alias = original.model_copy(update={"url": "https://x.com/alex_example"})
    async with httpx.AsyncClient() as client:
        service = SearchService(client, settings)
        service.search = AsyncMock(side_effect=[[original], [alias], *[[] for _ in ADAPTERS[2:]]])
        results, warnings = await service.discover(intent)
    assert warnings == []
    assert len(results) == 1
    assert results[0].url == original.url


async def test_nonprofiles_do_not_consume_candidate_budget(
    settings: Settings, intent: Intent
) -> None:
    settings.max_candidates = 1
    invalid = BraveItem(
        title="Video",
        url="https://www.youtube.com/watch?v=123",
        description="startup founder",
    )
    profile = BraveItem(
        title="Alex Example",
        url="https://uk.linkedin.com/in/alex-example",
        description="Alex Example is a startup founder in London.",
    )
    async with httpx.AsyncClient() as client:
        service = SearchService(client, settings)
        service.search = AsyncMock(side_effect=[[invalid], [profile], *[[] for _ in ADAPTERS[2:]]])
        results, warnings = await service.discover(intent)
    assert len(results) == 1
    assert results[0].url == profile.url


async def test_model_fallback(settings: Settings, intent: Intent) -> None:
    settings.openai_fallback_model = "gpt-5.4-mini"
    with respx.mock() as router:
        route = router.post("https://api.openai.com/v1/chat/completions").mock(
            side_effect=[
                httpx.Response(404, json={"error": {"message": "unavailable model"}}),
                httpx.Response(200, json=completion(intent.model_dump())),
            ]
        )
        async with AsyncOpenAI(api_key="test", max_retries=0) as client:
            result = await QueryService(LLMService(client, settings)).understand(
                "Startup founders in London"
            )
        assert result == intent
        assert route.call_count == 2


async def test_singleflight_and_cache_eviction(settings: Settings, intent: Intent) -> None:
    settings.cache_max_entries = 1
    async with httpx.AsyncClient() as http, AsyncOpenAI(api_key="test") as openai:
        llm = LLMService(openai, settings)
        understand = AsyncMock(return_value=intent)
        search = SearchService(http, settings)
        search.discover = AsyncMock(return_value=([], []))
        service = ProspectService(llm, search, settings)
        service.query.understand = understand
        a, b = await asyncio.gather(
            service.discover("first query"), service.discover("first query")
        )
        assert a == b
        assert understand.call_count == 1
        assert search.discover.call_count == 1
        await service.discover("second query")
        assert len(service.cache) == len(service.intent_cache) == 1
        await service.discover("first query")
        assert search.discover.call_count == 3


async def test_partial_results_not_cached(settings: Settings, intent: Intent) -> None:
    async with httpx.AsyncClient() as http, AsyncOpenAI(api_key="test") as openai:
        llm = LLMService(openai, settings)
        understand = AsyncMock(return_value=intent)
        search = SearchService(http, settings)
        search.discover = AsyncMock(return_value=([], ["Instagram discovery search failed"]))
        service = ProspectService(llm, search, settings)
        service.query.understand = understand
        await service.discover("first query")
        await service.discover("first query")
        assert search.discover.call_count == 2
        assert understand.call_count == 1


async def test_fabricated_source_id_rejected(
    settings: Settings, intent: Intent, claim: ProfileClaim
) -> None:
    from tests.test_evidence_and_identity import source

    claim.source_id = 999
    async with httpx.AsyncClient() as http, AsyncOpenAI(api_key="test") as openai:
        llm = LLMService(openai, settings)
        understand = AsyncMock(return_value=intent)
        classify = AsyncMock(return_value=Extraction(profiles=[claim]))
        search = SearchService(http, settings)
        search.discover = AsyncMock(
            return_value=([source("Alex Example is a startup founder in London.")], [])
        )
        service = ProspectService(llm, search, settings)
        service.query.understand = understand
        service.relevance.classify = classify
        outcome = await service.discover("first query")
        assert outcome.prospects == []


def test_production_configuration_fails_closed() -> None:
    with pytest.raises(ValidationError, match="DISCOVERY_API_KEY"):
        Settings(_env_file=None, environment="production")


def test_admission_capacity_and_release() -> None:
    admission = AdmissionControl(10, 1)
    admission.enter("one")
    with pytest.raises(DiscoveryError, match="capacity"):
        admission.enter("two")
    admission.leave()
    admission.enter("two")
    assert admission.active == 1
    admission.leave()
    assert admission.active == 0


def test_tavily_query_omits_site_operators_but_keeps_terms(intent: Intent) -> None:
    intent.interest = "Cricket"
    intent.audience = "Cricket lovers"
    intent.location.city = "Ahmedabad"
    query = ADAPTERS[4].search_query(intent, site_filter=False)
    assert "site:" not in query
    assert query.lower().count("cricket") == 1
    assert "Ahmedabad" in query
    assert ADAPTERS[7].search_query(intent, site_filter=False).endswith('"WhatsApp" contact')
