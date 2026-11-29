"""Edge cases for API contracts, abuse limits, identity rules and provider failures."""

import asyncio
import warnings
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
import respx
from fastapi.testclient import TestClient
from openai import AsyncOpenAI
from pydantic import SecretStr, ValidationError
from starlette.types import Message, Scope

from app import security
from app.config import Settings
from app.errors import DiscoveryError
from app.platforms import ADAPTERS
from app.schemas import (
    ContactClaim,
    Extraction,
    IdentityLinkClaim,
    Intent,
    Platform,
    ProfileClaim,
    ValidatedProfile,
)
from app.security import AdmissionControl, RequestSafetyMiddleware
from app.services import prospect_service
from app.services.deduplication_service import consolidate
from app.services.gemini_service import GeminiService
from app.services.llm_service import LLMService
from app.services.profile_extractor import validate_profile
from app.services.prospect_service import ProspectService
from app.services.query_service import QueryService
from app.services.search_service import SearchService, plain_text
from app.utils.validators import public_phone, safe_url
from tests.conftest import completion
from tests.test_evidence_and_identity import source


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def monotonic(self) -> float:
        return self.now


# --- API contract -------------------------------------------------------------------


def test_wrong_method_and_unknown_path_use_the_error_contract(client: TestClient) -> None:
    for response, status in (
        (client.get("/prospect-discovery"), 405),
        (client.post("/does-not-exist", json={}), 404),
    ):
        assert response.status_code == status
        body = response.json()
        assert body["success"] is False
        assert body["error"]["request_id"] == response.headers["x-request-id"]


async def test_stalled_request_body_times_out_with_408(monkeypatch: pytest.MonkeyPatch) -> None:
    real_timeout = asyncio.timeout
    monkeypatch.setattr(security.asyncio, "timeout", lambda _: real_timeout(0.05))
    sent: list[Message] = []

    async def receive() -> Message:
        await asyncio.Event().wait()  # Client opens the request and never sends a body.
        raise AssertionError("unreachable")

    async def send(message: Message) -> None:
        sent.append(message)

    async def endpoint(*_: object) -> None:
        raise AssertionError("A stalled body must never reach the application")

    scope: Scope = {
        "type": "http",
        "method": "POST",
        "path": "/prospect-discovery",
        "headers": [(b"content-type", b"application/json")],
    }
    await RequestSafetyMiddleware(endpoint)(scope, receive, send)
    assert sent[0]["status"] == 408


# --- Security limits ----------------------------------------------------------------


def test_production_rejects_wildcard_hosts() -> None:
    with pytest.raises(ValidationError, match="wildcards"):
        Settings(
            _env_file=None,
            environment="production",
            discovery_api_key=SecretStr("a" * 32),
            gemini_api_key=SecretStr("key"),
            tavily_api_key=SecretStr("key"),
            allowed_hosts="*",
        )


def test_rate_limit_window_recovers_after_a_minute(monkeypatch: pytest.MonkeyPatch) -> None:
    clock = Clock()
    monkeypatch.setattr(security, "time", SimpleNamespace(monotonic=clock.monotonic))
    admission = AdmissionControl(per_minute=1, max_active=5)
    admission.enter("client")
    admission.leave()
    with pytest.raises(DiscoveryError, match="rate limit"):
        admission.enter("client")
    clock.now += 61
    admission.enter("client")
    admission.leave()


def test_client_table_is_bounded_and_expires(monkeypatch: pytest.MonkeyPatch) -> None:
    clock = Clock()
    monkeypatch.setattr(security, "time", SimpleNamespace(monotonic=clock.monotonic))
    admission = AdmissionControl(per_minute=10, max_active=5)
    for index in range(1000):
        admission.enter(f"client-{index}")
        admission.leave()
    # A flood of distinct addresses cannot grow memory without bound.
    with pytest.raises(DiscoveryError, match="capacity"):
        admission.enter("one-more")
    clock.now += 61
    admission.enter("one-more")
    assert len(admission.clients) == 1


# --- Identity resolution ------------------------------------------------------------


def profiles_with_email(
    claim: ProfileClaim, intent: Intent, email: str
) -> tuple[ValidatedProfile, ValidatedProfile]:
    text = f"Alex Example is a startup founder in London. Alex Example email: {email}"
    claim.contacts = [ContactClaim(kind="email", value=email, quote=f"Alex Example email: {email}")]
    first = validate_profile(claim, source(text), intent)
    second = validate_profile(
        claim, source(text, "https://www.instagram.com/alexexample", 1), intent
    )
    assert first is not None and second is not None
    return first, second


def test_shared_personal_email_merges_profiles(claim: ProfileClaim, intent: Intent) -> None:
    merged = consolidate(list(profiles_with_email(claim, intent, "alex@example.org")), 25)
    assert len(merged) == 1
    assert [link.platform for link in merged[0].social_link] == [
        Platform.LINKEDIN,
        Platform.EMAIL,
        Platform.INSTAGRAM,
    ]


def test_shared_company_mailbox_does_not_merge_people(claim: ProfileClaim, intent: Intent) -> None:
    assert len(consolidate(list(profiles_with_email(claim, intent, "info@acme.org")), 25)) == 2


def test_conflicting_locations_block_merge_despite_cross_link(
    claim: ProfileClaim, intent: Intent
) -> None:
    intent.location.aliases = ["London", "Westminster"]
    instagram = "https://www.instagram.com/alexexample"
    quote = "Alex Example official social: " + instagram
    claim.identity_links = [IdentityLinkClaim(url=instagram, quote=quote)]
    first = validate_profile(
        claim, source(f"Alex Example is a startup founder in London. {quote}"), intent
    )
    claim.identity_links = []
    claim.location = claim.location_quote = "Westminster"
    second = validate_profile(
        claim, source("Alex Example is a startup founder in Westminster.", instagram, 1), intent
    )
    assert first is not None and second is not None
    assert len(consolidate([first, second], 25)) == 2


# --- Provider failures --------------------------------------------------------------


@pytest.mark.parametrize(
    "change,status,code",
    [
        ({"location": {"country_code": "GBR"}}, 502, "llm_invalid_response"),
        ({"interest_terms": []}, 422, "invalid_query"),
    ],
)
def test_unusable_intent_is_an_explicit_error(
    client: TestClient,
    upstreams: respx.MockRouter,
    intent: Intent,
    change: dict[str, object],
    status: int,
    code: str,
) -> None:
    data = intent.model_dump()
    for key, value in change.items():
        data[key] = data[key] | value if isinstance(value, dict) else value
    upstreams.routes[0].respond(200, json=completion(data))
    response = client.post("/prospect-discovery", json={"query": "Startup founders in London"})
    assert response.status_code == status
    assert response.json()["error"]["code"] == code
    assert upstreams.routes[-1].call_count == 0


async def test_persistent_search_throttling_stops_after_one_retry(
    settings: Settings, intent: Intent
) -> None:
    with respx.mock() as router:
        route = router.get(SearchService.ENDPOINT).respond(429, headers={"Retry-After": "0"})
        async with httpx.AsyncClient() as client:
            with pytest.raises(DiscoveryError, match="discovery search failed"):
                await SearchService(client, settings).search(ADAPTERS[1], intent)
        assert route.call_count == 2


async def test_persistent_gemini_outage_stops_after_one_retry(
    settings: Settings,
) -> None:
    settings.gemini_api_key = SecretStr("key")
    settings.gemini_fallback_model = ""
    url = GeminiService.ROOT + settings.gemini_model + ":generateContent"
    with respx.mock() as router:
        route = router.post(url).respond(503, headers={"Retry-After": "0"})
        async with httpx.AsyncClient() as client:
            with pytest.raises(DiscoveryError) as raised:
                await QueryService(GeminiService(client, settings)).understand("query text")
        assert raised.value.code == "llm_unavailable"
        assert route.call_count == 2


async def test_openai_completion_without_choices_is_invalid(settings: Settings) -> None:
    empty = completion({}) | {"choices": []}
    with respx.mock() as router:
        router.post("https://api.openai.com/v1/chat/completions").respond(200, json=empty)
        async with AsyncOpenAI(api_key="key", max_retries=0) as client:
            with pytest.raises(DiscoveryError) as raised:
                await QueryService(LLMService(client, settings)).understand("query text")
        assert raised.value.code == "llm_invalid_response"


# --- Evidence, data and caching -----------------------------------------------------


async def test_duplicate_claims_for_one_source_yield_one_prospect(
    settings: Settings, intent: Intent, claim: ProfileClaim
) -> None:
    async with httpx.AsyncClient() as http, AsyncOpenAI(api_key="key") as openai:
        search = SearchService(http, settings)
        search.discover = AsyncMock(  # type: ignore[method-assign]
            return_value=([source("Alex Example is a startup founder in London.")], [])
        )
        service = ProspectService(LLMService(openai, settings), search, settings)
        service.query.understand = AsyncMock(return_value=intent)  # type: ignore[method-assign]
        service.relevance.classify = AsyncMock(  # type: ignore[method-assign]
            return_value=Extraction(profiles=[claim, claim.model_copy()])
        )
        outcome = await service.discover("Startup founders in London")
    assert len(outcome.prospects) == 1


def test_accented_names_match_across_unicode_forms(claim: ProfileClaim, intent: Intent) -> None:
    # Indexed text may use decomposed accents while the model returns composed ones.
    composed, decomposed = "Jos\u00e9 Garc\u00eda", "Jose\u0301 Garci\u0301a"
    claim.name = claim.name_quote = composed
    text = f"{decomposed} is a startup founder in London."
    profile = validate_profile(claim, source(text), intent)
    assert profile is not None and profile.prospect.name == composed


@pytest.mark.parametrize(
    ("indexed", "shown"),
    [
        ("Alex Example .", "Alex Example"),
        ("Alex - Example", "Alex Example"),
        ("A.J. Example", "A.J. Example"),
    ],
)
def test_punctuation_only_name_parts_are_dropped(
    claim: ProfileClaim, intent: Intent, indexed: str, shown: str
) -> None:
    claim.name = claim.name_quote = indexed
    profile = validate_profile(claim, source(f"{indexed} is a startup founder in London."), intent)
    assert profile is not None and profile.prospect.name == shown


def test_url_like_snippets_parse_without_warnings() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert plain_text("https://example.com/team") == "https://example.com/team"


def test_international_domains_and_malformed_contacts() -> None:
    assert safe_url("https://b\u00fccher.example/team") == "https://xn--bcher-kva.example/team"
    assert safe_url("https://api.whatsapp.com/send?text=hello") is None
    assert safe_url("https://api.whatsapp.com/send?phone=1&phone=2") is None
    assert public_phone("call me maybe", "GB") is None


async def test_expired_cache_entry_triggers_fresh_discovery(
    monkeypatch: pytest.MonkeyPatch, settings: Settings, intent: Intent
) -> None:
    clock = Clock()
    monkeypatch.setattr(prospect_service, "time", SimpleNamespace(monotonic=clock.monotonic))
    async with httpx.AsyncClient() as http, AsyncOpenAI(api_key="key") as openai:
        search = SearchService(http, settings)
        search.discover = AsyncMock(return_value=([], []))  # type: ignore[method-assign]
        service = ProspectService(LLMService(openai, settings), search, settings)
        service.query.understand = AsyncMock(return_value=intent)  # type: ignore[method-assign]
        await service.discover("Startup founders in London")
        await service.discover("Startup founders in London")
        assert search.discover.call_count == 1
        clock.now += settings.cache_ttl_seconds + 1
        await service.discover("Startup founders in London")
        assert search.discover.call_count == 2
        assert len(service.cache) == 1
