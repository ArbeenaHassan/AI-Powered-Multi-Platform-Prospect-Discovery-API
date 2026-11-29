from unittest.mock import AsyncMock

import httpx
import pytest
import respx
from fastapi.testclient import TestClient
from pydantic import SecretStr

from app.config import Settings
from app.main import create_app
from app.schemas import Intent, Location, ProfileClaim
from tests.conftest import QUERIES, completion, llm_callback


@pytest.mark.parametrize("query,interest,audience,city,state,country,code,role", QUERIES)
def test_assignment_queries_through_real_pipeline(
    settings: Settings,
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
        name="Synthetic Test Person",
        name_quote="Synthetic Test Person",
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
    with respx.mock() as router, TestClient(create_app(settings)) as client:
        llm = router.post("https://api.openai.com/v1/chat/completions").mock(
            side_effect=llm_callback(intent, [claim])
        )
        search = router.get("https://api.search.brave.com/res/v1/web/search").respond(
            200,
            json={
                "type": "search",
                "web": {
                    "results": [
                        {
                            "url": "https://www.linkedin.com/in/synthetic-test-person",
                            "title": "Synthetic Test Person",
                            "description": (
                                f"Synthetic Test Person: {interest} {role} in {city}, {country}."
                            ),
                        }
                    ]
                },
            },
        )
        response = client.post("/prospect-discovery", json={"query": query})
        assert response.status_code == 200
        payload = response.json()
        assert payload["success"] is True
        assert payload["query"] == query
        assert payload["total_prospects"] == 1
        assert payload["prospects"][0]["location"] == city
        assert payload["prospects"][0]["social_link"] == [
            {
                "platform": "LinkedIn",
                "link": "https://www.linkedin.com/in/synthetic-test-person",
            }
        ]
        assert payload["warnings"] == []
        assert llm.call_count == 2
        assert search.call_count == 9
        requested = [call.request.url.params["q"] for call in search.calls]
        assert all(city in value and country in value for value in requested)
        assert any("site:instagram.com" in value for value in requested)
        # Cache hit must not repeat provider calls, and must preserve the submitted query.
        repeated = client.post("/prospect-discovery", json={"query": query})
        assert repeated.json() == payload
        assert llm.call_count == 2
        assert search.call_count == 9


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"query": ""},
        {"query": "     "},
        {"query": 123},
        {"query": "123456"},
        {"query": "x" * 501},
        {"query": "founders\nLondon"},
        {"query": "founders\u200b London"},
        {"query": "founders London", "unknown": 1},
    ],
)
def test_invalid_requests_never_call_providers(client: TestClient, body: object) -> None:
    response = client.post("/prospect-discovery", json=body)
    assert response.status_code == 422
    assert response.json()["success"] is False
    assert response.json()["error"]["request_id"] == response.headers["x-request-id"]
    assert "input" not in response.text


def test_missing_credentials_explicit() -> None:
    with TestClient(create_app(Settings(_env_file=None))) as client:
        response = client.post("/prospect-discovery", json={"query": "Startup founders in London"})
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "not_configured"


def test_authentication(settings: Settings) -> None:
    settings.discovery_api_key = SecretStr("a" * 32)
    with TestClient(create_app(settings)) as client:
        for headers in ({}, {"X-API-Key": b"bad"}, {"X-API-Key": b"non-ascii-\xe9"}):
            response = client.post(
                "/prospect-discovery", json={"query": "Startup founders in London"}, headers=headers
            )
            assert response.status_code == 401
        assert client.get("/docs").status_code == 200
        assert client.get("/health").json() == {"status": "ok"}
        schema = client.get("/openapi.json").json()
        assert schema["paths"]["/prospect-discovery"]["post"]["security"] == [{"APIKeyHeader": []}]


def test_body_limits_and_media_type(client: TestClient) -> None:
    response = client.post(
        "/prospect-discovery",
        content="x" * 5000,
        headers={
            "Content-Type": "application/json",
        },
    )
    assert response.status_code == 413
    assert response.headers["cache-control"] == "no-store"
    assert client.post("/prospect-discovery", content="not json").status_code == 415
    assert (
        client.post(
            "/prospect-discovery", content="{", headers={"Content-Type": "application/json"}
        ).status_code
        == 422
    )
    assert (
        client.post(
            "/prospect-discovery",
            content="{}",
            headers={
                "Content-Type": "application/json",
                "Content-Encoding": "gzip",
            },
        ).status_code
        == 415
    )


def test_partial_platform_failure_is_visible(
    client: TestClient, upstreams: respx.MockRouter
) -> None:
    search = upstreams.routes[-1]
    original = search.return_value

    def callback(request: httpx.Request) -> httpx.Response:
        if "site:instagram.com" in request.url.params["q"]:
            return httpx.Response(403)
        return original

    search.mock(side_effect=callback)
    response = client.post("/prospect-discovery", json={"query": "Startup founders in London"})
    assert response.status_code == 200
    assert response.json()["total_prospects"] == 1
    assert response.json()["warnings"] == ["Instagram discovery search failed"]


def test_all_searches_failed_is_not_empty_success(
    client: TestClient, upstreams: respx.MockRouter
) -> None:
    upstreams.routes[-1].respond(403)
    response = client.post("/prospect-discovery", json={"query": "Startup founders in London"})
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "search_unavailable"


def test_llm_failure_is_explicit(client: TestClient, upstreams: respx.MockRouter) -> None:
    upstreams.routes[0].respond(401, json={"error": {"message": "secret-do-not-log"}})
    response = client.post("/prospect-discovery", json={"query": "Startup founders in London"})
    assert response.status_code == 502
    assert response.json()["error"]["code"] == "llm_unavailable"
    assert "secret-do-not-log" not in response.text


def test_refusal_is_explicit(client: TestClient, upstreams: respx.MockRouter) -> None:
    payload = completion({})
    payload["choices"] = [
        {
            "index": 0,
            "message": {"role": "assistant", "content": None, "refusal": "No"},
            "finish_reason": "stop",
        }
    ]
    upstreams.routes[0].respond(200, json=payload)
    response = client.post("/prospect-discovery", json={"query": "Startup founders in London"})
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "llm_refusal"


def test_no_search_results_are_legitimate_empty_success(
    client: TestClient, upstreams: respx.MockRouter
) -> None:
    upstreams.routes[-1].respond(200, json={"type": "search", "web": {"results": []}})
    response = client.post("/prospect-discovery", json={"query": "Startup founders in London"})
    assert response.status_code == 200
    assert response.json()["prospects"] == []
    assert upstreams.routes[0].call_count == 1


def test_rate_limit(settings: Settings, upstreams: respx.MockRouter) -> None:
    settings.rate_limit_per_minute = 1
    with TestClient(create_app(settings)) as client:
        assert (
            client.post(
                "/prospect-discovery", json={"query": "Startup founders in London"}
            ).status_code
            == 200
        )
        response = client.post("/prospect-discovery", json={"query": "Startup founders in London"})
        assert response.status_code == 429
        assert response.headers["retry-after"] == "60"


def test_safe_unexpected_error(client: TestClient) -> None:
    client.app.state.service.discover = AsyncMock(side_effect=RuntimeError("sensitive-body"))
    client.raise_server_exceptions = False
    response = client.post("/prospect-discovery", json={"query": "Startup founders in London"})
    assert response.status_code == 500
    assert "sensitive-body" not in response.text
    assert response.headers["cache-control"] == "no-store"
    assert response.json()["error"]["request_id"] == response.headers["x-request-id"]


def test_deadline_releases_admission(client: TestClient) -> None:
    client.app.state.service.discover = AsyncMock(side_effect=TimeoutError())
    response = client.post("/prospect-discovery", json={"query": "Startup founders in London"})
    assert response.status_code == 504
    response = client.post("/prospect-discovery", json={"query": "Startup founders in London"})
    assert response.status_code == 504


def test_rejected_intent_never_searches(
    client: TestClient, upstreams: respx.MockRouter, intent: Intent
) -> None:
    intent.allowed = False
    upstreams.routes[0].respond(200, json=completion(intent.model_dump()))
    response = client.post("/prospect-discovery", json={"query": "Private contact lookup"})
    assert response.status_code == 422
    assert upstreams.routes[-1].call_count == 0


def test_invalid_llm_data_is_not_success(client: TestClient, upstreams: respx.MockRouter) -> None:
    upstreams.routes[0].respond(200, json=completion({"made_up": "data"}))
    response = client.post("/prospect-discovery", json={"query": "Startup founders in London"})
    assert response.status_code == 502


def test_host_validation(client: TestClient) -> None:
    response = client.get("/health", headers={"host": "attacker.example"})
    assert response.status_code == 400
