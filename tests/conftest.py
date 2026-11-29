import json
from collections.abc import Callable, Iterator

import httpx
import pytest
import respx
from fastapi.testclient import TestClient
from pydantic import SecretStr

from app.config import Settings
from app.main import create_app
from app.schemas import Intent, Location, ProfileClaim

QUERIES = [
    (
        "Football lovers in Washington DC in USA",
        "Football",
        "Football lovers",
        "Washington DC",
        "District of Columbia",
        "USA",
        "US",
        "enthusiast",
    ),
    (
        "Digital marketing agency owners in New York USA",
        "Digital marketing",
        "Digital marketing agency owners",
        "New York",
        "New York",
        "USA",
        "US",
        "owner",
    ),
    (
        "Startup founders in London UK",
        "Startup",
        "Startup founders",
        "London",
        None,
        "UK",
        "GB",
        "founder",
    ),
    (
        "Cricket lovers in Ahmedabad India",
        "Cricket",
        "Cricket lovers",
        "Ahmedabad",
        "Gujarat",
        "India",
        "IN",
        "enthusiast",
    ),
    (
        "Restaurant owners in Dubai UAE",
        "Restaurant",
        "Restaurant owners",
        "Dubai",
        "Dubai",
        "UAE",
        "AE",
        "owner",
    ),
]


@pytest.fixture
def settings() -> Settings:
    return Settings(
        _env_file=None,
        openai_api_key=SecretStr("test-llm-key"),
        brave_search_api_key=SecretStr("test-search-key"),
        llm_provider="openai",
        search_provider="brave",
        brave_storage_allowed=True,
        search_requests_per_second=20,
        results_per_search=2,
    )


@pytest.fixture
def intent() -> Intent:
    return Intent(
        allowed=True,
        reason="",
        interest="Startup",
        audience="Startup founders",
        location=Location(
            city="London", state=None, country="UK", country_code="GB", aliases=["London"]
        ),
        target_type="individual",
        interest_terms=["startup"],
        audience_terms=["founder"],
    )


@pytest.fixture
def claim() -> ProfileClaim:
    return ProfileClaim(
        source_id=0,
        name="Alex Example",
        name_quote="Alex Example",
        location="London",
        location_quote="London",
        location_country_code="GB",
        organization=None,
        organization_quote="",
        interest_quote="startup",
        audience_quote="founder",
        target_type="individual",
        is_profile=True,
        relevant=True,
        contacts=[],
        identity_links=[],
    )


@pytest.fixture
def client(settings: Settings) -> Iterator[TestClient]:
    with TestClient(create_app(settings)) as test_client:
        yield test_client


def completion(data: object) -> dict[str, object]:
    return {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "created": 1,
        "model": "test",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": json.dumps(data)},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 200, "completion_tokens": 100, "total_tokens": 300},
    }


def llm_callback(
    intent: Intent, profiles: list[ProfileClaim]
) -> Callable[[httpx.Request], httpx.Response]:
    def callback(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        data = json.loads(body["messages"][1]["content"])
        answer = (
            intent.model_dump()
            if "query" in data
            else {"profiles": [profile.model_dump() for profile in profiles]}
        )
        return httpx.Response(200, json=completion(answer))

    return callback


@pytest.fixture
def upstreams(intent: Intent, claim: ProfileClaim) -> Iterator[respx.MockRouter]:
    with respx.mock(assert_all_called=False) as router:
        router.post("https://api.openai.com/v1/chat/completions").mock(
            side_effect=llm_callback(intent, [claim])
        )
        router.get("https://api.search.brave.com/res/v1/web/search").respond(
            200,
            json={
                "type": "search",
                "web": {
                    "results": [
                        {
                            "url": "https://www.linkedin.com/in/alex-example",
                            "title": "Alex Example",
                            "description": "Alex Example is a startup founder based in London.",
                        }
                    ]
                },
            },
        )
        yield router
