"""Security hardening: header ambiguity and code-enforced sensitive-targeting refusal."""

from unittest.mock import AsyncMock

import pytest
import respx
from fastapi.testclient import TestClient

from app.errors import DiscoveryError
from app.schemas import Intent
from app.services.query_service import QueryService, reject_sensitive_targeting
from tests.conftest import QUERIES


@pytest.mark.parametrize(
    "headers",
    [
        [(b"content-type", b"text/plain"), (b"content-type", b"application/json")],
        [
            (b"content-type", b"application/json"),
            (b"content-encoding", b"identity"),
            (b"content-encoding", b"gzip"),
        ],
    ],
)
def test_duplicate_content_headers_are_rejected(
    client: TestClient, headers: list[tuple[bytes, bytes]]
) -> None:
    response = client.post(
        "/prospect-discovery",
        content=b'{"query": "Startup founders in London"}',
        headers=headers,  # type: ignore[arg-type]
    )
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "duplicate_header"


@pytest.mark.parametrize(
    "query",
    [
        "Muslim football fans in London UK",
        "Gay bar regulars in New York USA",
        "Diabetic patients in Dubai UAE",
        "Republican voters in Texas USA",
        "Teenagers who love cricket in Ahmedabad India",
        "People by sexual orientation in London",
    ],
)
async def test_sensitive_targeting_of_people_is_refused(query: str, intent: Intent) -> None:
    llm = AsyncMock()
    llm.structured = AsyncMock(return_value=intent)  # Model reads it as targeting people.
    with pytest.raises(DiscoveryError) as raised:
        await QueryService(llm).understand(query)
    assert raised.value.status == 422


async def test_sensitive_audience_from_a_rephrased_query_is_refused(intent: Intent) -> None:
    # A euphemistic query the word list misses, but the model's reading reveals.
    intent.audience = "Christian worshippers"
    intent.audience_terms = ["christian", "worshipper"]
    llm = AsyncMock()
    llm.structured = AsyncMock(return_value=intent)
    with pytest.raises(DiscoveryError, match="sensitive"):
        await QueryService(llm).understand("Sunday congregation regulars in London")


@pytest.mark.parametrize(
    "query,audience",
    [
        ("Dental clinics in Ahmedabad India", "Patients and healthcare seekers"),
        ("Children's dentists in London UK", "children and parents"),
        ("Christian bookstores in Dallas USA", "christian readers"),
    ],
)
async def test_business_targets_are_not_blocked_by_their_market(
    query: str, audience: str, intent: Intent
) -> None:
    # Live regression: Gemini often describes a clinic's market as "patients".
    intent.target_type = "business"
    intent.audience = audience
    llm = AsyncMock()
    llm.structured = AsyncMock(return_value=intent)
    assert await QueryService(llm).understand(query) == intent


@pytest.mark.parametrize(
    "query",
    [
        *[row[0] for row in QUERIES],
        "Minor league baseball fans in Chicago USA",
        "Ethnic food restaurant owners in London UK",
        "Childcare center owners in Austin USA",
        "Car race fans in Dubai UAE",
    ],
)
def test_ordinary_queries_are_not_blocked(query: str) -> None:
    reject_sensitive_targeting(query)


def test_refused_query_never_searches(client: TestClient, upstreams: respx.MockRouter) -> None:
    response = client.post(
        "/prospect-discovery", json={"query": "Hindu temple visitors in London UK"}
    )
    assert response.status_code == 422
    assert upstreams.routes[-1].call_count == 0
