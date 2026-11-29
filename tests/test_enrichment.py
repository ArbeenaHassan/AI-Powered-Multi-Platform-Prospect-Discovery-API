from unittest.mock import AsyncMock

import pytest

from app.errors import DiscoveryError
from app.schemas import (
    ContactClaim,
    IdentityClaim,
    IdentityMatches,
    Intent,
    Platform,
    ProfileClaim,
    ValidatedProfile,
)
from app.services.deduplication_service import consolidate
from app.services.enrichment_service import EnrichmentService, lookup_query
from app.services.profile_extractor import validate_profile
from app.services.search_service import BraveItem
from tests.test_evidence_and_identity import source

ANCHOR_TEXT = "Alex Example is a startup founder at Acme Labs in London."
INSTAGRAM = "https://www.instagram.com/alexexample"
INSTAGRAM_TEXT = (
    "Alex Example (@alexexample). Founder of Acme Labs, London. "
    "Alex Example email: alex@acmelabs.example"
)


def anchor(claim: ProfileClaim, intent: Intent) -> ValidatedProfile:
    claim.organization = "Acme Labs"
    claim.organization_quote = "founder at Acme Labs"
    profile = validate_profile(claim, source(ANCHOR_TEXT), intent)
    assert profile is not None
    return profile


def match(**overrides: object) -> IdentityClaim:
    values: dict[str, object] = {
        "prospect_id": 0,
        "source_id": 0,
        "same_person": True,
        "name_quote": "Alex Example (@alexexample)",
        "organization_quote": "Founder of Acme Labs",
        "location": "London",
        "location_quote": "London",
        "contacts": [
            ContactClaim(
                kind="email",
                value="alex@acmelabs.example",
                quote="Alex Example email: alex@acmelabs.example",
            )
        ],
    }
    return IdentityClaim.model_validate(values | overrides)


def service(results: list[BraveItem], matches: list[IdentityClaim]) -> EnrichmentService:
    search = AsyncMock()
    search.lookup = AsyncMock(return_value=results)
    llm = AsyncMock()
    llm.structured = AsyncMock(return_value=IdentityMatches(matches=matches))
    return EnrichmentService(llm, search, limit=5)


def item(url: str = INSTAGRAM, text: str = INSTAGRAM_TEXT) -> BraveItem:
    return BraveItem(url=url, title="Alex Example", description=text)


async def test_same_person_profile_and_contact_are_consolidated(
    claim: ProfileClaim, intent: Intent
) -> None:
    profile = anchor(claim, intent)
    enrichment = service([item()], [match()])
    assert await enrichment.enrich(intent, [profile]) == []
    links = [(link.platform, link.link) for link in profile.prospect.social_link]
    assert links == [
        (Platform.LINKEDIN, "https://www.linkedin.com/in/alex-example"),
        (Platform.INSTAGRAM, INSTAGRAM),
        (Platform.EMAIL, "mailto:alex@acmelabs.example"),
    ]
    query = enrichment.search.lookup.await_args.args[0]  # type: ignore[attr-defined]
    assert query == '"Alex Example" Acme Labs London'
    # A separately discovered copy of the same Instagram profile merges into one prospect.
    claim.organization = None
    separate = validate_profile(
        claim, source(ANCHOR_TEXT.replace("at Acme Labs ", ""), INSTAGRAM, 1), intent
    )
    assert separate is not None
    assert len(consolidate([profile, separate], 25)) == 1


@pytest.mark.parametrize(
    "overrides",
    [
        {"same_person": False},
        {"organization_quote": "Founder of Other Corp"},
        {"name_quote": "Alex Exampleson"},
        {"location": "Leeds", "location_quote": "Leeds"},
        {"prospect_id": 1},
        {"source_id": 99},
    ],
)
async def test_unproven_identity_is_never_attached(
    claim: ProfileClaim, intent: Intent, overrides: dict[str, object]
) -> None:
    profile = anchor(claim, intent)
    text = INSTAGRAM_TEXT.replace("London", "London. Other Corp. Leeds. Alex Exampleson")
    await service([item(text=text)], [match(**overrides)]).enrich(intent, [profile])
    assert len(profile.prospect.social_link) == 1


async def test_third_party_contact_is_not_attributed(claim: ProfileClaim, intent: Intent) -> None:
    profile = anchor(claim, intent)
    text = INSTAGRAM_TEXT + " Press office: press@acmelabs.example"
    third_party = ContactClaim(
        kind="email", value="press@acmelabs.example", quote="Press office: press@acmelabs.example"
    )
    await service([item(text=text)], [match(contacts=[third_party])]).enrich(intent, [profile])
    assert [link.platform for link in profile.prospect.social_link] == [
        Platform.LINKEDIN,
        Platform.INSTAGRAM,
    ]


async def test_second_account_on_same_platform_is_ambiguous(
    claim: ProfileClaim, intent: Intent
) -> None:
    profile = anchor(claim, intent)
    other = "https://www.linkedin.com/in/alex-example-2"
    await service([item(url=other)], [match(contacts=[])]).enrich(intent, [profile])
    assert len(profile.prospect.social_link) == 1


async def test_prospects_without_identifying_organization_are_not_searched(
    claim: ProfileClaim, intent: Intent
) -> None:
    claim.organization = "Self-employed"
    claim.organization_quote = "Self-employed"
    profile = validate_profile(claim, source(ANCHOR_TEXT + " Self-employed"), intent)
    assert profile is not None
    enrichment = service([item()], [match()])
    assert await enrichment.enrich(intent, [profile]) == []
    enrichment.search.lookup.assert_not_awaited()  # type: ignore[attr-defined]


async def test_enrichment_failures_keep_validated_prospects(
    claim: ProfileClaim, intent: Intent
) -> None:
    profile = anchor(claim, intent)
    failing_search = service([], [])
    failing_search.search.lookup = AsyncMock(  # type: ignore[method-assign]
        side_effect=DiscoveryError("search_unavailable", "failed")
    )
    assert await failing_search.enrich(intent, [profile]) == [
        "Profile enrichment search failed for some prospects"
    ]
    failing_llm = service([item()], [])
    failing_llm.llm.structured = AsyncMock(  # type: ignore[method-assign]
        side_effect=DiscoveryError("llm_unavailable", "failed")
    )
    assert await failing_llm.enrich(intent, [profile]) == ["Profile enrichment unavailable"]
    assert len(profile.prospect.social_link) == 1


def test_lookup_query_strips_search_operators(claim: ProfileClaim, intent: Intent) -> None:
    profile = anchor(claim, intent)
    profile.prospect.name = 'Alex "Example" site:evil.example'
    query = lookup_query(profile, "Acme (Labs)", intent)
    assert ":" not in query
    assert "(" not in query
    assert query.count('"') == 2


async def test_only_the_organizations_own_site_is_attached_shortest_path_first(
    claim: ProfileClaim, intent: Intent
) -> None:
    profile = anchor(claim, intent)
    text = "Alex Example, Founder of Acme Labs, London."
    article = "https://www.acmelabs.example/blog/why-acme-labs-is-the-best-agency"
    about = "https://www.acmelabs.example/about"
    news = "https://news.example/acme-labs-founder-alex-example"
    results = [item(url=article, text=text), item(url=news, text=text), item(url=about, text=text)]
    quotes = {"name_quote": "Alex Example", "contacts": []}
    matches = [match(source_id=index, **quotes) for index in range(3)]
    await service(results, matches).enrich(intent, [profile])
    assert [(link.platform, link.link) for link in profile.prospect.social_link] == [
        (Platform.LINKEDIN, "https://www.linkedin.com/in/alex-example"),
        (Platform.GOOGLE, about),
    ]
