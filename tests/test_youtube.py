import httpx
import pytest
import respx
from pydantic import SecretStr

from app.config import Settings
from app.errors import DiscoveryError
from app.platforms import youtube
from app.platforms.registry import profile_platform
from app.schemas import Intent, Platform
from app.services.search_service import SearchService
from app.services.youtube_service import YouTubeService
from app.utils.validators import safe_url

CHANNEL_A = "UCkeY2VyPBvBICEHmLmubNtg"
CHANNEL_B = "UCRbnl2CYAaITXW3wZmBAj1g"


@pytest.fixture
def youtube_settings(settings: Settings) -> Settings:
    settings.youtube_api_key = SecretStr("test-youtube-key")
    return settings


def mock_api(router: respx.MockRouter) -> tuple[respx.Route, respx.Route]:
    search = router.get(YouTubeService.SEARCH).respond(
        200,
        json={
            "items": [
                {"id": {"kind": "youtube#channel", "channelId": CHANNEL_A}},
                {"id": {"kind": "youtube#channel", "channelId": CHANNEL_B}},
                {"id": {"kind": "youtube#channel", "channelId": "not-a-channel-id"}},
            ]
        },
    )
    channels = router.get(YouTubeService.CHANNELS).respond(
        200,
        json={
            "items": [
                {
                    "id": CHANNEL_A,
                    "snippet": {
                        "title": "Alex Example Cricket",
                        "description": "Cricket fan vlogs from Ahmedabad.",
                        "customUrl": "@alexcricket",
                        "country": "IN",
                    },
                },
                {"id": CHANNEL_B, "snippet": {"title": "Second Channel"}},
            ]
        },
    )
    return search, channels


async def test_channels_become_validated_youtube_profiles(youtube_settings: Settings) -> None:
    with respx.mock() as router:
        search, channels = mock_api(router)
        async with httpx.AsyncClient() as client:
            found = await YouTubeService(client, youtube_settings).channels("cricket fans", "IN")
    assert [item.url for item in found] == [
        "https://www.youtube.com/@alexcricket",
        f"https://www.youtube.com/channel/{CHANNEL_B}",
    ]
    assert found[0].description == (
        "Alex Example Cricket - YouTube channel. Cricket fan vlogs from Ahmedabad. "
        "Channel country: IN."
    )
    for item in found:
        url = safe_url(item.url)
        assert url is not None and profile_platform(url) == Platform.YOUTUBE
    request = search.calls[0].request
    assert request.url.params["type"] == "channel"
    assert request.url.params["regionCode"] == "IN"
    assert request.headers["x-goog-api-key"] == "test-youtube-key"
    assert "test-youtube-key" not in str(request.url)
    assert channels.calls[0].request.url.params["id"] == f"{CHANNEL_A},{CHANNEL_B}"


@pytest.mark.parametrize("status", [403, 400])
async def test_quota_or_key_errors_are_platform_failures(
    youtube_settings: Settings, status: int
) -> None:
    with respx.mock() as router:
        router.get(YouTubeService.SEARCH).respond(
            status, json={"error": {"errors": [{"reason": "quotaExceeded"}]}}
        )
        async with httpx.AsyncClient() as client:
            with pytest.raises(DiscoveryError, match="YouTube discovery search failed"):
                await YouTubeService(client, youtube_settings).channels("cricket", None)


async def test_no_channels_skips_the_details_call(youtube_settings: Settings) -> None:
    with respx.mock(assert_all_called=False) as router:
        router.get(YouTubeService.SEARCH).respond(200, json={"items": []})
        details = router.get(YouTubeService.CHANNELS).respond(200, json={"items": []})
        async with httpx.AsyncClient() as client:
            assert await YouTubeService(client, youtube_settings).channels("x", None) == []
    assert details.call_count == 0


async def test_search_service_uses_official_api_only_when_configured(
    settings: Settings, intent: Intent
) -> None:
    with respx.mock(assert_all_called=False) as router:
        mock_api(router)
        web = router.get(SearchService.ENDPOINT).respond(
            200, json={"type": "search", "web": {"results": []}}
        )
        async with httpx.AsyncClient() as client:
            assert await SearchService(client, settings).search(youtube.ADAPTER, intent) == []
            assert web.call_count == 1
            settings.youtube_api_key = SecretStr("test-youtube-key")
            items = await SearchService(client, settings).search(youtube.ADAPTER, intent)
    assert web.call_count == 1
    assert [item.url for item in items][0] == "https://www.youtube.com/@alexcricket"
