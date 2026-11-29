import asyncio
import logging
import re

import httpx
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from app.config import Settings
from app.errors import DiscoveryError

logger = logging.getLogger(__name__)

CHANNEL_ID = re.compile(r"UC[A-Za-z0-9_-]{22}")
HANDLE = re.compile(r"@[A-Za-z0-9_.-]{1,100}")


class Loose(BaseModel):
    model_config = ConfigDict(extra="ignore")


class SearchId(Loose):
    channel_id: str = Field(default="", alias="channelId")


class SearchItem(Loose):
    id: SearchId


class SearchResponse(Loose):
    items: list[SearchItem] = Field(default_factory=list)


class ChannelSnippet(Loose):
    title: str
    description: str = ""
    custom_url: str | None = Field(default=None, alias="customUrl")
    country: str | None = None


class Channel(Loose):
    id: str
    snippet: ChannelSnippet


class ChannelsResponse(Loose):
    items: list[Channel] = Field(default_factory=list)


class ChannelResult(BaseModel):
    url: str
    title: str
    description: str


class YouTubeService:
    """Official YouTube Data API v3 channel discovery (search.list type=channel)."""

    SEARCH = "https://www.googleapis.com/youtube/v3/search"
    CHANNELS = "https://www.googleapis.com/youtube/v3/channels"

    def __init__(self, client: httpx.AsyncClient, settings: Settings) -> None:
        self.client = client
        self.settings = settings

    @property
    def configured(self) -> bool:
        return bool(self.settings.youtube_api_key.get_secret_value())

    async def get(self, url: str, params: dict[str, str | int]) -> httpx.Response:
        # The key travels in a header, never in the URL, so it cannot leak into logs.
        headers = {"x-goog-api-key": self.settings.youtube_api_key.get_secret_value()}
        for attempt in range(2):
            response = await self.client.get(url, params=params, headers=headers)
            if response.status_code in {429, 500, 502, 503, 504} and attempt == 0:
                await asyncio.sleep(1.0)
                continue
            response.raise_for_status()
            return response
        raise DiscoveryError("search_unavailable", "YouTube discovery search failed")

    async def channels(self, query: str, region: str | None) -> list[ChannelResult]:
        try:
            params: dict[str, str | int] = {
                "part": "snippet",
                "type": "channel",
                "q": query,
                "maxResults": self.settings.results_per_search,
            }
            if region:
                params["regionCode"] = region
            found = SearchResponse.model_validate((await self.get(self.SEARCH, params)).json())
            ids = [
                item.id.channel_id
                for item in found.items
                if CHANNEL_ID.fullmatch(item.id.channel_id)
            ]
            if not ids:
                return []
            details = ChannelsResponse.model_validate(
                (await self.get(self.CHANNELS, {"part": "snippet", "id": ",".join(ids)})).json()
            )
        except (httpx.HTTPError, ValidationError, ValueError) as error:
            # Includes 403 quotaExceeded: reported as a platform warning, never fatal.
            logger.warning("youtube_failed error_type=%s", type(error).__name__)
            raise DiscoveryError("search_unavailable", "YouTube discovery search failed") from error
        results: list[ChannelResult] = []
        for channel in details.items:
            if not CHANNEL_ID.fullmatch(channel.id):
                continue
            handle = channel.snippet.custom_url or ""
            path = handle if HANDLE.fullmatch(handle) else f"channel/{channel.id}"
            country = (
                f" Channel country: {channel.snippet.country}." if channel.snippet.country else ""
            )
            results.append(
                ChannelResult(
                    url=f"https://www.youtube.com/{path}",
                    title=channel.snippet.title,
                    description=f"{channel.snippet.title} - YouTube channel. "
                    f"{channel.snippet.description}{country}",
                )
            )
        return results
