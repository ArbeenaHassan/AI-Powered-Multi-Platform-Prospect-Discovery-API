import asyncio
import logging
import time
import warnings
from typing import Literal

import httpx
from bs4 import BeautifulSoup, MarkupResemblesLocatorWarning
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from app.config import Settings
from app.errors import DiscoveryError
from app.platforms import ADAPTERS, ProfileAdapter
from app.platforms.registry import canonical_url, profile_identity_key, profile_platform
from app.schemas import Intent, Platform, SearchResult
from app.services.youtube_service import YouTubeService
from app.utils.validators import safe_url

logger = logging.getLogger(__name__)


class BraveItem(BaseModel):
    model_config = ConfigDict(extra="ignore")
    url: str
    title: str
    description: str = ""
    extra_snippets: list[str] = Field(default_factory=list)


class BraveWeb(BaseModel):
    results: list[BraveItem] = Field(default_factory=list)


class BraveResponse(BaseModel):
    # Brave error envelopes are JSON objects with a different type; never treat them as empty.
    type: Literal["search"]
    web: BraveWeb | None = None


class TavilyItem(BaseModel):
    url: str
    title: str
    content: str


class TavilyResponse(BaseModel):
    results: list[TavilyItem]


def plain_text(value: str) -> str:
    # Snippets that are just a URL are valid text, not a mistaken file/URL argument.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=MarkupResemblesLocatorWarning)
        return " ".join(BeautifulSoup(value, "html.parser").get_text(" ", strip=True).split())


class SearchService:
    ENDPOINT = "https://api.search.brave.com/res/v1/web/search"
    TAVILY_ENDPOINT = "https://api.tavily.com/search"

    def __init__(self, client: httpx.AsyncClient, settings: Settings) -> None:
        self.client = client
        self.settings = settings
        self.youtube = YouTubeService(client, settings)
        self.pacing_lock = asyncio.Lock()
        self.next_request = 0.0

    async def pace(self) -> None:
        async with self.pacing_lock:
            wait = max(0.0, self.next_request - time.monotonic())
            if wait:
                await asyncio.sleep(wait)
            self.next_request = time.monotonic() + 1 / self.settings.search_requests_per_second

    async def search(self, adapter: ProfileAdapter, intent: Intent) -> list[BraveItem]:
        if adapter.platform == Platform.YOUTUBE and self.youtube.configured:
            # The official API finds channels; the web index mostly returns videos.
            channels = await self.youtube.channels(
                adapter.search_query(intent, site_filter=False), intent.location.country_code
            )
            return [
                BraveItem(url=item.url, title=item.title, description=item.description)
                for item in channels
            ]
        domains = (
            sorted({host.removeprefix("www.") for host in adapter.hosts})
            if adapter.platform != Platform.WHATSAPP
            else []
        )
        return await self.fetch(
            adapter.search_query(intent, site_filter=False),
            adapter.search_query(intent),
            domains,
            f"{adapter.platform.value} discovery search",
        )

    async def lookup(self, query: str) -> list[BraveItem]:
        """Unfiltered web search used to enrich one already-validated prospect."""
        return await self.fetch(query, query, [], "Profile enrichment search")

    async def fetch(
        self, tavily_query: str, brave_query: str, domains: list[str], label: str
    ) -> list[BraveItem]:
        brave_token = self.settings.brave_search_api_key.get_secret_value()
        for attempt in range(2):
            await self.pace()
            try:
                if self.settings.search_provider == "tavily":
                    response = await self.client.post(
                        self.TAVILY_ENDPOINT,
                        headers={
                            "Authorization": "Bearer "
                            + self.settings.tavily_api_key.get_secret_value()
                        },
                        json={
                            "query": tavily_query,
                            "search_depth": "basic",
                            "max_results": self.settings.results_per_search,
                            "include_answer": False,
                            "include_raw_content": False,
                            "auto_parameters": False,
                            "include_domains": domains,
                        },
                    )
                else:
                    response = await self.client.get(
                        self.ENDPOINT,
                        params={
                            "q": brave_query,
                            "count": self.settings.results_per_search,
                            "extra_snippets": "true",
                            "safesearch": "strict",
                        },
                        headers={"X-Subscription-Token": brave_token},
                    )
                if response.status_code in {429, 500, 502, 503, 504} and attempt == 0:
                    raw = response.headers.get("Retry-After", "1")
                    delay = min(float(raw), 5.0) if raw.isdigit() else 1.0
                    await asyncio.sleep(max(0.1, delay))
                    continue
                response.raise_for_status()
                if self.settings.search_provider == "tavily":
                    tavily = TavilyResponse.model_validate(response.json())
                    return [
                        BraveItem(url=item.url, title=item.title, description=item.content)
                        for item in tavily.results[: self.settings.results_per_search]
                    ]
                brave = BraveResponse.model_validate(response.json())
                return brave.web.results[: self.settings.results_per_search] if brave.web else []
            except (httpx.HTTPError, ValidationError, ValueError) as error:
                logger.warning("search_failed label=%s error_type=%s", label, type(error).__name__)
                raise DiscoveryError("search_unavailable", f"{label} failed") from error
        raise DiscoveryError("search_unavailable", "Search retry budget exhausted")

    async def discover(self, intent: Intent) -> tuple[list[SearchResult], list[str]]:
        responses = await asyncio.gather(
            *(self.search(adapter, intent) for adapter in ADAPTERS), return_exceptions=True
        )
        results: list[SearchResult] = []
        warnings: list[str] = []
        seen: set[str] = set()
        successes = 0
        # Round robin ensures a prolific generic source cannot starve platform-specific results.
        queues: list[tuple[Platform, list[BraveItem]]] = []
        for adapter, response in zip(ADAPTERS, responses, strict=True):
            if isinstance(response, DiscoveryError):
                warnings.append(response.message)
            elif isinstance(response, BaseException):
                raise response
            else:
                successes += 1
                queues.append((adapter.platform, response))
        if not successes:
            raise DiscoveryError(
                "search_unavailable", "All authorized discovery searches failed", 503
            )
        for rank in range(self.settings.results_per_search):
            for platform, items in queues:
                if rank >= len(items):
                    continue
                item = items[rank]
                url = safe_url(item.url)
                url = canonical_url(url) if url else None
                if not url:
                    continue
                if profile_platform(url) in {None, Platform.WHATSAPP}:
                    continue
                identity = profile_identity_key(url)
                if identity in seen:
                    continue
                seen.add(identity)
                title = plain_text(item.title)[:250]
                text = plain_text(" ".join([item.title, item.description, *item.extra_snippets]))[
                    :1800
                ]
                results.append(
                    SearchResult(
                        source_id=len(results),
                        url=url,
                        title=title,
                        text=text,
                        discovery_platform=platform,
                    )
                )
                if len(results) >= self.settings.max_candidates:
                    return results, warnings
        return results, warnings
