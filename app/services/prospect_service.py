import asyncio
import hashlib
import logging
import time
from collections import OrderedDict

from app.config import Settings
from app.schemas import DiscoveryOutcome, Intent, ValidatedProfile
from app.services.deduplication_service import consolidate
from app.services.enrichment_service import EnrichmentService
from app.services.llm_service import StructuredLLM
from app.services.profile_extractor import validate_profile
from app.services.query_service import QueryService
from app.services.relevance_service import RelevanceService
from app.services.search_service import SearchService

logger = logging.getLogger(__name__)


class ProspectService:
    def __init__(self, llm: StructuredLLM, search: SearchService, settings: Settings) -> None:
        self.query = QueryService(llm)
        self.relevance = RelevanceService(llm)
        self.enrichment = EnrichmentService(llm, search, settings.enrichment_prospects)
        self.search = search
        self.settings = settings
        self.result_cache_allowed = (
            settings.search_provider != "brave" or settings.brave_storage_allowed
        )
        self.cache: OrderedDict[str, tuple[float, DiscoveryOutcome]] = OrderedDict()
        self.intent_cache: OrderedDict[str, tuple[float, Intent]] = OrderedDict()
        self.lock = asyncio.Lock()

    @staticmethod
    def cache_key(query: str) -> str:
        return hashlib.sha256(query.encode("utf-8")).hexdigest()

    def cached(self, key: str) -> DiscoveryOutcome | None:
        entry = self.cache.get(key)
        if entry is None or entry[0] <= time.monotonic():
            return None
        self.cache.move_to_end(key)
        return entry[1].model_copy(deep=True)

    async def discover(self, query: str) -> DiscoveryOutcome:
        key = self.cache_key(query)
        hit = self.cached(key)
        if hit is not None:
            return hit
        # Single-flight also bounds aggregate provider spend in this one-worker prototype.
        async with self.lock:
            now = time.monotonic()
            hit = self.cached(key)
            if hit is not None:
                return hit
            for cache in (self.cache, self.intent_cache):
                expired = [cache_key for cache_key, entry in cache.items() if entry[0] <= now]
                for cache_key in expired:
                    del cache[cache_key]
            cached_intent = self.intent_cache.get(key)
            if cached_intent:
                intent = cached_intent[1]
            else:
                intent = await self.query.understand(query)
                self.intent_cache[key] = (
                    time.monotonic() + self.settings.cache_ttl_seconds,
                    intent,
                )
                while len(self.intent_cache) > self.settings.cache_max_entries:
                    self.intent_cache.popitem(last=False)
            results, warnings = await self.search.discover(intent)
            profiles: list[ValidatedProfile] = []
            if results:
                extraction = await self.relevance.classify(intent, results)
                sources = {source.source_id: source for source in results}
                seen: set[int] = set()
                rejected = 0
                for claim in extraction.profiles:
                    source = sources.get(claim.source_id)
                    if source is None or claim.source_id in seen:
                        rejected += 1
                        continue
                    seen.add(claim.source_id)
                    validated = validate_profile(claim, source, intent)
                    if validated is not None:
                        profiles.append(validated)
                    else:
                        rejected += 1
                if rejected:
                    logger.info("evidence_claims_rejected count=%d", rejected)
            if profiles:
                warnings = [*warnings, *await self.enrichment.enrich(intent, profiles)]
            outcome = DiscoveryOutcome(
                profiles=profiles,
                prospects=consolidate(profiles, self.settings.max_prospects),
                warnings=warnings,
            )
            # Never cache incomplete platform coverage or failed provider calls.
            if not warnings and self.settings.cache_ttl_seconds and self.result_cache_allowed:
                self.cache[key] = (
                    time.monotonic() + self.settings.cache_ttl_seconds,
                    outcome.model_copy(deep=True),
                )
                while len(self.cache) > self.settings.cache_max_entries:
                    self.cache.popitem(last=False)
            return outcome
