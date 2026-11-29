import re
from dataclasses import dataclass
from urllib.parse import urlsplit

from app.schemas import Intent, Platform

USER = r"[A-Za-z0-9_.-]{1,100}"
RESERVED = (
    r"(?!(?:login|signup|accounts|explore|search|reels|stories|p|reel|watch|"
    r"groups|events|posts|share|hashtag|intent|home|i|help|about|privacy|terms)(?:/|$))"
)


@dataclass(frozen=True)
class ProfileAdapter:
    """One platform's discovery query and public-profile URL rules."""

    platform: Platform
    hosts: tuple[str, ...]
    path_pattern: str
    search_filter: str

    def matches_host(self, host: str | None) -> bool:
        return host in self.hosts

    def accepts(self, url: str) -> bool:
        parsed = urlsplit(url)
        return self.matches_host(parsed.hostname) and bool(
            re.fullmatch(self.path_pattern, parsed.path.rstrip("/"), flags=re.IGNORECASE)
        )

    def filter_for(self, intent: Intent) -> str:
        return self.search_filter

    def search_query(self, intent: Intent, site_filter: bool = True) -> str:
        parts = [
            intent.interest,
            intent.audience,
            intent.location.city,
            intent.location.state,
            intent.location.country,
        ]
        # Strip query operators from LLM-derived phrases; adapters alone control site filters.
        words: list[str] = []
        for word in " ".join(re.sub(r"[^\w\s-]", " ", part) for part in parts if part).split():
            if word.casefold() not in {existing.casefold() for existing in words}:
                words.append(word)
        phrase = " ".join(words)[:300]
        # Providers with native domain filtering get the plain phrase; operators can dilute it.
        if not site_filter and self.search_filter.lstrip("(").startswith("site:"):
            return phrase
        return f"{phrase} {self.filter_for(intent)}".strip()
