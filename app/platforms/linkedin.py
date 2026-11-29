import re
from dataclasses import dataclass

from app.platforms.base import USER, ProfileAdapter
from app.schemas import Intent, Platform


@dataclass(frozen=True)
class LinkedInAdapter(ProfileAdapter):
    def matches_host(self, host: str | None) -> bool:
        # Regional public hosts such as uk.linkedin.com serve the same profiles.
        return super().matches_host(host) or bool(
            host and re.fullmatch(r"[a-z]{2}\.linkedin\.com", host)
        )

    def filter_for(self, intent: Intent) -> str:
        return "site:linkedin.com/in" if intent.target_type == "individual" else self.search_filter


ADAPTER = LinkedInAdapter(
    Platform.LINKEDIN,
    ("linkedin.com", "www.linkedin.com"),
    rf"/(?:in|company)/{USER}",
    "site:linkedin.com",
)
