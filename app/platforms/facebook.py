import re
from dataclasses import dataclass
from urllib.parse import urlsplit

from app.platforms.base import RESERVED, USER, ProfileAdapter
from app.schemas import Platform


@dataclass(frozen=True)
class FacebookAdapter(ProfileAdapter):
    def accepts(self, url: str) -> bool:
        parsed = urlsplit(url)
        path = parsed.path.rstrip("/")
        if path == "/profile.php":
            # Numeric-ID profiles are only identifiable with exactly one id parameter.
            return self.matches_host(parsed.hostname) and bool(
                re.fullmatch(r"id=[0-9]+", parsed.query)
            )
        first = path.lstrip("/").split("/")[0].casefold()
        # story.php, permalink.php, photo.php and similar endpoints are content, not profiles.
        if first.endswith(".php") or first in CONTENT_PATHS:
            return False
        return super().accepts(url)


CONTENT_PATHS = frozenset(
    {
        "photo",
        "photos",
        "marketplace",
        "gaming",
        "sharer",
        "plugins",
        "dialog",
        "media",
        "settings",
        "notes",
        "videos",
        "live",
        "fundraisers",
        "business",
        "ads",
        "pg",
    }
)


ADAPTER = FacebookAdapter(
    Platform.FACEBOOK,
    ("facebook.com", "www.facebook.com", "m.facebook.com"),
    rf"/(?:{RESERVED}{USER}|people/{USER}/[0-9]+)",
    "site:facebook.com",
)
