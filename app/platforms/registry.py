from urllib.parse import urlsplit, urlunsplit

from app.platforms import (
    email,
    facebook,
    google,
    instagram,
    linkedin,
    threads,
    whatsapp,
    x_platform,
    youtube,
)
from app.platforms.base import ProfileAdapter
from app.schemas import Platform

# Order is the round-robin order used when interleaving search results. To add a
# platform, create a module exposing ADAPTER and register it here.
ADAPTERS: tuple[ProfileAdapter, ...] = (
    google.ADAPTER,
    linkedin.ADAPTER,
    x_platform.ADAPTER,
    youtube.ADAPTER,
    instagram.ADAPTER,
    facebook.ADAPTER,
    threads.ADAPTER,
    whatsapp.ADAPTER,
    email.ADAPTER,
)


def profile_platform(url: str) -> Platform | None:
    parsed = urlsplit(url)
    for adapter in ADAPTERS:
        if adapter.hosts and adapter.matches_host(parsed.hostname):
            return adapter.platform if adapter.accepts(url) else None
    # Do not disguise non-profile URLs on known platform subdomains as generic websites.
    host = parsed.hostname or ""
    roots = [root.removeprefix("www.") for adapter in ADAPTERS for root in adapter.hosts]
    if any(host == root or host.endswith("." + root) for root in roots):
        return None
    if host in google.SEARCH_ENGINE_HOSTS or google.is_directory(host):
        return None
    return Platform.GOOGLE


def canonical_url(url: str) -> str:
    """Drop display/tracking parameters from social profile URLs (e.g. ?hl=en)."""
    parsed = urlsplit(url)
    for adapter in ADAPTERS:
        if adapter.hosts and adapter.matches_host(parsed.hostname):
            keep_query = adapter.platform == Platform.WHATSAPP or (
                adapter.platform == Platform.FACEBOOK and parsed.path.rstrip("/") == "/profile.php"
            )
            if keep_query:
                return url
            return urlunsplit((parsed.scheme, parsed.netloc, parsed.path, "", ""))
    return url


def profile_identity_key(url: str) -> str:
    platform = profile_platform(url)
    if platform is None or platform in {Platform.GOOGLE, Platform.WHATSAPP}:
        return url
    parsed = urlsplit(url)
    # Only registered social-domain aliases share identity. Preserve profile IDs,
    # query parameters and path case; never rewrite the source URL returned to users.
    return f"{platform.value}:{parsed.path.rstrip('/')}?{parsed.query}"
