from app.platforms.base import ProfileAdapter
from app.schemas import Platform

# Google is a discovery source: general web results become subject websites labelled
# "Google"; search-engine result pages themselves are rejected by the registry.
ADAPTER = ProfileAdapter(Platform.GOOGLE, (), r"", "")

SEARCH_ENGINE_HOSTS = frozenset(
    {"google.com", "www.google.com", "bing.com", "www.bing.com", "search.brave.com"}
)

# Third-party directories, people-search and contact-data brokers compile records about
# people; they are not the subject's own profile or website and are never returned.
DIRECTORY_DOMAINS = frozenset(
    {
        "rocketreach.co",
        "theorg.com",
        "zoominfo.com",
        "apollo.io",
        "contactout.com",
        "signalhire.com",
        "lusha.com",
        "crunchbase.com",
        "f6s.com",
        "spokeo.com",
        "whitepages.com",
        "truepeoplesearch.com",
        "peoplefinders.com",
        "beenverified.com",
        "radaris.com",
        "idcrawl.com",
        "clustrmaps.com",
        "wikipedia.org",
        "scribd.com",
        "yelp.com",
        "tripadvisor.com",
        "glassdoor.com",
        "indeed.com",
        "dnb.com",
        "bloomberg.com",
        "pitchbook.com",
        "connectively.us",
        "muckrack.com",
    }
)


def is_directory(host: str) -> bool:
    return any(host == domain or host.endswith("." + domain) for domain in DIRECTORY_DOMAINS)
