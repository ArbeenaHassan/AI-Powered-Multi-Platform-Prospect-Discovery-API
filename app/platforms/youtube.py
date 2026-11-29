from app.platforms.base import USER, ProfileAdapter
from app.schemas import Platform

ADAPTER = ProfileAdapter(
    Platform.YOUTUBE,
    ("youtube.com", "www.youtube.com"),
    rf"/(?:@{USER}|channel/UC[A-Za-z0-9_-]{{22}}|(?:c|user)/{USER})",
    "site:youtube.com",
)
