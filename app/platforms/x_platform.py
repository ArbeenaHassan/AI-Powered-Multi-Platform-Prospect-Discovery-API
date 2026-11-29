from app.platforms.base import RESERVED, USER, ProfileAdapter
from app.schemas import Platform

ADAPTER = ProfileAdapter(
    Platform.X,
    ("x.com", "www.x.com", "twitter.com", "www.twitter.com"),
    rf"/{RESERVED}{USER}",
    "(site:x.com OR site:twitter.com)",
)
