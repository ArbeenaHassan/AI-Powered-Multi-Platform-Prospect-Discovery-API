from app.platforms.base import RESERVED, USER, ProfileAdapter
from app.schemas import Platform

ADAPTER = ProfileAdapter(
    Platform.INSTAGRAM,
    ("instagram.com", "www.instagram.com"),
    rf"/{RESERVED}{USER}",
    "site:instagram.com",
)
