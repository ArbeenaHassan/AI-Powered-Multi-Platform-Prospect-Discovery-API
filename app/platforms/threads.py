from app.platforms.base import USER, ProfileAdapter
from app.schemas import Platform

ADAPTER = ProfileAdapter(
    Platform.THREADS,
    ("threads.net", "www.threads.net", "threads.com", "www.threads.com"),
    rf"/@{USER}",
    "(site:threads.net OR site:threads.com)",
)
