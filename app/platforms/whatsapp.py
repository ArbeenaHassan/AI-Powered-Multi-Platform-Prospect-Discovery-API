from app.platforms.base import ProfileAdapter
from app.schemas import Platform

# Discovers published click-to-chat links. WhatsApp URLs are contacts, never identities;
# links are only attached to a prospect whose indexed text explicitly publishes them.
ADAPTER = ProfileAdapter(
    Platform.WHATSAPP,
    ("wa.me", "api.whatsapp.com"),
    r"/(?:[1-9][0-9]{6,14}|send)",
    '"WhatsApp" contact',
)
