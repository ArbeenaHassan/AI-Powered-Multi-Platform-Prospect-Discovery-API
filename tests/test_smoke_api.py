from unittest.mock import AsyncMock

import httpx
import pytest
from pydantic import SecretStr

from app.config import Settings
from app.main import create_app
from scripts.smoke_api import verify_api


@pytest.mark.parametrize("require_auth", [False, True])
async def test_smoke_check_executes_against_real_application(require_auth: bool) -> None:
    settings = Settings(
        _env_file=None,
        gemini_api_key=SecretStr("ci-placeholder-not-a-real-key"),
        tavily_api_key=SecretStr("ci-placeholder-not-a-real-key"),
    )
    if require_auth:
        settings = Settings(
            _env_file=None,
            environment="production",
            discovery_api_key=SecretStr("a" * 32),
            gemini_api_key=SecretStr("ci-placeholder-not-a-real-key"),
            tavily_api_key=SecretStr("ci-placeholder-not-a-real-key"),
        )
    application = create_app(settings)
    async with application.router.lifespan_context(application):
        discovery = AsyncMock(side_effect=AssertionError("Smoke checks must not invoke discovery"))
        application.state.service.discover = discovery
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=application), base_url="http://localhost"
        ) as client:
            await verify_api(client, require_auth)
        discovery.assert_not_awaited()
