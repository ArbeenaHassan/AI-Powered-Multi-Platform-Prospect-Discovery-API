import asyncio
import json
from collections.abc import Sequence
from unittest.mock import AsyncMock

import pytest
from pydantic import SecretStr
from starlette.types import Message, Receive, Scope, Send

from app.config import Settings
from app.main import create_app
from app.schemas import DiscoveryOutcome
from app.security import RequestSafetyMiddleware


async def body_check(chunks: Sequence[bytes], limit: int) -> tuple[list[Message], bytes]:
    messages = [
        {"type": "http.request", "body": chunk, "more_body": index < len(chunks) - 1}
        for index, chunk in enumerate(chunks)
    ]
    responses: list[Message] = []
    received = b""

    async def receive() -> Message:
        return messages.pop(0) if messages else {"type": "http.disconnect"}

    async def send(message: Message) -> None:
        responses.append(message)

    async def application(scope: Scope, app_receive: Receive, app_send: Send) -> None:
        nonlocal received
        message = await app_receive()
        received = message["body"]
        await app_send({"type": "http.response.start", "status": 200, "headers": []})
        await app_send({"type": "http.response.body", "body": b"ok"})

    scope: Scope = {
        "type": "http",
        "method": "POST",
        "path": "/prospect-discovery",
        "headers": [(b"content-type", b"application/json")],
    }
    await RequestSafetyMiddleware(application, max_body=limit)(scope, receive, send)
    return responses, received


@pytest.mark.parametrize("chunks", [[b"1234", b"5678"], [b"123456789"], [b"1", b"23456789"]])
async def test_streaming_body_rejected_before_endpoint(chunks: list[bytes]) -> None:
    responses, received = await body_check(chunks, 7)
    assert responses[0]["status"] == 413
    assert received == b""


async def test_body_at_exact_limit_replayed_once() -> None:
    responses, received = await body_check([b"12", b"345"], 5)
    assert responses[0]["status"] == 200
    assert received == b"12345"


async def test_client_disconnect_cancels_discovery_and_releases_capacity() -> None:
    settings = Settings(
        _env_file=None,
        gemini_api_key=SecretStr("placeholder"),
        tavily_api_key=SecretStr("placeholder"),
        max_active_requests=1,
    )
    application = create_app(settings)
    cancelled = asyncio.Event()
    started = asyncio.Event()

    async def never_finishes(_: str) -> DiscoveryOutcome:
        started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancelled.set()
            raise
        raise AssertionError("unreachable")

    body = json.dumps({"query": "Startup founders in London UK"}).encode()

    async def call(disconnect: bool) -> list[Message]:
        sent: list[Message] = []
        delivered = False

        async def receive() -> Message:
            nonlocal delivered
            if not delivered:
                delivered = True
                return {"type": "http.request", "body": body, "more_body": False}
            if disconnect:
                await started.wait()
                return {"type": "http.disconnect"}
            await asyncio.Event().wait()
            raise AssertionError("unreachable")

        async def send(message: Message) -> None:
            sent.append(message)

        scope: Scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": "/prospect-discovery",
            "raw_path": b"/prospect-discovery",
            "query_string": b"",
            "headers": [(b"host", b"localhost"), (b"content-type", b"application/json")],
            "client": ("127.0.0.1", 1234),
            "server": ("127.0.0.1", 4000),
        }
        await asyncio.wait_for(application(scope, receive, send), 5)
        return sent

    async with application.router.lifespan_context(application):
        application.state.service.discover = AsyncMock(side_effect=never_finishes)
        await call(disconnect=True)
        assert cancelled.is_set()
        application.state.service.discover = AsyncMock(
            return_value=DiscoveryOutcome(profiles=[], prospects=[], warnings=[])
        )
        sent = await call(disconnect=False)
        assert sent[0]["status"] == 200
