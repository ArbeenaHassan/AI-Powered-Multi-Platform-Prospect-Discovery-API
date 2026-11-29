import asyncio
import logging
import time
import uuid
from collections import OrderedDict, deque

from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.errors import DiscoveryError
from app.schemas import ErrorDetail, ErrorResponse

logger = logging.getLogger(__name__)


class RequestSafetyMiddleware:
    def __init__(self, app: ASGIApp, max_body: int = 4096) -> None:
        self.app = app
        self.max_body = max_body

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        request_id = uuid.uuid4().hex
        scope.setdefault("state", {})["request_id"] = request_id
        response_started = False

        async def safe_send(message: Message) -> None:
            nonlocal response_started
            if message["type"] == "http.response.start":
                response_started = True
                headers = list(message.get("headers", []))
                headers += [
                    (b"x-request-id", request_id.encode()),
                    (b"x-content-type-options", b"nosniff"),
                    (b"cache-control", b"no-store"),
                    (b"referrer-policy", b"no-referrer"),
                ]
                message["headers"] = headers
            await send(message)

        async def guarded_app(app_receive: Receive) -> None:
            try:
                await self.app(scope, app_receive, safe_send)
            except Exception as error:
                logger.error(
                    "unexpected_error type=%s request_id=%s", type(error).__name__, request_id
                )
                if response_started:
                    raise
                payload = ErrorResponse(
                    error=ErrorDetail(
                        code="internal_error",
                        message="Unexpected internal error",
                        request_id=request_id,
                    )
                )
                response = JSONResponse(payload.model_dump(mode="json"), status_code=500)
                await response(scope, app_receive, safe_send)

        if scope["method"] == "POST" and scope["path"] == "/prospect-discovery":
            names = [name.lower() for name, _ in scope["headers"]]
            # Parsers disagree on which duplicate wins; ambiguity is rejected outright.
            if names.count(b"content-type") > 1 or names.count(b"content-encoding") > 1:
                await self.reject(scope, receive, safe_send, request_id, 400, "duplicate_header")
                return
            headers = dict(scope["headers"])
            content_type = headers.get(b"content-type", b"").split(b";", 1)[0].strip()
            if content_type != b"application/json":
                await self.reject(
                    scope, receive, safe_send, request_id, 415, "unsupported_media_type"
                )
                return
            if headers.get(b"content-encoding", b"identity") != b"identity":
                await self.reject(
                    scope, receive, safe_send, request_id, 415, "unsupported_encoding"
                )
                return
            body = bytearray()
            try:
                async with asyncio.timeout(10):
                    while True:
                        message = await receive()
                        if message["type"] == "http.disconnect":
                            return
                        chunk = message.get("body", b"")
                        if len(body) + len(chunk) > self.max_body:
                            await self.reject(
                                scope, receive, safe_send, request_id, 413, "body_too_large"
                            )
                            return
                        body.extend(chunk)
                        if not message.get("more_body", False):
                            break
            except TimeoutError:
                await self.reject(scope, receive, safe_send, request_id, 408, "body_timeout")
                return
            consumed = False

            async def buffered_receive() -> Message:
                nonlocal consumed
                if not consumed:
                    consumed = True
                    return {"type": "http.request", "body": bytes(body), "more_body": False}
                return await receive()

            await guarded_app(buffered_receive)
        else:
            await guarded_app(receive)

    @staticmethod
    async def reject(
        scope: Scope, receive: Receive, send: Send, request_id: str, status: int, code: str
    ) -> None:
        response = JSONResponse(
            {
                "success": False,
                "error": {
                    "code": code,
                    "message": "Request body rejected",
                    "request_id": request_id,
                },
            },
            status_code=status,
        )
        await response(scope, receive, send)


class AdmissionControl:
    def __init__(self, per_minute: int, max_active: int) -> None:
        self.per_minute = per_minute
        self.max_active = max_active
        self.clients: OrderedDict[str, deque[float]] = OrderedDict()
        self.active = 0

    def enter(self, client: str) -> None:
        now = time.monotonic()
        expired = [
            key for key, values in self.clients.items() if not values or values[-1] <= now - 60
        ]
        for key in expired:
            del self.clients[key]
        if client not in self.clients and len(self.clients) >= 1000:
            raise DiscoveryError("rate_limited", "Rate limiter capacity reached; try later", 429)
        window = self.clients.setdefault(client, deque())
        while window and window[0] <= now - 60:
            window.popleft()
        if len(window) >= self.per_minute:
            raise DiscoveryError("rate_limited", "Request rate limit exceeded", 429)
        window.append(now)
        if self.active >= self.max_active:
            raise DiscoveryError("busy", "Discovery capacity reached; retry later", 429)
        self.active += 1

    def leave(self) -> None:
        self.active -= 1
