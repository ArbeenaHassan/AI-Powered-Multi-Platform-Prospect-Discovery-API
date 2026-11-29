import asyncio
import logging
import secrets
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated, Any

import httpx
from fastapi import Depends, FastAPI, Request, Security
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.security import APIKeyHeader
from openai import AsyncOpenAI
from starlette.exceptions import HTTPException
from starlette.middleware.trustedhost import TrustedHostMiddleware

from app.config import Settings
from app.errors import DiscoveryError
from app.schemas import DiscoveryRequest, DiscoveryResponse, ErrorDetail, ErrorResponse
from app.security import AdmissionControl, RequestSafetyMiddleware
from app.services.gemini_service import GeminiService
from app.services.llm_service import LLMService
from app.services.prospect_service import ProspectService
from app.services.search_service import SearchService

logger = logging.getLogger(__name__)
api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)
ERROR_RESPONSES: dict[int | str, dict[str, Any]] = {
    status: {"model": ErrorResponse}
    for status in (400, 401, 408, 413, 415, 422, 429, 500, 502, 503, 504)
}
ERROR_RESPONSES[499] = {
    "model": ErrorResponse,
    "description": "Client closed request; discovery cancelled",
}


async def until_disconnected(request: Request) -> None:
    # The body is already consumed, so the next ASGI message is the client's disconnect.
    while (await request.receive())["type"] != "http.disconnect":
        continue


def get_service(request: Request) -> ProspectService:
    service: ProspectService = request.app.state.service
    return service


async def authenticate(
    request: Request, key: Annotated[str | None, Security(api_key_header)]
) -> None:
    settings: Settings = request.app.state.settings
    expected = settings.discovery_api_key.get_secret_value()
    if expected and (key is None or not secrets.compare_digest(key.encode(), expected.encode())):
        raise DiscoveryError("unauthorized", "A valid X-API-Key header is required", 401)


def error_response(request: Request, status: int, code: str, message: str) -> JSONResponse:
    payload = ErrorResponse(
        error=ErrorDetail(
            code=code,
            message=message,
            request_id=request.state.request_id,
        )
    )
    headers = {"Retry-After": "60"} if status == 429 else None
    return JSONResponse(payload.model_dump(mode="json"), status_code=status, headers=headers)


def create_app(settings: Settings | None = None) -> FastAPI:
    configuration = settings or Settings()

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        async with (
            httpx.AsyncClient(
                timeout=httpx.Timeout(15, connect=5),
                limits=httpx.Limits(max_connections=10, max_keepalive_connections=5),
                follow_redirects=False,
                trust_env=False,
            ) as search_client,
            httpx.AsyncClient(timeout=35, follow_redirects=False, trust_env=False) as gemini_client,
            AsyncOpenAI(
                api_key=configuration.openai_api_key.get_secret_value() or "not-configured",
                base_url="https://api.openai.com/v1",
                timeout=35,
                max_retries=1,
                http_client=httpx.AsyncClient(timeout=35, follow_redirects=False, trust_env=False),
            ) as llm_client,
        ):
            application.state.service = ProspectService(
                GeminiService(gemini_client, configuration)
                if configuration.llm_provider == "gemini"
                else LLMService(llm_client, configuration),
                SearchService(search_client, configuration),
                configuration,
            )
            yield

    application = FastAPI(
        title="AI-Powered Multi-Platform Prospect Discovery API",
        version="1.0.0",
        description=(
            "Discovers real prospects from a natural-language query across Google (websites), "
            "LinkedIn, X, YouTube, Instagram, Facebook, Threads, WhatsApp and Email using "
            "authorized search APIs. Every name, location and contact is quoted verbatim from "
            "a public source; nothing is generated or guessed. Authorize with X-API-Key."
        ),
        lifespan=lifespan,
        redoc_url=None,
    )
    application.state.settings = configuration
    admission = AdmissionControl(
        configuration.rate_limit_per_minute, configuration.max_active_requests
    )
    application.add_middleware(
        TrustedHostMiddleware,
        allowed_hosts=[host.strip() for host in configuration.allowed_hosts.split(",")],
    )
    application.add_middleware(RequestSafetyMiddleware)

    @application.exception_handler(DiscoveryError)
    async def discovery_error(request: Request, error: DiscoveryError) -> JSONResponse:
        logger.warning(
            "discovery_error code=%s request_id=%s", error.code, request.state.request_id
        )
        return error_response(request, error.status, error.code, error.message)

    @application.exception_handler(RequestValidationError)
    async def validation_error(request: Request, error: RequestValidationError) -> JSONResponse:
        return error_response(
            request, 422, "invalid_request", "Provide only a query string of 5-500 characters"
        )

    @application.exception_handler(HTTPException)
    async def http_error(request: Request, error: HTTPException) -> JSONResponse:
        return error_response(
            request, error.status_code, "http_error", "Request could not be handled"
        )

    @application.get("/health", include_in_schema=False)
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @application.post(
        "/prospect-discovery",
        response_model=DiscoveryResponse,
        dependencies=[Depends(authenticate)],
        responses=ERROR_RESPONSES,
    )
    async def discover(
        body: DiscoveryRequest,
        request: Request,
        service: Annotated[ProspectService, Depends(get_service)],
    ) -> DiscoveryResponse:
        if not configuration.providers_configured:
            raise DiscoveryError(
                "not_configured", "Configure selected LLM and search API credentials", 503
            )
        # Forwarded headers are not trusted by this application.
        client = request.client.host if request.client else "unknown"
        admission.enter(client)
        discovery = asyncio.create_task(service.discover(body.query))
        watcher = asyncio.create_task(until_disconnected(request))
        try:
            async with asyncio.timeout(configuration.request_timeout_seconds):
                done, _ = await asyncio.wait(
                    {discovery, watcher}, return_when=asyncio.FIRST_COMPLETED
                )
            if discovery not in done:
                raise DiscoveryError("client_disconnected", "Client closed the request", 499)
            outcome = discovery.result()
        except TimeoutError as error:
            raise DiscoveryError("discovery_timeout", "Discovery deadline exceeded", 504) from error
        finally:
            # Abandoned or timed-out requests must not keep consuming provider quota.
            for task in (discovery, watcher):
                if not task.done():
                    task.cancel()
            await asyncio.gather(discovery, watcher, return_exceptions=True)
            admission.leave()
        return DiscoveryResponse(
            query=body.query,
            total_prospects=len(outcome.prospects),
            prospects=outcome.prospects,
            warnings=outcome.warnings,
        )

    return application


app = create_app()
