import argparse
import asyncio
import time

import httpx

from app.schemas import ErrorResponse


async def verify_api(client: httpx.AsyncClient, require_auth: bool) -> None:
    health = await client.get("/health")
    health.raise_for_status()
    if health.json() != {"status": "ok"}:
        raise ValueError("Unexpected process-health response")
    docs = await client.get("/docs")
    docs.raise_for_status()
    if "swagger-ui" not in docs.text:
        raise ValueError("Swagger documentation did not render")
    schema = await client.get("/openapi.json")
    schema.raise_for_status()
    operation = schema.json()["paths"]["/prospect-discovery"]["post"]
    if operation["security"] != [{"APIKeyHeader": []}]:
        raise ValueError("Discovery authentication is missing from OpenAPI")
    response = await client.post("/prospect-discovery", json={"query": ""})
    expected_status = 401 if require_auth else 422
    expected_code = "unauthorized" if require_auth else "invalid_request"
    if response.status_code != expected_status:
        raise ValueError(f"Expected HTTP {expected_status}, received {response.status_code}")
    error = ErrorResponse.model_validate(response.json())
    if error.error.code != expected_code:
        raise ValueError("Unexpected discovery error category")
    if error.error.request_id != response.headers.get("x-request-id"):
        raise ValueError("Error request ID does not match its header")
    if response.headers.get("cache-control") != "no-store":
        raise ValueError("Prospect responses must not be cached by intermediaries")
    if response.headers.get("x-content-type-options") != "nosniff":
        raise ValueError("Response is missing its content-type safety header")


async def main() -> None:
    parser = argparse.ArgumentParser(
        description="Verify a fresh server without invoking external discovery providers."
    )
    parser.add_argument("--base-url", default="http://127.0.0.1:4000")
    parser.add_argument("--require-auth", action="store_true")
    parser.add_argument("--wait-seconds", type=float, default=30)
    args = parser.parse_args()
    if not 0 < args.wait_seconds <= 120:
        parser.error("--wait-seconds must be greater than zero and at most 120")
    deadline = time.monotonic() + args.wait_seconds
    async with httpx.AsyncClient(
        base_url=args.base_url, timeout=5, trust_env=False, follow_redirects=False
    ) as client:
        while True:
            try:
                health = await client.get("/health")
                health.raise_for_status()
                break
            except (httpx.ConnectError, httpx.ConnectTimeout) as error:
                if time.monotonic() >= deadline:
                    raise TimeoutError(
                        "Server did not become reachable before its deadline"
                    ) from error
                await asyncio.sleep(0.5)
        await verify_api(client, args.require_auth)
    print("API smoke check passed: health, Swagger, OpenAPI, safe errors and authentication")


if __name__ == "__main__":
    asyncio.run(main())
