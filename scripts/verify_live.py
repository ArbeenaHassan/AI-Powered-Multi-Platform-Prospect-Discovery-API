import argparse
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import httpx

from app.config import Settings
from app.schemas import DiscoveryResponse, ErrorResponse

QUERIES = [
    "Football lovers in Washington DC in USA",
    "Digital marketing agency owners in New York USA",
    "Startup founders in London UK",
    "Cricket lovers in Ahmedabad India",
    "Restaurant owners in Dubai UAE",
]


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Capture genuine live API responses, never fixtures."
    )
    parser.add_argument("--base-url", default="http://localhost:4000")
    parser.add_argument("--output", type=Path, default=Path("evidence"))
    args = parser.parse_args()
    settings = Settings()
    if settings.search_provider == "brave" and not settings.brave_storage_allowed:
        raise ValueError(
            "Brave evidence capture requires storage rights and BRAVE_STORAGE_ALLOWED=true"
        )
    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    directory = args.output / run_id
    directory.mkdir(parents=True, exist_ok=False)
    key = settings.discovery_api_key.get_secret_value()
    headers = {"X-API-Key": key} if key else {}
    records: list[dict[str, object]] = []
    failed = False
    with httpx.Client(timeout=310, trust_env=False, follow_redirects=False) as client:
        health = client.get(args.base_url.rstrip("/") + "/health")
        health.raise_for_status()
        for index, query in enumerate(QUERIES, 1):
            started = time.monotonic()
            response = client.post(
                args.base_url.rstrip("/") + "/prospect-discovery",
                json={"query": query},
                headers=headers,
            )
            seconds = round(time.monotonic() - started, 3)
            payload = response.json()
            if response.is_success:
                validated = DiscoveryResponse.model_validate(payload)
                if validated.query != query or validated.total_prospects != len(
                    validated.prospects
                ):
                    raise ValueError("Live response violated query/count contract")
                status = (
                    "partial"
                    if validated.warnings
                    else ("results" if validated.prospects else "no_supported_matches")
                )
                if validated.warnings:
                    failed = True
            else:
                ErrorResponse.model_validate(payload)
                status = "failed"
                failed = True
            (directory / f"query-{index}.json").write_text(
                json.dumps(payload, indent=2, ensure_ascii=True) + "\n", encoding="utf-8"
            )
            records.append(
                {
                    "query": query,
                    "http_status": response.status_code,
                    "seconds": seconds,
                    "status": status,
                    "request_id": response.headers.get("x-request-id"),
                    "response_file": f"query-{index}.json",
                }
            )
            print(f"Query {index}: HTTP {response.status_code}, {status}, {seconds}s")
    report = {
        "captured_at": datetime.now(UTC).isoformat(),
        "base_url": args.base_url,
        "data_kind": "actual live API responses; not mocked",
        "records": records,
        "note": (
            "Empty results are not proof of complete platform coverage. "
            "Manually inspect returned profiles before submission. "
            "Warm-cache latency must not be presented as cold discovery latency."
        ),
    }
    (directory / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved genuine responses to {directory}. Review before publishing personal data.")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
