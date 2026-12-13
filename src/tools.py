from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

import httpx
from dotenv import load_dotenv
from langchain_core.tools import tool

load_dotenv()

CACHE_DIR = Path(".cache/adzuna")

COUNTRY_CURRENCIES = {
    "in": "INR",
    "us": "USD",
    "gb": "GBP",
    "ca": "CAD",
    "au": "AUD",
    "de": "EUR",
    "fr": "EUR",
    "nl": "EUR",
    "sg": "SGD",
}

SUPPORTED_COUNTRIES = set(COUNTRY_CURRENCIES.keys())


def _cache_path(params: dict[str, Any], country_code: str, page: int) -> Path:
    key_payload = json.dumps(
        {
            "country": country_code,
            "page": page,
            "what": params.get("what", "").strip().lower(),
            "where": params.get("where", "").strip().lower(),
            "results_per_page": params.get("results_per_page"),
            "max_days_old": params.get("max_days_old"),
        },
        sort_keys=True,
    )
    digest = hashlib.sha256(key_payload.encode("utf-8")).hexdigest()[:16]
    return CACHE_DIR / f"{country_code}_{digest}.json"


@tool
def search_adzuna_jobs(
    what: str,
    where: str = "",
    country: str = "us",
    page: int = 1,
    results_per_page: int = 50,
    max_days_old: int = 30,
) -> dict[str, Any]:
    """
    Search live job postings from the Adzuna Jobs API with local caching and retry handling.

    Args:
        what: Job title or keywords (e.g., "Data Analyst", "Backend Engineer").
        where: City, state, or region (e.g., "Bangalore", "Austin, TX"). Optional.
        country: 2-letter lowercase country code (e.g., "in", "us", "gb").
        page: 1-indexed page number.
        results_per_page: Number of postings per page (max 50).
        max_days_old: Maximum age of job postings in days.
    """
    app_id = os.getenv("ADZUNA_APP_ID")
    app_key = os.getenv("ADZUNA_APP_KEY")
    if not app_id or not app_key:
        return {
            "status": "error",
            "error": "Missing ADZUNA_APP_ID or ADZUNA_APP_KEY in environment.",
            "total_available": 0,
            "postings": [],
        }

    country_code = country.strip().lower()
    if country_code not in SUPPORTED_COUNTRIES:
        return {
            "status": "error",
            "error": f"Unsupported Adzuna country code '{country_code}'. Supported: {sorted(SUPPORTED_COUNTRIES)}",
            "total_available": 0,
            "postings": [],
        }

    query_params: dict[str, Any] = {
        "what": what.strip(),
        "results_per_page": min(max(1, results_per_page), 50),
        "max_days_old": max(1, max_days_old),
    }
    if where.strip():
        query_params["where"] = where.strip()

    # Check local cache first so repeated dev runs don't waste API quota
    cache_file = _cache_path(query_params, country_code, max(1, page))
    if cache_file.exists():
        cached = json.loads(cache_file.read_text(encoding="utf-8"))
        cached["cached"] = True
        return cached

    url = f"https://api.adzuna.com/v1/api/jobs/{country_code}/search/{max(1, page)}"
    request_params = {
        **query_params,
        "app_id": app_id,
        "app_key": app_key,
        "content-type": "application/json",
    }
    currency = COUNTRY_CURRENCIES.get(country_code, "USD")

    last_error = ""
    for attempt in range(3):
        try:
            with httpx.Client(timeout=15.0) as client:
                resp = client.get(url, params=request_params)

            if resp.status_code == 200:
                data = resp.json()
                raw_results = data.get("results", [])
                normalized = [
                    {
                        "job_id": str(item.get("id", "")),
                        "title": item.get("title", "Untitled").strip(),
                        "company": (item.get("company") or {}).get("display_name", "Unknown"),
                        "location": (item.get("location") or {}).get(
                            "display_name", where or country_code.upper()
                        ),
                        "created_at": item.get("created"),
                        "salary_min": item.get("salary_min"),
                        "salary_max": item.get("salary_max"),
                        "salary_is_predicted": str(item.get("salary_is_predicted", "0")) == "1",
                        "currency": currency,
                        "description": (item.get("description") or "").strip(),
                        "url": item.get("redirect_url", ""),
                    }
                    for item in raw_results
                ]
                result = {
                    "status": "ok",
                    "cached": False,
                    "total_available": data.get("count", len(normalized)),
                    "returned_count": len(normalized),
                    "postings": normalized,
                }
                CACHE_DIR.mkdir(parents=True, exist_ok=True)
                cache_file.write_text(json.dumps(result, indent=2), encoding="utf-8")
                return result

            if resp.status_code in (429, 500, 502, 503, 504):
                last_error = f"HTTP {resp.status_code}: transient API error"
                time.sleep(1.5 * (attempt + 1))
                continue

            return {
                "status": "error",
                "error": f"Adzuna API returned HTTP {resp.status_code}: {resp.text[:200]}",
                "total_available": 0,
                "postings": [],
            }

        except httpx.TimeoutException:
            last_error = "Adzuna API request timed out"
            time.sleep(1.0 * (attempt + 1))
        except httpx.RequestError as exc:
            last_error = f"Network error calling Adzuna: {exc}"
            time.sleep(1.0 * (attempt + 1))

    return {
        "status": "error",
        "error": last_error or "Unknown error calling Adzuna API",
        "total_available": 0,
        "postings": [],
    }