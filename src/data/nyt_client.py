"""Client for New York Times Books API v3 (post-May 2025 overview schema)."""

from __future__ import annotations

import json
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import requests

NYT_OVERVIEW_URL = "https://api.nytimes.com/svc/books/v3/lists/overview.json"


class NYTBooksClient:
    """Fetches and caches weekly NYT Best Sellers overview snapshots."""

    def __init__(
        self,
        api_key: str,
        cache_dir: Path | str = "data/raw/nyt",
        sleep_seconds: float = 6.5,
        session: requests.Session | None = None,
    ) -> None:
        if not api_key or not api_key.strip():
            raise ValueError("NYT_API_KEY is required.")
        self.api_key = api_key.strip()
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.sleep_seconds = sleep_seconds
        self.session = session or requests.Session()

    def _cache_path(self, published_date: str | None) -> Path:
        key = published_date or "latest"
        return self.cache_dir / f"overview_{key}.json"

    def fetch_overview(
        self,
        published_date: str | None = None,
        use_cache: bool = True,
        max_retries: int = 3,
    ) -> dict[str, Any]:
        """Fetch a single overview snapshot (all lists for a given week)."""
        cache_file = self._cache_path(published_date)
        if use_cache and published_date and cache_file.exists():
            return json.loads(cache_file.read_text(encoding="utf-8"))

        params: dict[str, str] = {"api-key": self.api_key}
        if published_date:
            params["published_date"] = published_date

        last_exc: Exception | None = None
        for attempt in range(max_retries):
            resp = self.session.get(NYT_OVERVIEW_URL, params=params, timeout=30)
            if resp.status_code == 429:
                wait = max(self.sleep_seconds * (attempt + 2), 15.0)
                time.sleep(wait)
                last_exc = requests.HTTPError("429 Too Many Requests", response=resp)
                continue
            resp.raise_for_status()
            payload = resp.json()

            actual_date = payload.get("results", {}).get("published_date") or published_date or "latest"
            target_cache = self._cache_path(actual_date)
            target_cache.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            return payload

        if last_exc:
            raise last_exc
        raise RuntimeError("Failed to fetch NYT overview.")

    def walk_snapshots(
        self,
        snapshots: int = 12,
        step_weeks: int = 4,
        start_date: str | None = None,
    ) -> list[dict[str, Any]]:
        """Collect multiple historical overview snapshots walking backwards in time."""
        collected: list[dict[str, Any]] = []
        current_date = start_date

        for i in range(snapshots):
            payload = self.fetch_overview(published_date=current_date)
            collected.append(payload)

            results = payload.get("results", {})
            pub_date_str = results.get("published_date")
            if not pub_date_str:
                break

            if step_weeks == 1:
                next_date = results.get("previous_published_date")
            else:
                dt = datetime.strptime(pub_date_str, "%Y-%m-%d")
                next_date = (dt - timedelta(weeks=step_weeks)).strftime("%Y-%m-%d")

            if not next_date or next_date == current_date:
                break
            current_date = next_date

            # Sleep only when we are going to make another potential network call
            if i < snapshots - 1 and not self._cache_path(current_date).exists():
                time.sleep(self.sleep_seconds)

        return collected


def parse_overview_records(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Flatten a NYT overview JSON payload into tabular book-appearance records."""
    results = payload.get("results", {})
    published_date = results.get("published_date")
    rows: list[dict[str, Any]] = []

    for lst in results.get("lists", []):
        list_name = lst.get("list_name")
        list_encoded = lst.get("list_name_encoded")
        updated = lst.get("updated")
        for book in lst.get("books", []):
            rows.append(
                {
                    "published_date": published_date,
                    "published_year": int(published_date[:4]) if published_date else None,
                    "list_name": list_name,
                    "list_name_encoded": list_encoded,
                    "list_cadence": updated,
                    "rank": book.get("rank"),
                    "weeks_on_list": book.get("weeks_on_list"),
                    "title": (book.get("title") or "").strip(),
                    "author": (book.get("author") or "").strip(),
                    "publisher": (book.get("publisher") or "").strip(),
                    "primary_isbn13": (book.get("primary_isbn13") or "").strip(),
                    "primary_isbn10": (book.get("primary_isbn10") or "").strip(),
                    "description": (book.get("description") or "").strip(),
                }
            )
    return rows
