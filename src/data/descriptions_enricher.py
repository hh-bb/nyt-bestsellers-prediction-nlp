"""Tramo 3: Enrich modeling_dataset with real book synopses (descriptions) from Open Library Works API."""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import Any

import pandas as pd
import requests

OL_SEARCH_URL = "https://openlibrary.org/search.json"
OL_BASE_URL = "https://openlibrary.org"


def _safe_key(text: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_-]+", "_", text)[:80]


def clean_description(raw_desc: Any) -> str:
    """Normalize Open Library work description (string or dict) into plain text."""
    if isinstance(raw_desc, dict):
        text = str(raw_desc.get("value") or "")
    elif isinstance(raw_desc, str):
        text = raw_desc
    else:
        return ""
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    text = re.sub(r"https?://\S+", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


class WorkDescriptionClient:
    """Fetches and caches Open Library work descriptions."""

    def __init__(
        self,
        works_cache_dir: Path | str = "data/raw/openlibrary_works",
        search_cache_dir: Path | str = "data/raw/openlibrary",
        sleep_seconds: float = 0.25,
        session: requests.Session | None = None,
    ) -> None:
        self.works_cache_dir = Path(works_cache_dir)
        self.works_cache_dir.mkdir(parents=True, exist_ok=True)
        self.search_cache_dir = Path(search_cache_dir)
        self.search_cache_dir.mkdir(parents=True, exist_ok=True)
        self.sleep_seconds = sleep_seconds
        self.session = session or requests.Session()
        self.session.headers.update({"User-Agent": "BestsellersDSProject/0.7 (research)"})

    def _resolve_work_key(self, title: str, author: str) -> str | None:
        cache_file = self.search_cache_dir / f"search_{_safe_key(f'{title}__{author}'.lower())}.json"
        if cache_file.exists():
            data = json.loads(cache_file.read_text(encoding="utf-8"))
            if isinstance(data, dict) and data.get("key"):
                return str(data["key"])

        try:
            resp = self.session.get(
                OL_SEARCH_URL,
                params={"title": title, "author": author, "limit": 1, "fields": "key"},
                timeout=12,
            )
            resp.raise_for_status()
            docs = resp.json().get("docs", [])
            if docs and docs[0].get("key"):
                return str(docs[0]["key"])
        except requests.RequestException:
            return None
        return None

    def get_description(self, title: str, author: str, work_key: str | None = None) -> str:
        wkey = work_key or self._resolve_work_key(title, author)
        if not wkey or not wkey.startswith("/works/"):
            return ""

        work_id = wkey.split("/")[-1]
        cache_file = self.works_cache_dir / f"{work_id}.json"
        if cache_file.exists():
            data = json.loads(cache_file.read_text(encoding="utf-8"))
            return clean_description(data.get("description"))

        try:
            resp = self.session.get(f"{OL_BASE_URL}{wkey}.json", timeout=12)
            if resp.status_code == 404:
                cache_file.write_text("{}", encoding="utf-8")
                return ""
            resp.raise_for_status()
            data = resp.json()
            cache_file.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
            if self.sleep_seconds > 0:
                time.sleep(self.sleep_seconds)
            return clean_description(data.get("description"))
        except requests.RequestException:
            return ""


def enrich_descriptions(
    input_path: Path | str = "data/processed/modeling_dataset.parquet",
    output_path: Path | str = "data/processed/modeling_dataset_nlp.parquet",
) -> pd.DataFrame:
    df = pd.read_parquet(input_path)
    client = WorkDescriptionClient()

    # Pre-index work keys from negatives cache if available
    neg_work_keys: dict[str, str] = {}
    neg_cache = Path("data/raw/openlibrary_negatives")
    if neg_cache.exists():
        for f in neg_cache.glob("fiction_adult_*.json"):
            for doc in json.loads(f.read_text(encoding="utf-8")):
                if doc.get("title") and doc.get("key"):
                    neg_work_keys[str(doc["title"]).strip().lower()] = str(doc["key"])

    descriptions: list[str] = []
    total = len(df)
    for idx, (_, row) in enumerate(df.iterrows(), start=1):
        if idx % 25 == 0 or idx == total:
            print(f"Fetching synopsis {idx}/{total}: {str(row['title'])[:40]}", flush=True)
        wkey = neg_work_keys.get(str(row["title"]).strip().lower())
        desc = client.get_description(str(row["title"]), str(row["author"]), work_key=wkey)
        descriptions.append(desc)

    df["work_description"] = descriptions
    df["has_description"] = df["work_description"].str.len() >= 40

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    df.to_csv(out.with_suffix(".csv"), index=False)

    cov = df.groupby("is_bestseller")["has_description"].mean().to_dict()
    print(f"\n--- Description Coverage Audit ---")
    print(f"Non-bestsellers (0) with synopsis: {cov.get(0, 0.0):.1%}")
    print(f"Bestsellers (1)     with synopsis: {cov.get(1, 0.0):.1%}")
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Tramo 3: Enrich dataset with book synopses from Open Library.")
    parser.add_argument("--input", type=str, default="data/processed/modeling_dataset.parquet")
    parser.add_argument("--output", type=str, default="data/processed/modeling_dataset_nlp.parquet")
    args = parser.parse_args()
    enrich_descriptions(input_path=args.input, output_path=args.output)


if __name__ == "__main__":
    main()
