"""External buying-search adapter for the fashion-store environment."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any

try:
    from ..models import BuyingSearchResult
except ImportError:  # pragma: no cover - supports direct module imports
    from models import BuyingSearchResult

DEFAULT_ETA_DAYS = 3
DEFAULT_BUYING_SEARCH_BASE_URL = "https://fashion-mcp-875220715838.europe-west1.run.app"
LOCAL_BASE_URL_VALUES = {"local", "none", "off", "false"}


@dataclass
class BuyingSearchClient:
    """Search products through a configured API, with deterministic local fallback."""

    base_url: str | None = None
    auth_token: str | None = None
    timeout_seconds: float = 8.0
    _cache: dict[tuple[int, str, str, int], list[BuyingSearchResult]] = field(
        default_factory=dict
    )

    @classmethod
    def from_env(cls) -> "BuyingSearchClient":
        """Create a client from environment variables."""

        raw_base_url = os.getenv("BUYING_SEARCH_BASE_URL")
        base_url = (
            DEFAULT_BUYING_SEARCH_BASE_URL
            if raw_base_url is None or not raw_base_url.strip()
            else raw_base_url.strip()
        )
        if base_url.lower() in LOCAL_BASE_URL_VALUES:
            base_url = None

        return cls(
            base_url=base_url,
            auth_token=os.getenv("BUYING_SEARCH_AUTH_TOKEN"),
            timeout_seconds=float(os.getenv("BUYING_SEARCH_TIMEOUT_SECONDS", "8")),
        )

    def search(
        self,
        *,
        query: str,
        gender: str,
        limit: int,
        day: int = 1,
    ) -> list[BuyingSearchResult]:
        """Return normalized buyable products for a query/gender/limit request."""

        normalized_query = query.strip()
        normalized_gender = gender.strip().lower()
        bounded_limit = max(1, min(int(limit), 50))
        cache_key = (int(day), normalized_query.lower(), normalized_gender, bounded_limit)
        if cache_key in self._cache:
            return self._cache[cache_key]

        if not self.base_url:
            rows = self._search_local(
                query=normalized_query,
                gender=normalized_gender,
                limit=bounded_limit,
            )
        else:
            try:
                rows = self._search_external(
                    query=normalized_query,
                    gender=normalized_gender,
                    limit=bounded_limit,
                )
            except (TimeoutError, urllib.error.URLError, json.JSONDecodeError):
                rows = self._search_local(
                    query=normalized_query,
                    gender=normalized_gender,
                    limit=bounded_limit,
                )

        self._cache[cache_key] = rows
        return rows

    def _search_external(
        self,
        *,
        query: str,
        gender: str,
        limit: int,
    ) -> list[BuyingSearchResult]:
        request_body = json.dumps(
            {"query": query, "gender": gender, "limit": limit}
        ).encode("utf-8")
        request = urllib.request.Request(
            self._search_url(),
            data=request_body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        if self.auth_token:
            request.add_header("Authorization", f"Bearer {self.auth_token}")

        with urllib.request.urlopen(request, timeout=self.timeout_seconds) as response:
            payload = json.loads(response.read().decode("utf-8"))
        return self._normalize_payload(payload=payload, query=query, gender=gender, limit=limit)

    def _search_url(self) -> str:
        base_url = str(self.base_url or "").strip().rstrip("/")
        if base_url.endswith("/search"):
            return base_url
        return f"{base_url}/search"

    def _normalize_payload(
        self,
        *,
        payload: Any,
        query: str,
        gender: str,
        limit: int,
    ) -> list[BuyingSearchResult]:
        rows = payload
        if isinstance(payload, dict):
            rows = payload.get("results") or payload.get("items") or payload.get("products") or []
        if not isinstance(rows, list):
            rows = []

        normalized: list[BuyingSearchResult] = []
        for index, row in enumerate(rows[:limit], start=1):
            if not isinstance(row, dict):
                continue
            product_name = str(
                row.get("product_name")
                or row.get("name")
                or row.get("title")
                or f"{query.title()} Option {index}"
            ).strip()
            raw_gender = str(row.get("gender") or gender).lower()
            product_gender = raw_gender if raw_gender in {"male", "female", "unisex"} else gender
            source_price = float(
                row.get("price")
                or row.get("selling_price")
                or row.get("mrp")
                or self._fallback_source_price(query, index)
            )
            buying_price = float(row.get("buying_price") or source_price * 0.5)
            normalized.append(
                BuyingSearchResult(
                    product_name=product_name,
                    gender=product_gender,  # type: ignore[arg-type]
                    price=round(source_price, 2),
                    buying_price=round(buying_price, 2),
                    default_selling_price=round(buying_price * 1.25, 2),
                    source=str(row.get("source") or row.get("seller") or "Buying Search"),
                    eta_days=int(row.get("eta_days") or DEFAULT_ETA_DAYS),
                    query=query,
                )
            )
        return normalized

    def _search_local(
        self,
        *,
        query: str,
        gender: str,
        limit: int,
    ) -> list[BuyingSearchResult]:
        return [
            self._local_result(query=query, gender=gender, index=index)
            for index in range(1, limit + 1)
        ]

    def _local_result(self, *, query: str, gender: str, index: int) -> BuyingSearchResult:
        source_price = self._fallback_source_price(query, index)
        buying_price = round(source_price * 0.5, 2)
        return BuyingSearchResult(
            product_name=f"{query.title()} Supplier Option {index}",
            gender=gender,  # type: ignore[arg-type]
            price=source_price,
            buying_price=buying_price,
            default_selling_price=round(buying_price * 1.25, 2),
            source="Buying Search",
            eta_days=DEFAULT_ETA_DAYS,
            query=query,
        )

    def _fallback_source_price(self, query: str, index: int) -> float:
        base = 500 + (sum(ord(char) for char in query) % 3000)
        return round(base + (index * 125), 2)
