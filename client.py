"""Fashionstoreenv Environment Client."""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta
import json
import os
from pathlib import Path
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

try:
    from ._compat import EnvClient, State, StepResult
    from .models import (
        BuyingSearchResult,
        FashionstoreenvAction,
        FashionstoreenvObservation,
        INTERNAL_TOOL_CALL_METADATA_KEY,
        Note,
        NoteOperation,
        SocialPost,
        dump_model,
    )
    from .server.buying_search import BuyingSearchClient
except ImportError:  # pragma: no cover - supports direct module imports
    from _compat import EnvClient, State, StepResult
    from models import (
        BuyingSearchResult,
        FashionstoreenvAction,
        FashionstoreenvObservation,
        INTERNAL_TOOL_CALL_METADATA_KEY,
        Note,
        NoteOperation,
        SocialPost,
        dump_model,
    )
    from server.buying_search import BuyingSearchClient


class FashionstoreenvEnv(
    EnvClient[FashionstoreenvAction, FashionstoreenvObservation, State]
):
    """Client for the Fashionstoreenv OpenEnv server."""

    async def buying_search(
        self,
        *,
        query: str,
        gender: str,
        limit: int = 10,
    ) -> list[BuyingSearchResult]:
        """Call the OpenEnv buying_search tool for the active session."""

        arguments = {"query": query, "gender": gender, "limit": limit}
        try:
            payload = await self._call_tool("buying_search", arguments)
            rows = self._tool_rows(payload)
            return [BuyingSearchResult(**row) for row in rows]
        except RuntimeError as exc:
            message = str(exc)
            if "ENV_URL/base_url" not in message and "OpenEnv tool endpoint" not in message:
                raise

        client = BuyingSearchClient.from_env()
        return await asyncio.to_thread(client.search, **arguments)

    async def social_media(self, *, days: int = 3, mode: str = "compact") -> list[SocialPost]:
        """Call the OpenEnv social_media tool for the active session."""

        try:
            payload = await self._call_tool("social_media", {"days": days, "mode": mode})
            rows = self._tool_rows(payload)
            return [SocialPost(**row) for row in rows]
        except RuntimeError as exc:
            message = str(exc)
            if "ENV_URL/base_url" not in message and "OpenEnv tool endpoint" not in message:
                raise

        return self._local_social_media(days=days, mode=mode)

    async def edit_notes(self, operations: list[NoteOperation]) -> list[Note]:
        """Call the OpenEnv edit_notes tool for the active session."""

        payload = await self._call_tool(
            "edit_notes",
            {"operations": [dump_model(operation) for operation in operations]},
        )
        rows = self._tool_rows(payload)
        return [Note(**row) for row in rows]

    def _step_payload(self, action: FashionstoreenvAction) -> dict[str, Any]:
        """Convert an action into JSON for the server."""

        return dump_model(action)

    def _parse_result(self, payload: dict[str, Any]) -> StepResult[FashionstoreenvObservation]:
        """Parse a server response into a typed observation."""

        obs_data = payload.get("observation", {})
        observation = FashionstoreenvObservation(
            **obs_data,
            done=payload.get("done", obs_data.get("done", False)),
            reward=payload.get("reward", obs_data.get("reward")),
        )
        self._last_observation = observation
        return StepResult(
            observation=observation,
            reward=payload.get("reward"),
            done=payload.get("done", False),
        )

    def _parse_state(self, payload: dict[str, Any]) -> State:
        """Parse current transport state."""

        return State(
            episode_id=payload.get("episode_id"),
            step_count=payload.get("step_count", 0),
        )

    async def _call_tool(self, name: str, arguments: dict[str, Any]) -> Any:
        direct_call = getattr(super(), "call_tool", None)
        if direct_call is not None:
            result = direct_call(name, arguments)
            if hasattr(result, "__await__"):
                return await result
            return result

        try:
            return await self._call_session_tool(name, arguments)
        except RuntimeError as exc:
            message = str(exc)
            if "does not support session tool calls" not in message:
                raise

        return await asyncio.to_thread(self._post_tool_payload, name, arguments)

    async def _call_session_tool(self, name: str, arguments: dict[str, Any]) -> Any:
        step = getattr(self, "step", None)
        if not callable(step):
            raise RuntimeError("OpenEnv server does not support session tool calls.")

        result = await step(
            FashionstoreenvAction(
                metadata={
                    INTERNAL_TOOL_CALL_METADATA_KEY: {
                        "name": name,
                        "arguments": arguments,
                    }
                }
            )
        )
        metadata = result.observation.metadata or {}
        if "tool_result" not in metadata:
            raise RuntimeError(
                f"OpenEnv server does not support session tool calls for {name!r}."
            )
        return metadata["tool_result"]

    def _post_tool_payload(self, name: str, arguments: dict[str, Any]) -> Any:
        base_url = self._tool_base_url()
        if not base_url:
            raise RuntimeError("Cannot call tools without an ENV_URL/base_url.")

        payloads = [
            arguments,
            {"name": name, "arguments": arguments},
            {"tool_name": name, "arguments": arguments},
        ]
        paths = [
            f"/tools/{name}",
            f"/tool/{name}",
            f"/tools/{name}/call",
            "/tools/call",
            "/call_tool",
        ]
        errors: list[str] = []
        for path in paths:
            for payload in payloads:
                try:
                    return self._post_json(f"{base_url}{path}", payload)
                except urllib.error.HTTPError as exc:
                    if exc.code == 404:
                        errors.append(f"{path}: HTTP 404")
                        continue
                    raise
                except urllib.error.URLError as exc:
                    errors.append(f"{path}: {exc.reason}")
                    continue
        raise RuntimeError(
            f"OpenEnv tool endpoint for {name!r} was not available. "
            f"Tried {', '.join(errors)}."
        )

    def _tool_base_url(self) -> str:
        """Resolve the HTTP base URL across OpenEnv client implementations."""

        for attr_name in ("_base_url", "base_url"):
            raw_url = getattr(self, attr_name, None)
            if raw_url:
                return str(raw_url).rstrip("/")

        raw_ws_url = getattr(self, "_ws_url", None)
        if raw_ws_url:
            parsed = urllib.parse.urlparse(str(raw_ws_url))
            scheme = {"ws": "http", "wss": "https"}.get(parsed.scheme, parsed.scheme)
            path = parsed.path.removesuffix("/ws").rstrip("/")
            return urllib.parse.urlunparse(
                (scheme, parsed.netloc, path, "", "", "")
            ).rstrip("/")

        return os.getenv("ENV_URL", "").rstrip("/")

    def _local_social_media(self, *, days: int, mode: str) -> list[SocialPost]:
        if mode not in {"compact", "all"}:
            raise ValueError("mode must be 'compact' or 'all'.")

        last_observation = getattr(self, "_last_observation", None)
        if last_observation is None:
            raise RuntimeError("Cannot call social_media before reset/step observation.")

        current_date = datetime.strptime(last_observation.store.date, "%Y-%m-%d").date()
        bounded_days = max(1, min(int(days), 30))
        rows: list[dict[str, Any]] = []
        social_dir = Path(__file__).resolve().parent / "social_media"
        for offset in range(bounded_days):
            target_date = current_date - timedelta(days=offset)
            path = (
                social_dir
                / f"{target_date.month}_{target_date.day}_{target_date.year}.json"
            )
            if not path.exists():
                continue
            with path.open(encoding="utf-8") as handle:
                day_rows = json.load(handle)
            if mode == "compact":
                day_rows = day_rows[:5]
            rows.extend(row for row in day_rows if isinstance(row, dict))

        rows.sort(key=lambda row: int(row.get("views") or 0), reverse=True)
        limited_rows = rows if mode == "all" else rows[: max(5, bounded_days * 5)]
        return [SocialPost(**row) for row in limited_rows]

    def _post_json(self, url: str, payload: dict[str, Any]) -> Any:
        request = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=30) as response:
            return json.loads(response.read().decode("utf-8"))

    def _tool_rows(self, payload: Any) -> list[dict[str, Any]]:
        rows = payload
        if isinstance(payload, dict):
            rows = (
                payload.get("result")
                or payload.get("results")
                or payload.get("items")
                or payload.get("data")
                or []
            )
        if not isinstance(rows, list):
            return []
        return [row for row in rows if isinstance(row, dict)]
