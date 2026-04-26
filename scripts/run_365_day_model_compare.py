"""Run a 365-day Fashion Store comparison across SFT GPT-OSS and GPT models.

The simulator advances in fixed 3-day commit windows, so the default 365-day
horizon runs 122 windows and caps graph x-values at day 365. Results for every
model/window are appended to one CSV file, then a comparison graph is rendered
from those rows.

Examples:

    python -m scripts.run_365_day_model_compare \
        --sft-model tinker://.../sampler_weights/gpt-oss-120b

    python -m scripts.run_365_day_model_compare \
        --sft-log-dir logs/sft_warmup_top50_20260426_084539

    SFT_GPT_OSS_MODEL=tinker://.../sampler_weights/gpt-oss-120b \
    TINKER_API_KEY=... OPENAI_API_KEY=... \
        python -m scripts.run_365_day_model_compare --skip-missing-keys
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import logging
import math
import os
import re
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from openai import AsyncOpenAI

PACKAGE_DIR = Path(__file__).resolve().parents[1]
if str(PACKAGE_DIR) not in sys.path:
    sys.path.insert(0, str(PACKAGE_DIR))

load_dotenv(PACKAGE_DIR / ".env")

from infranse import (  # noqa: E402
    _assistant_message_with_tool_calls,
    _extract_inline_tool_calls,
    _openai_tool_definitions,
    _parse_action,
    _sanitize_action_for_observation,
    _tool_call_arguments,
    _tool_call_id,
    _tool_call_name,
    parse_llm_action_json,
)
from models import FashionstoreenvAction, FashionstoreenvObservation, NoteOperation  # noqa: E402
from server.fashionStoreEnv_environment import FashionstoreenvEnvironment  # noqa: E402

LOGGER = logging.getLogger(__name__)

DEFAULT_EPISODE_INDEX = PACKAGE_DIR / "data" / "episodes" / "index.json"
DEFAULT_EPISODE_DATE = "2026-01-01"
DEFAULT_LOG_ROOT = PACKAGE_DIR / "logs"
DEFAULT_TINKER_BASE_URL = (
    "https://tinker.thinkingmachines.dev/services/tinker-prod/oai/api/v1"
)

DIRECT_SYSTEM_PROMPT = """\
You are a store management AI controlling a trend-aware fashion retail store in India.

Objective: maximize cumulative profit across the whole episode.

Each turn is exactly one bundled action for the next 3 simulated days. Reply with
only one valid JSON object using this shape:
{
  "reasoning": "brief business reason",
  "orders": [{"product": "exact candidate product name", "gender": "female", "quantity": 2}],
  "prices": [{"product": "exact in-stock product name", "discount_percent": 10, "location": "hanger"}],
  "action_ids": [1],
  "notes": [{"operation": "create", "text": "short note"}]
}

Use empty lists when taking no action. Do not add prose or markdown outside the
final JSON.

You may call the advertised tools to inspect products, social signals, or notes
before the final JSON. Tool calls do not advance time. Once you have enough
evidence, stop calling tools and return the final bundled action JSON.

Simulator rules:
- One turn commits 3 days; reward is forecast over 6 days.
- Bank balance below zero ends the episode, so preserve a cash buffer.
- Orders debit cash immediately and arrive later as pending stock.
- Product names must exactly match the valid order candidates in the prompt.
- Price updates can set price, apply discount_percent, and/or move location.
- Location capacity counts unique SKUs, not units.
- Store actions are durable: one-time cost now, recurring cost every simulated day.
- Notes are optional strategy memory; create notes without note_id.
"""

CSV_COLUMNS = [
    "run_id",
    "model_label",
    "model_name",
    "base_url",
    "episode_date",
    "window_idx",
    "decision_day",
    "committed_end_day",
    "simulated_day",
    "store_date",
    "env_reward",
    "cumulative_reward",
    "average_reward",
    "cumulative_profit_inr",
    "profit_delta_inr",
    "bank_balance_inr",
    "inventory_value_inr",
    "total_asset_inr",
    "customer_satisfaction",
    "daily_sales_capacity",
    "total_skus",
    "pending_orders",
    "n_orders",
    "n_price_updates",
    "n_action_ids",
    "tool_rounds",
    "tool_calls",
    "invalid_action",
    "error",
    "done",
    "done_reason",
    "crashed",
    "elapsed_s",
    "raw_action_json",
]


@dataclass(frozen=True)
class ModelSpec:
    label: str
    model: str
    api_key_env: str
    base_url: str | None


@dataclass
class ActionResult:
    raw_action: dict[str, Any]
    action: FashionstoreenvAction
    final_response: str
    error: str | None
    tool_rounds: int
    tool_calls: int


def _slug(value: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", value.strip())
    return slug.strip("_") or "model"


def _model_label(value: str) -> str:
    return _slug(value.replace("-", "_").replace(".", "_"))


def _load_episode_dates(index_path: Path) -> list[str]:
    if not index_path.exists():
        raise FileNotFoundError(f"Episode index not found at {index_path}.")
    with index_path.open(encoding="utf-8") as handle:
        payload = json.load(handle)
    episodes = payload.get("episodes")
    if not isinstance(episodes, list) or not episodes:
        raise ValueError(f"Episode index {index_path} did not list any dates.")
    return [str(date) for date in episodes]


def _load_sft_model_from_checkpoints(checkpoints_path: Path) -> str | None:
    if not checkpoints_path.exists():
        return None

    best: tuple[int, str] | None = None
    with checkpoints_path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError:
                continue
            model_path = payload.get("sampler_path") or payload.get("state_path")
            if not isinstance(model_path, str) or not model_path.startswith("tinker://"):
                continue
            step = int(payload.get("step") or payload.get("batch") or 0)
            if best is None or step >= best[0]:
                best = (step, model_path)
    return best[1] if best else None


def _resolve_sft_model_from_log_dir(log_dir: Path) -> str | None:
    return _load_sft_model_from_checkpoints(log_dir / "checkpoints.jsonl")


def _discover_latest_sft_model(logs_root: Path = DEFAULT_LOG_ROOT) -> tuple[str, Path] | None:
    candidates = [
        path
        for path in logs_root.glob("sft_warmup*/checkpoints.jsonl")
        if path.is_file()
    ]
    candidates.sort(key=lambda path: path.stat().st_mtime, reverse=True)
    for checkpoints_path in candidates:
        model_path = _load_sft_model_from_checkpoints(checkpoints_path)
        if model_path:
            return model_path, checkpoints_path.parent
    return None


def _episode_seed_dir(index_path: Path, episode_date: str) -> Path:
    seed_dir = index_path.parent / episode_date
    if not seed_dir.exists():
        raise FileNotFoundError(f"Missing episode seed dir {seed_dir}.")
    return seed_dir


def _jsonable(value: Any) -> Any:
    if isinstance(value, list):
        return [_jsonable(item) for item in value]
    if isinstance(value, tuple):
        return [_jsonable(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if hasattr(value, "model_dump"):
        return _jsonable(value.model_dump())
    if hasattr(value, "dict"):
        return _jsonable(value.dict())
    try:
        json.dumps(value)
    except TypeError:
        return str(value)
    return value


def _round(value: Any, digits: int = 2) -> float:
    try:
        return round(float(value), digits)
    except Exception:
        return 0.0


def _inventory_value(obs: FashionstoreenvObservation) -> float:
    return float(sum(item.stock_value for item in obs.stock))


def _location_summary(obs: FashionstoreenvObservation) -> dict[str, dict[str, int]]:
    capacities = {
        "display": int(obs.store.display_capacity),
        "hanger": int(obs.store.hanger_capacity),
        "folded": int(obs.store.folded_capacity),
    }
    counts = {location: 0 for location in capacities}
    stocked_products = {item.product_name for item in obs.stock}
    for item in obs.stock:
        counts[item.location] = counts.get(item.location, 0) + 1
    for order in obs.pending_orders:
        if order.product_name in stocked_products:
            continue
        counts[order.location] = counts.get(order.location, 0) + 1
    return {
        location: {
            "occupied": counts.get(location, 0),
            "capacity": capacity,
            "available": max(0, capacity - counts.get(location, 0)),
        }
        for location, capacity in capacities.items()
    }


def _order_candidate_rows(
    inner_env: FashionstoreenvEnvironment,
    *,
    limit: int,
) -> list[dict[str, Any]]:
    runtime = inner_env._runtime
    orderable = inner_env._orderable_results_by_product(runtime)
    stock_products = {row["product_name"] for row in runtime["stock"]}
    pending_products = {row["product_name"] for row in runtime["pending_orders"]}
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for product_name, row in orderable.items():
        canonical = str(row.get("product_name") or product_name)
        if not canonical or canonical in seen:
            continue
        seen.add(canonical)
        demand_score = row.get("demand_score")
        rows.append(
            {
                "product_name": canonical,
                "gender": row.get("gender") or "unisex",
                "buying_price": _round(row.get("buying_price")),
                "default_selling_price": _round(row.get("default_selling_price")),
                "source": row.get("source") or "Catalog",
                "eta_days": int(row.get("eta_days") or 3),
                "demand_score": _round(demand_score) if demand_score is not None else None,
                "already_stocked": canonical in stock_products,
                "already_pending": canonical in pending_products,
            }
        )

    rows.sort(
        key=lambda item: (
            0 if not item["already_stocked"] else 1,
            -(item["demand_score"] or 0.0),
            item["buying_price"],
            item["product_name"],
        )
    )
    return rows[: max(1, int(limit))]


def _stock_rows_for_prompt(
    obs: FashionstoreenvObservation,
    *,
    limit: int,
) -> list[dict[str, Any]]:
    rows = []
    for item in obs.stock:
        margin = (
            ((item.selling_price - item.buying_price) / item.selling_price) * 100.0
            if item.selling_price > 0
            else 0.0
        )
        rows.append(
            {
                "product_name": item.product_name,
                "gender": item.gender,
                "location": item.location,
                "quantity_on_hand": _round(item.quantity_on_hand),
                "buying_price": _round(item.buying_price),
                "selling_price": _round(item.selling_price),
                "margin_percent": _round(margin, 1),
                "stock_value": _round(item.stock_value),
            }
        )
    rows.sort(key=lambda item: item["stock_value"], reverse=True)
    return rows[: max(1, int(limit))]


def _format_decision_prompt(
    obs: FashionstoreenvObservation,
    *,
    inner_env: FashionstoreenvEnvironment,
    action_history: list[str],
    order_candidate_limit: int,
    stock_candidate_limit: int,
) -> str:
    store = obs.store
    payload = {
        "store": {
            "day": store.day,
            "date": store.date,
            "bank_balance_inr": store.bank_balance_inr,
            "inventory_value_inr": _round(_inventory_value(obs)),
            "total_asset_inr": _round(store.bank_balance_inr + _inventory_value(obs)),
            "cumulative_profit_inr": store.cumulative_profit_inr,
            "customer_satisfaction": store.customer_satisfaction,
            "daily_sales_capacity": store.daily_sales_capacity,
            "active_recurring_cost_inr": store.active_recurring_cost_inr,
            "active_action_ids": store.active_action_ids,
            "total_skus": store.total_skus,
            "sku_capacity": store.sku_capacity,
            "episode_horizon_days": store.episode_horizon_days,
            "commit_window_days": store.commit_window_days,
            "reward_horizon_days": store.reward_horizon_days,
        },
        "location_capacity": _location_summary(obs),
        "recent_sales": [
            {
                "product_name": row.product_name,
                "units_sold": row.units_sold,
                "revenue_inr": row.revenue_inr,
            }
            for row in obs.recent_sales[:20]
        ],
        "pending_orders": [
            {
                "product_name": row.product_name,
                "gender": row.gender,
                "quantity": row.quantity,
                "location": row.location,
                "days_remaining": row.days_remaining,
                "buying_price": row.buying_price,
                "selling_price": row.selling_price,
            }
            for row in obs.pending_orders[:30]
        ],
        "in_stock_price_candidates": _stock_rows_for_prompt(
            obs,
            limit=stock_candidate_limit,
        ),
        "valid_order_candidates": _order_candidate_rows(
            inner_env,
            limit=order_candidate_limit,
        ),
        "inactive_store_actions": [
            {
                "action_id": row.action_id,
                "description": row.description,
                "goal": row.goal,
                "cost_inr": row.cost_inr,
                "recurring_cost_inr": row.recurring_cost_inr,
                "daily_sales_capacity_delta": row.daily_sales_capacity_delta,
                "customer_satisfaction_delta": row.customer_satisfaction_delta,
            }
            for row in obs.store_actions
            if not row.is_active
        ],
        "social_signals": [
            {"date": post.date, "post": post.post, "views": post.views}
            for post in obs.social_feed[:10]
        ],
        "notes": [{"note_id": note.note_id, "text": note.text} for note in obs.notes],
        "recent_action_history": action_history[-6:],
        "last_reward": obs.reward,
        "last_metadata": obs.metadata,
    }

    return (
        "Choose the next 3-day bundled action. Product names must exactly match "
        "the candidate lists below.\n\n"
        "=== 365-Day Fashion Store State ===\n"
        f"{json.dumps(payload, ensure_ascii=False, indent=2)}\n\n"
        "Return only JSON in this exact top-level shape:\n"
        '{"reasoning": "...", "orders": [], "prices": [], "action_ids": [], "notes": []}'
    )


def _action_history_summary(
    *,
    window_idx: int,
    raw_action: dict[str, Any],
    obs: FashionstoreenvObservation,
    reward: float,
    invalid_reason: str | None,
) -> str:
    orders = raw_action.get("orders") or []
    prices = raw_action.get("prices") or []
    action_ids = raw_action.get("action_ids") or []
    prefix = f"window={window_idx} reward={reward:+.4f}"
    if invalid_reason:
        prefix += f" invalid_action={invalid_reason}"
    return (
        f"{prefix} cash={obs.store.bank_balance_inr:.0f} "
        f"profit={obs.store.cumulative_profit_inr:.0f} "
        f"orders={len(orders)} prices={len(prices)} action_ids={action_ids}"
    )


def _execute_tool_in_process(
    env: FashionstoreenvEnvironment,
    tool_name: str,
    arguments: dict[str, Any],
) -> Any:
    name = (tool_name or "").lower()
    if name == "buying_search":
        return env.buying_search(
            query=str(arguments.get("query", "")),
            gender=str(arguments.get("gender", "unisex")),
            limit=int(arguments.get("limit", 10)),
        )
    if name == "social_media":
        return env.social_media(
            days=int(arguments.get("days", 3)),
            mode=str(arguments.get("mode", "compact")),
        )
    if name == "edit_notes":
        operations = [
            NoteOperation(
                operation=item["operation"],
                note_id=item.get("note_id"),
                text=item.get("text"),
            )
            for item in arguments.get("operations", [])
            if isinstance(item, dict)
        ]
        return env.edit_notes(operations)
    raise ValueError(f"Unknown tool call {tool_name!r}.")


async def _execute_tool_call_in_process(
    env: FashionstoreenvEnvironment,
    tool_call: Any,
) -> str:
    try:
        result = await asyncio.to_thread(
            _execute_tool_in_process,
            env,
            _tool_call_name(tool_call),
            _tool_call_arguments(tool_call),
        )
        return json.dumps({"ok": True, "result": _jsonable(result)}, ensure_ascii=False)
    except Exception as exc:  # noqa: BLE001 - the model should see tool errors.
        return json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False)


async def _fetch_action(
    *,
    client: AsyncOpenAI,
    spec: ModelSpec,
    env: FashionstoreenvEnvironment,
    obs: FashionstoreenvObservation,
    action_history: list[str],
    max_windows: int,
    horizon_days: int,
    max_tool_rounds: int,
    max_tool_calls_per_turn: int,
    order_candidate_limit: int,
    stock_candidate_limit: int,
    temperature: float,
    use_json_mode: bool,
    use_parallel_tool_calls: bool,
    dry_run_noop: bool,
) -> ActionResult:
    if dry_run_noop:
        raw_action = {
            "reasoning": "dry-run no-op action",
            "orders": [],
            "prices": [],
            "action_ids": [],
            "notes": [],
        }
        return ActionResult(
            raw_action=raw_action,
            action=FashionstoreenvAction(),
            final_response=json.dumps(raw_action),
            error=None,
            tool_rounds=0,
            tool_calls=0,
        )

    system_prompt = (
        f"{DIRECT_SYSTEM_PROMPT}\n\n"
        f"Task: run the store for {horizon_days} simulated days. "
        f"The simulator commits 3 days per decision, so you have at most "
        f"{max_windows} decision windows. Maximize cumulative profit and avoid "
        "bankruptcy."
    )
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system_prompt},
        {
            "role": "user",
            "content": _format_decision_prompt(
                obs,
                inner_env=env,
                action_history=action_history,
                order_candidate_limit=order_candidate_limit,
                stock_candidate_limit=stock_candidate_limit,
            ),
        },
    ]
    tools = _openai_tool_definitions(obs)
    tool_names = [str((tool.get("function") or {}).get("name") or "") for tool in tools]
    total_tool_calls = 0
    final_response = ""

    try:
        for round_idx in range(1, max_tool_rounds + 1):
            request_kwargs: dict[str, Any] = {
                "model": spec.model,
                "messages": messages,
                "temperature": temperature,
            }
            if use_json_mode:
                request_kwargs["response_format"] = {"type": "json_object"}
            if tools:
                request_kwargs["tools"] = tools
                request_kwargs["tool_choice"] = "auto"
                if use_parallel_tool_calls:
                    request_kwargs["parallel_tool_calls"] = True

            response = await client.chat.completions.create(**request_kwargs)
            choice = response.choices[0]
            message = choice.message
            final_response = message.content or ""
            tool_calls = list(getattr(message, "tool_calls", None) or [])
            if not tool_calls:
                tool_calls = _extract_inline_tool_calls(
                    final_response,
                    valid_tool_names=tool_names,
                    max_tool_calls=max_tool_calls_per_turn,
                )

            if not tool_calls:
                raw_action = parse_llm_action_json(final_response)
                if not isinstance(raw_action, dict):
                    raise ValueError("action JSON must be an object")
                action = _sanitize_action_for_observation(_parse_action(raw_action), obs)
                return ActionResult(
                    raw_action=raw_action,
                    action=action,
                    final_response=final_response,
                    error=None,
                    tool_rounds=round_idx - 1,
                    tool_calls=total_tool_calls,
                )

            limited_tool_calls = tool_calls[:max_tool_calls_per_turn]
            total_tool_calls += len(limited_tool_calls)
            messages.append(
                _assistant_message_with_tool_calls(
                    message,
                    limited_tool_calls,
                    content="",
                )
            )
            for tool_call in limited_tool_calls:
                result_json = await _execute_tool_call_in_process(env, tool_call)
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": _tool_call_id(tool_call),
                        "name": _tool_call_name(tool_call),
                        "content": result_json,
                    }
                )

        raw_action = parse_llm_action_json(final_response)
        if not isinstance(raw_action, dict):
            raise ValueError("action JSON must be an object")
        action = _sanitize_action_for_observation(_parse_action(raw_action), obs)
        return ActionResult(
            raw_action=raw_action,
            action=action,
            final_response=final_response,
            error="tool_round_budget_exhausted",
            tool_rounds=max_tool_rounds,
            tool_calls=total_tool_calls,
        )
    except Exception as exc:  # noqa: BLE001 - invalid model output becomes no-op.
        return ActionResult(
            raw_action={},
            action=FashionstoreenvAction(),
            final_response=final_response,
            error=str(exc),
            tool_rounds=max_tool_rounds,
            tool_calls=total_tool_calls,
        )


def _done_reason(obs: FashionstoreenvObservation) -> str:
    metadata = obs.metadata or {}
    if isinstance(metadata, dict):
        return str(metadata.get("done_reason") or "")
    return ""


def _build_row(
    *,
    run_id: str,
    spec: ModelSpec,
    episode_date: str,
    window_idx: int,
    decision_day: int,
    horizon_days: int,
    starting_profit: float,
    cumulative_reward: float,
    action_result: ActionResult,
    obs: FashionstoreenvObservation,
    invalid_action: bool,
    elapsed_s: float,
) -> dict[str, Any]:
    inventory_value = _inventory_value(obs)
    committed_end_day = max(decision_day, int(obs.store.day) - 1)
    done_reason = _done_reason(obs)
    return {
        "run_id": run_id,
        "model_label": spec.label,
        "model_name": spec.model,
        "base_url": spec.base_url or "",
        "episode_date": episode_date,
        "window_idx": window_idx,
        "decision_day": decision_day,
        "committed_end_day": committed_end_day,
        "simulated_day": min(horizon_days, committed_end_day),
        "store_date": obs.store.date,
        "env_reward": _round(obs.reward, 8),
        "cumulative_reward": _round(cumulative_reward, 8),
        "average_reward": _round(cumulative_reward / max(1, window_idx), 8),
        "cumulative_profit_inr": _round(obs.store.cumulative_profit_inr, 2),
        "profit_delta_inr": _round(obs.store.cumulative_profit_inr - starting_profit, 2),
        "bank_balance_inr": _round(obs.store.bank_balance_inr, 2),
        "inventory_value_inr": _round(inventory_value, 2),
        "total_asset_inr": _round(obs.store.bank_balance_inr + inventory_value, 2),
        "customer_satisfaction": _round(obs.store.customer_satisfaction, 2),
        "daily_sales_capacity": _round(obs.store.daily_sales_capacity, 2),
        "total_skus": int(obs.store.total_skus),
        "pending_orders": len(obs.pending_orders),
        "n_orders": len(action_result.action.orders),
        "n_price_updates": len(action_result.action.prices or []),
        "n_action_ids": len(action_result.action.action_ids),
        "tool_rounds": int(action_result.tool_rounds),
        "tool_calls": int(action_result.tool_calls),
        "invalid_action": int(invalid_action),
        "error": action_result.error or "",
        "done": int(bool(obs.done)),
        "done_reason": done_reason,
        "crashed": int(done_reason == "bank_balance_below_zero"),
        "elapsed_s": _round(elapsed_s, 3),
        "raw_action_json": json.dumps(action_result.raw_action, ensure_ascii=False),
    }


async def _run_model(
    *,
    spec: ModelSpec,
    run_id: str,
    client: AsyncOpenAI,
    csv_writer: csv.DictWriter,
    csv_handle: Any,
    episode_date: str,
    seed_dir: Path,
    horizon_days: int,
    max_windows: int,
    max_tool_rounds: int,
    max_tool_calls_per_turn: int,
    order_candidate_limit: int,
    stock_candidate_limit: int,
    temperature: float,
    use_json_mode: bool,
    use_parallel_tool_calls: bool,
    dry_run_noop: bool,
) -> list[dict[str, Any]]:
    env = FashionstoreenvEnvironment(data_dir=seed_dir)
    env.EPISODE_HORIZON_DAYS = int(horizon_days)
    obs = env.reset()
    starting_profit = float(env._runtime["store"]["cumulative_profit_inr"])
    rows: list[dict[str, Any]] = []
    action_history: list[str] = []
    cumulative_reward = 0.0

    LOGGER.info(
        "Starting %s (%s): horizon_days=%d max_windows=%d seed=%s",
        spec.label,
        spec.model,
        horizon_days,
        max_windows,
        seed_dir,
    )

    for window_idx in range(1, max_windows + 1):
        if obs.done:
            break

        decision_day = int(obs.store.day)
        start = time.time()
        action_result = await _fetch_action(
            client=client,
            spec=spec,
            env=env,
            obs=obs,
            action_history=action_history,
            max_windows=max_windows,
            horizon_days=horizon_days,
            max_tool_rounds=max_tool_rounds,
            max_tool_calls_per_turn=max_tool_calls_per_turn,
            order_candidate_limit=order_candidate_limit,
            stock_candidate_limit=stock_candidate_limit,
            temperature=temperature,
            use_json_mode=use_json_mode,
            use_parallel_tool_calls=use_parallel_tool_calls,
            dry_run_noop=dry_run_noop,
        )

        invalid_action = bool(action_result.error)
        try:
            obs = env.step(action_result.action)
        except Exception as exc:  # noqa: BLE001 - invalid env action becomes no-op.
            invalid_action = True
            action_result.error = (
                f"{action_result.error}; env_validation: {exc}"
                if action_result.error
                else f"env_validation: {exc}"
            )
            action_result.action = FashionstoreenvAction()
            obs = env.step(action_result.action)

        elapsed_s = time.time() - start
        env_reward = float(obs.reward or 0.0)
        cumulative_reward += env_reward
        action_history.append(
            _action_history_summary(
                window_idx=window_idx,
                raw_action=action_result.raw_action,
                obs=obs,
                reward=env_reward,
                invalid_reason=action_result.error,
            )
        )
        row = _build_row(
            run_id=run_id,
            spec=spec,
            episode_date=episode_date,
            window_idx=window_idx,
            decision_day=decision_day,
            horizon_days=horizon_days,
            starting_profit=starting_profit,
            cumulative_reward=cumulative_reward,
            action_result=action_result,
            obs=obs,
            invalid_action=invalid_action,
            elapsed_s=elapsed_s,
        )
        csv_writer.writerow(row)
        csv_handle.flush()
        rows.append(row)

        LOGGER.info(
            "%s window %03d/%03d day=%s reward=%.4f cum_profit=%.0f done=%s",
            spec.label,
            window_idx,
            max_windows,
            row["simulated_day"],
            row["env_reward"],
            row["profit_delta_inr"],
            bool(row["done"]),
        )

        if obs.done:
            break

    return rows


def _plot_results(rows: list[dict[str, Any]], graph_path: Path) -> None:
    if not rows:
        LOGGER.warning("No rows to plot; skipping graph.")
        return

    try:
        os.environ.setdefault(
            "MPLCONFIGDIR",
            str((graph_path.parent / ".matplotlib").resolve()),
        )
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        LOGGER.warning("matplotlib is not installed; skipping graph.")
        return

    by_model: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_model.setdefault(str(row["model_label"]), []).append(row)

    fig, axes = plt.subplots(2, 1, figsize=(11, 8), sharex=True)
    for label, model_rows in sorted(by_model.items()):
        model_rows.sort(key=lambda row: int(row["window_idx"]))
        x = [float(row["simulated_day"]) for row in model_rows]
        profit = [float(row["profit_delta_inr"]) for row in model_rows]
        reward = [float(row["cumulative_reward"]) for row in model_rows]
        axes[0].plot(x, profit, linewidth=1.8, label=label)
        axes[1].plot(x, reward, linewidth=1.8, label=label)

    axes[0].set_title("365-Day Cumulative Profit")
    axes[0].set_ylabel("Profit delta (INR)")
    axes[0].grid(True, linestyle="--", alpha=0.35)
    axes[0].legend()

    axes[1].set_title("365-Day Cumulative Reward")
    axes[1].set_xlabel("Simulated day")
    axes[1].set_ylabel("Cumulative reward")
    axes[1].grid(True, linestyle="--", alpha=0.35)
    axes[1].legend()

    fig.tight_layout()
    graph_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(graph_path, dpi=160)
    plt.close(fig)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episode-index", default=str(DEFAULT_EPISODE_INDEX))
    parser.add_argument("--episode-date", default=DEFAULT_EPISODE_DATE)
    parser.add_argument("--horizon-days", type=int, default=365)
    parser.add_argument(
        "--max-windows",
        type=int,
        default=None,
        help="Defaults to ceil(horizon_days / 3).",
    )
    parser.add_argument(
        "--sft-model",
        default=os.getenv("SFT_GPT_OSS_MODEL") or os.getenv("TINKER_SAMPLER_MODEL"),
        help="Tinker/OpenAI-compatible SFT GPT-OSS model path.",
    )
    parser.add_argument(
        "--sft-log-dir",
        default=os.getenv("SFT_LOG_DIR"),
        help=(
            "SFT warmup log dir containing checkpoints.jsonl. If --sft-model is "
            "unset, the script uses this file's latest sampler_path/state_path."
        ),
    )
    parser.add_argument(
        "--sft-label",
        default="sft_gpt_oss",
        help="Label to use for the SFT GPT-OSS run in CSV/graph.",
    )
    parser.add_argument(
        "--sft-base-url",
        default=os.getenv("TINKER_OAI_BASE_URL", DEFAULT_TINKER_BASE_URL),
    )
    parser.add_argument("--sft-api-key-env", default="TINKER_API_KEY")
    parser.add_argument(
        "--openai-models",
        default="gpt-5.4,gpt-5.4-mini",
        help="Comma-separated OpenAI model names to compare.",
    )
    parser.add_argument("--openai-api-key-env", default="OPENAI_API_KEY")
    parser.add_argument("--openai-base-url", default=os.getenv("OPENAI_BASE_URL"))
    parser.add_argument("--no-sft", action="store_true")
    parser.add_argument("--no-openai", action="store_true")
    parser.add_argument(
        "--only",
        default=None,
        help="Comma-separated model labels to run after model specs are built.",
    )
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--metrics-out", default=None)
    parser.add_argument("--graph-out", default=None)
    parser.add_argument("--max-tool-rounds", type=int, default=4)
    parser.add_argument("--max-tool-calls-per-turn", type=int, default=10)
    parser.add_argument("--order-candidate-limit", type=int, default=50)
    parser.add_argument("--stock-candidate-limit", type=int, default=30)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument(
        "--no-json-mode",
        action="store_true",
        help="Disable response_format=json_object for compatible endpoints that reject it.",
    )
    parser.add_argument(
        "--no-parallel-tool-calls",
        action="store_true",
        help="Do not send parallel_tool_calls=True.",
    )
    parser.add_argument(
        "--skip-missing-keys",
        action="store_true",
        help="Skip model specs whose API key env var is missing.",
    )
    parser.add_argument(
        "--dry-run-noop",
        action="store_true",
        help="Do not call model APIs; run no-op actions for smoke testing outputs.",
    )
    parser.add_argument("--log-level", default="INFO")
    return parser


def _build_model_specs(args: argparse.Namespace) -> list[ModelSpec]:
    specs: list[ModelSpec] = []
    if not args.no_sft:
        sft_model = str(args.sft_model) if args.sft_model else None
        if not sft_model and args.sft_log_dir:
            sft_log_dir = Path(args.sft_log_dir).expanduser()
            sft_model = _resolve_sft_model_from_log_dir(sft_log_dir)
            if sft_model:
                LOGGER.info(
                    "Resolved SFT GPT-OSS model from %s: %s",
                    sft_log_dir / "checkpoints.jsonl",
                    sft_model,
                )
        if not sft_model:
            discovered = _discover_latest_sft_model()
            if discovered:
                sft_model, log_dir = discovered
                LOGGER.info(
                    "Resolved SFT GPT-OSS model from latest warmup log %s: %s",
                    log_dir,
                    sft_model,
                )

        if sft_model:
            specs.append(
                ModelSpec(
                    label=_model_label(args.sft_label),
                    model=sft_model,
                    api_key_env=str(args.sft_api_key_env),
                    base_url=str(args.sft_base_url) if args.sft_base_url else None,
                )
            )
        elif not args.skip_missing_keys and not args.dry_run_noop:
            raise RuntimeError(
                "Missing SFT GPT-OSS model. Pass --sft-model or set "
                "SFT_GPT_OSS_MODEL/TINKER_SAMPLER_MODEL, pass --sft-log-dir "
                "for a warmup log containing checkpoints.jsonl, or use --no-sft."
            )

    if not args.no_openai:
        for model in [item.strip() for item in str(args.openai_models).split(",")]:
            if not model:
                continue
            specs.append(
                ModelSpec(
                    label=_model_label(model),
                    model=model,
                    api_key_env=str(args.openai_api_key_env),
                    base_url=str(args.openai_base_url) if args.openai_base_url else None,
                )
            )

    if args.only:
        wanted = {
            _model_label(item)
            for item in str(args.only).split(",")
            if item.strip()
        }
        specs = [spec for spec in specs if spec.label in wanted]
        missing = wanted - {spec.label for spec in specs}
        if missing:
            raise RuntimeError(f"--only referenced unknown model labels: {sorted(missing)}")

    if not specs:
        raise RuntimeError("No model specs selected.")
    return specs


def _client_for_spec(spec: ModelSpec) -> AsyncOpenAI:
    api_key = os.getenv(spec.api_key_env)
    if not api_key:
        raise RuntimeError(
            f"Missing API key for {spec.label}: env var {spec.api_key_env} is not set."
        )
    kwargs: dict[str, Any] = {"api_key": api_key}
    if spec.base_url:
        kwargs["base_url"] = spec.base_url
    return AsyncOpenAI(**kwargs)


async def _async_main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, str(args.log_level).upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("matplotlib").setLevel(logging.WARNING)
    logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)

    episode_index = Path(args.episode_index).expanduser().resolve()
    all_episode_dates = _load_episode_dates(episode_index)
    if args.episode_date not in all_episode_dates:
        raise ValueError(
            f"Unknown episode date {args.episode_date!r}. Available dates: {all_episode_dates}"
        )
    seed_dir = _episode_seed_dir(episode_index, args.episode_date)

    horizon_days = int(args.horizon_days)
    if horizon_days <= 0:
        raise ValueError("--horizon-days must be positive.")
    commit_window_days = int(FashionstoreenvEnvironment.COMMIT_WINDOW_DAYS)
    max_windows = (
        int(args.max_windows)
        if args.max_windows is not None
        else int(math.ceil(horizon_days / commit_window_days))
    )
    if max_windows <= 0:
        raise ValueError("--max-windows must be positive.")

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    run_id = args.run_id or f"model_compare_365_{timestamp}"
    output_dir = (
        Path(args.output_dir).expanduser()
        if args.output_dir
        else DEFAULT_LOG_ROOT / run_id
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = (
        Path(args.metrics_out).expanduser()
        if args.metrics_out
        else output_dir / "365_day_model_compare.csv"
    )
    graph_path = (
        Path(args.graph_out).expanduser()
        if args.graph_out
        else output_dir / "365_day_model_compare.png"
    )
    metrics_path.parent.mkdir(parents=True, exist_ok=True)

    specs = _build_model_specs(args)
    runnable_specs: list[ModelSpec] = []
    for spec in specs:
        if args.dry_run_noop or os.getenv(spec.api_key_env):
            runnable_specs.append(spec)
            continue
        if args.skip_missing_keys:
            LOGGER.warning(
                "Skipping %s because %s is not set.",
                spec.label,
                spec.api_key_env,
            )
            continue
        raise RuntimeError(
            f"Missing API key for {spec.label}: env var {spec.api_key_env} is not set."
        )
    if not runnable_specs:
        raise RuntimeError("No runnable models after API-key filtering.")

    all_rows: list[dict[str, Any]] = []
    LOGGER.info("Writing metrics to %s", metrics_path)
    with metrics_path.open("w", newline="", encoding="utf-8") as csv_handle:
        writer = csv.DictWriter(csv_handle, fieldnames=CSV_COLUMNS)
        writer.writeheader()

        for spec in runnable_specs:
            client = (
                AsyncOpenAI(api_key="dry-run")
                if args.dry_run_noop
                else _client_for_spec(spec)
            )
            rows = await _run_model(
                spec=spec,
                run_id=run_id,
                client=client,
                csv_writer=writer,
                csv_handle=csv_handle,
                episode_date=str(args.episode_date),
                seed_dir=seed_dir,
                horizon_days=horizon_days,
                max_windows=max_windows,
                max_tool_rounds=int(args.max_tool_rounds),
                max_tool_calls_per_turn=int(args.max_tool_calls_per_turn),
                order_candidate_limit=int(args.order_candidate_limit),
                stock_candidate_limit=int(args.stock_candidate_limit),
                temperature=float(args.temperature),
                use_json_mode=not args.no_json_mode,
                use_parallel_tool_calls=not args.no_parallel_tool_calls,
                dry_run_noop=bool(args.dry_run_noop),
            )
            all_rows.extend(rows)

    _plot_results(all_rows, graph_path)

    if all_rows:
        LOGGER.info("Final results:")
        for spec in runnable_specs:
            model_rows = [row for row in all_rows if row["model_label"] == spec.label]
            if not model_rows:
                continue
            final = model_rows[-1]
            LOGGER.info(
                "%s: windows=%s day=%s cumulative_reward=%.4f profit_delta=%.0f crashed=%s",
                spec.label,
                final["window_idx"],
                final["simulated_day"],
                final["cumulative_reward"],
                final["profit_delta_inr"],
                bool(final["crashed"]),
            )
    LOGGER.info("Graph written to %s", graph_path)
    return 0


def main() -> None:
    raise SystemExit(asyncio.run(_async_main()))


if __name__ == "__main__":
    main()
