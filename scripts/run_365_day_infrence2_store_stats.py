"""Run infrence2-style GPT agents for 365 days and save daily store stats.

The Fashion Store simulator commits one action over a 3-day window. This runner
uses the same prompt/tool/action parsing loop as ``infrence2.py`` for each
decision window, then writes one CSV row for every committed simulated day.

Examples:

    python -m scripts.run_365_day_infrence2_store_stats

    python -m scripts.run_365_day_infrence2_store_stats \
        --models gpt-5.4-mini,gpt-5.4 \
        --output-csv logs/gpt54_365_store_stats.csv

    python -m scripts.run_365_day_infrence2_store_stats --dry-run-noop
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

from infrence2 import (  # noqa: E402
    _action_summary_for_stdout,
    _build_action_history_summary,
    _build_task_system_prompt,
    _format_observation,
    _parse_action,
    _sanitize_action_for_observation,
    fetch_llm_traced_response,
    parse_llm_action_json,
)
from models import FashionstoreenvAction, FashionstoreenvObservation, NoteOperation  # noqa: E402
from server.fashionStoreEnv_environment import FashionstoreenvEnvironment  # noqa: E402

LOGGER = logging.getLogger(__name__)

DEFAULT_EPISODE_INDEX = PACKAGE_DIR / "data" / "episodes" / "index.json"
DEFAULT_EPISODE_DATE = "2026-01-01"
DEFAULT_LOG_ROOT = PACKAGE_DIR / "logs"

CSV_COLUMNS = [
    "run_id",
    "model_label",
    "model_name",
    "base_url",
    "episode_date",
    "window_idx",
    "decision_day",
    "committed_day",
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
    "active_action_ids",
    "daily_revenue_inr",
    "daily_cogs_inr",
    "daily_gross_profit_inr",
    "daily_operating_expense_inr",
    "daily_recurring_cost_inr",
    "daily_units_sold",
    "daily_unmet_demand",
    "n_orders",
    "n_price_updates",
    "n_action_ids",
    "tool_rounds",
    "tool_calls",
    "invalid_action",
    "error",
    "done",
    "done_reason",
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


class DailyStatsEnvironment(FashionstoreenvEnvironment):
    """Fashion store environment that records end-of-day store snapshots."""

    def reset(self) -> FashionstoreenvObservation:
        obs = super().reset()
        self._runtime["daily_store_history"] = []
        return obs

    def _simulate_days(self, runtime: dict[str, Any], days: int) -> dict[str, float]:
        recurring_costs_paid = 0.0
        total_revenue = 0.0
        total_cogs = 0.0
        total_units_sold = 0.0
        total_unmet_demand = 0.0

        for _ in range(days):
            self._refresh_daily_demand_scores(runtime)
            recurring_cost = self._active_recurring_cost(runtime)
            revenue, cogs, units_sold, unmet_demand = self._run_daily_sales(runtime)
            daily_expense = 6500.0 + recurring_cost
            runtime["store"]["bank_balance_inr"] += revenue - daily_expense
            runtime["store"]["cumulative_profit_inr"] += revenue - cogs - daily_expense

            recurring_costs_paid += recurring_cost
            total_revenue += revenue
            total_cogs += cogs
            total_units_sold += units_sold
            total_unmet_demand += unmet_demand

            self._advance_pending_orders(runtime)
            self._prune_sold_out_stock(runtime)
            runtime.setdefault("daily_store_history", []).append(
                self._daily_store_snapshot(
                    runtime=runtime,
                    revenue=revenue,
                    cogs=cogs,
                    units_sold=units_sold,
                    unmet_demand=unmet_demand,
                    recurring_cost=recurring_cost,
                    daily_expense=daily_expense,
                )
            )
            self._advance_date(runtime)
            self._refresh_daily_demand_scores(runtime)

        return {
            "days_simulated": float(days),
            "revenue_inr": total_revenue,
            "cogs_inr": total_cogs,
            "units_sold": total_units_sold,
            "unmet_demand": total_unmet_demand,
            "recurring_costs_paid_inr": recurring_costs_paid,
        }

    def _daily_store_snapshot(
        self,
        *,
        runtime: dict[str, Any],
        revenue: float,
        cogs: float,
        units_sold: float,
        unmet_demand: float,
        recurring_cost: float,
        daily_expense: float,
    ) -> dict[str, Any]:
        store = runtime["store"]
        inventory_value = sum(float(row["stock_value"]) for row in runtime["stock"])
        return {
            "day": int(store["day"]),
            "date": store["date"],
            "bank_balance_inr": float(store["bank_balance_inr"]),
            "cumulative_profit_inr": float(store["cumulative_profit_inr"]),
            "inventory_value_inr": float(inventory_value),
            "total_asset_inr": float(store["bank_balance_inr"]) + float(inventory_value),
            "customer_satisfaction": float(store["customer_satisfaction"]),
            "daily_sales_capacity": float(store["daily_sales_capacity"]),
            "total_skus": len(runtime["stock"]),
            "pending_orders": len(runtime["pending_orders"]),
            "active_action_ids": sorted(runtime["active_action_ids"]),
            "daily_revenue_inr": float(revenue),
            "daily_cogs_inr": float(cogs),
            "daily_gross_profit_inr": float(revenue - cogs),
            "daily_operating_expense_inr": float(daily_expense),
            "daily_recurring_cost_inr": float(recurring_cost),
            "daily_units_sold": float(units_sold),
            "daily_unmet_demand": float(unmet_demand),
        }


class LocalInfrence2ToolEnv:
    """Async tool adapter so infrence2 can drive the in-process environment."""

    def __init__(self, env: DailyStatsEnvironment) -> None:
        self._env = env

    async def buying_search(
        self,
        *,
        query: str,
        gender: str,
        limit: int = 10,
    ) -> Any:
        return await asyncio.to_thread(
            self._env.buying_search,
            query=query,
            gender=gender,
            limit=limit,
        )

    async def social_media(self, *, days: int = 3, mode: str = "compact") -> Any:
        return await asyncio.to_thread(self._env.social_media, days=days, mode=mode)

    async def edit_notes(self, operations: list[NoteOperation]) -> Any:
        return await asyncio.to_thread(self._env.edit_notes, operations)


def _slug(value: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", value.strip())
    return slug.strip("_") or "model"


def _model_label(value: str) -> str:
    return _slug(value.replace("-", "_").replace(".", "_"))


def _round(value: Any, digits: int = 2) -> float:
    try:
        return round(float(value), digits)
    except Exception:
        return 0.0


def _load_episode_dates(index_path: Path) -> list[str]:
    if not index_path.exists():
        raise FileNotFoundError(f"Episode index not found at {index_path}.")
    with index_path.open(encoding="utf-8") as handle:
        payload = json.load(handle)
    episodes = payload.get("episodes")
    if not isinstance(episodes, list) or not episodes:
        raise ValueError(f"Episode index {index_path} did not list any dates.")
    return [str(date) for date in episodes]


def _episode_seed_dir(index_path: Path, episode_date: str) -> Path:
    seed_dir = index_path.parent / episode_date
    if not seed_dir.exists():
        raise FileNotFoundError(f"Missing episode seed dir {seed_dir}.")
    return seed_dir


def _done_reason(obs: FashionstoreenvObservation) -> str:
    metadata = obs.metadata or {}
    if isinstance(metadata, dict):
        return str(metadata.get("done_reason") or "")
    return ""


def _task_for_horizon(*, horizon_days: int, max_windows: int) -> dict[str, Any]:
    return {
        "name": f"fashion_store_{horizon_days}_day_run",
        "description": (
            f"Run the fashion store profitably over {max_windows} decision windows "
            f"({horizon_days} simulated days; each window commits 3 days)."
        ),
        "max_steps": max_windows,
        "success_threshold": 0.5,
    }


def _build_daily_row(
    *,
    run_id: str,
    spec: ModelSpec,
    episode_date: str,
    window_idx: int,
    decision_day: int,
    starting_profit: float,
    env_reward: float,
    cumulative_reward: float,
    action_result: ActionResult,
    day_stats: dict[str, Any],
    invalid_action: bool,
    done: bool,
    done_reason: str,
    elapsed_s: float,
) -> dict[str, Any]:
    return {
        "run_id": run_id,
        "model_label": spec.label,
        "model_name": spec.model,
        "base_url": spec.base_url or "",
        "episode_date": episode_date,
        "window_idx": window_idx,
        "decision_day": decision_day,
        "committed_day": int(day_stats["day"]),
        "store_date": day_stats["date"],
        "env_reward": _round(env_reward, 8),
        "cumulative_reward": _round(cumulative_reward, 8),
        "average_reward": _round(cumulative_reward / max(1, window_idx), 8),
        "cumulative_profit_inr": _round(day_stats["cumulative_profit_inr"], 2),
        "profit_delta_inr": _round(day_stats["cumulative_profit_inr"] - starting_profit, 2),
        "bank_balance_inr": _round(day_stats["bank_balance_inr"], 2),
        "inventory_value_inr": _round(day_stats["inventory_value_inr"], 2),
        "total_asset_inr": _round(day_stats["total_asset_inr"], 2),
        "customer_satisfaction": _round(day_stats["customer_satisfaction"], 2),
        "daily_sales_capacity": _round(day_stats["daily_sales_capacity"], 2),
        "total_skus": int(day_stats["total_skus"]),
        "pending_orders": int(day_stats["pending_orders"]),
        "active_action_ids": json.dumps(day_stats["active_action_ids"]),
        "daily_revenue_inr": _round(day_stats["daily_revenue_inr"], 2),
        "daily_cogs_inr": _round(day_stats["daily_cogs_inr"], 2),
        "daily_gross_profit_inr": _round(day_stats["daily_gross_profit_inr"], 2),
        "daily_operating_expense_inr": _round(day_stats["daily_operating_expense_inr"], 2),
        "daily_recurring_cost_inr": _round(day_stats["daily_recurring_cost_inr"], 2),
        "daily_units_sold": _round(day_stats["daily_units_sold"], 2),
        "daily_unmet_demand": _round(day_stats["daily_unmet_demand"], 2),
        "n_orders": len(action_result.action.orders),
        "n_price_updates": len(action_result.action.prices or []),
        "n_action_ids": len(action_result.action.action_ids),
        "tool_rounds": int(action_result.tool_rounds),
        "tool_calls": int(action_result.tool_calls),
        "invalid_action": int(invalid_action),
        "error": action_result.error or "",
        "done": int(done),
        "done_reason": done_reason,
        "elapsed_s": _round(elapsed_s, 3),
        "raw_action_json": json.dumps(action_result.raw_action, ensure_ascii=False),
    }


async def _fetch_action(
    *,
    client: AsyncOpenAI,
    spec: ModelSpec,
    tool_env: LocalInfrence2ToolEnv,
    obs: FashionstoreenvObservation,
    observation_text: str,
    last_reward: float,
    action_history: list[str],
    task_system_prompt: str,
    window_idx: int,
    max_tool_rounds: int,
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

    final_response = ""
    try:
        trace = await fetch_llm_traced_response(
            client,
            tool_env,  # type: ignore[arg-type]
            window_idx,
            obs,
            observation_text,
            last_reward,
            action_history,
            task_system_prompt,
            model_name=spec.model,
            max_tool_rounds=max_tool_rounds,
        )
        final_response = trace.final_response
        raw_action = parse_llm_action_json(trace.final_response)
        if not isinstance(raw_action, dict):
            raise ValueError("action JSON must be an object")
        action = _sanitize_action_for_observation(_parse_action(raw_action), obs)
        return ActionResult(
            raw_action=raw_action,
            action=action,
            final_response=trace.final_response,
            error="tool_round_budget_exhausted" if trace.exhausted_tool_rounds else None,
            tool_rounds=sum(1 for round_trace in trace.rounds if round_trace.tool_calls),
            tool_calls=sum(len(round_trace.tool_calls) for round_trace in trace.rounds),
        )
    except Exception as exc:
        return ActionResult(
            raw_action={},
            action=FashionstoreenvAction(),
            final_response=final_response,
            error=str(exc),
            tool_rounds=max_tool_rounds,
            tool_calls=0,
        )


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
    dry_run_noop: bool,
) -> list[dict[str, Any]]:
    env = DailyStatsEnvironment(data_dir=seed_dir)
    env.EPISODE_HORIZON_DAYS = int(horizon_days)
    obs = env.reset()
    tool_env = LocalInfrence2ToolEnv(env)
    task_system_prompt = _build_task_system_prompt(
        _task_for_horizon(horizon_days=horizon_days, max_windows=max_windows)
    )
    observation_text = _format_observation(obs)
    action_history: list[str] = []
    rows: list[dict[str, Any]] = []
    history_offset = 0
    starting_profit = float(env._runtime["store"]["cumulative_profit_inr"])
    last_reward = 0.0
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
            tool_env=tool_env,
            obs=obs,
            observation_text=observation_text,
            last_reward=last_reward,
            action_history=action_history,
            task_system_prompt=task_system_prompt,
            window_idx=window_idx,
            max_tool_rounds=max_tool_rounds,
            dry_run_noop=dry_run_noop,
        )

        invalid_action = bool(action_result.error)
        try:
            obs = env.step(action_result.action)
        except Exception as exc:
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
        last_reward = env_reward
        cumulative_reward += env_reward
        observation_text = _format_observation(obs)
        done_reason = _done_reason(obs)
        daily_history = env._runtime.get("daily_store_history", [])
        new_day_stats = daily_history[history_offset:]
        history_offset = len(daily_history)

        for day_stats in new_day_stats:
            if int(day_stats["day"]) > horizon_days:
                continue
            row = _build_daily_row(
                run_id=run_id,
                spec=spec,
                episode_date=episode_date,
                window_idx=window_idx,
                decision_day=decision_day,
                starting_profit=starting_profit,
                env_reward=env_reward,
                cumulative_reward=cumulative_reward,
                action_result=action_result,
                day_stats=day_stats,
                invalid_action=invalid_action,
                done=bool(obs.done),
                done_reason=done_reason,
                elapsed_s=elapsed_s,
            )
            csv_writer.writerow(row)
            csv_handle.flush()
            rows.append(row)

        raw_action_for_history = action_result.raw_action or {
            "reasoning": action_result.error or "invalid action",
            "orders": [],
            "prices": [],
            "action_ids": [],
            "notes": [],
        }
        action_history.append(
            _build_action_history_summary(
                window_idx,
                raw_action_for_history,
                env_reward,
                obs,
            )
        )

        LOGGER.info(
            "%s window %03d/%03d committed day %s reward=%.4f profit=%.0f action=%s",
            spec.label,
            window_idx,
            max_windows,
            min(horizon_days, int(obs.store.day) - 1),
            env_reward,
            float(obs.store.cumulative_profit_inr),
            _action_summary_for_stdout(raw_action_for_history),
        )

        if obs.done:
            break

    return rows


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
        "--models",
        default="gpt-5.4-mini,gpt-5.4",
        help="Comma-separated OpenAI model names to run.",
    )
    parser.add_argument("--api-key-env", default="OPENAI_API_KEY")
    parser.add_argument("--base-url", default=os.getenv("OPENAI_BASE_URL"))
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--output-csv", default=None)
    parser.add_argument("--max-tool-rounds", type=int, default=4)
    parser.add_argument(
        "--skip-missing-keys",
        action="store_true",
        help="Skip the run when the selected API key env var is missing.",
    )
    parser.add_argument(
        "--dry-run-noop",
        action="store_true",
        help="Do not call model APIs; run no-op actions for smoke testing CSV output.",
    )
    parser.add_argument("--log-level", default="INFO")
    return parser


def _build_model_specs(args: argparse.Namespace) -> list[ModelSpec]:
    specs = [
        ModelSpec(
            label=_model_label(model),
            model=model,
            api_key_env=str(args.api_key_env),
            base_url=str(args.base_url) if args.base_url else None,
        )
        for model in [item.strip() for item in str(args.models).split(",")]
        if model.strip()
    ]
    if not specs:
        raise RuntimeError("No models selected. Pass --models gpt-5.4-mini,gpt-5.4.")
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

    episode_index = Path(args.episode_index).expanduser().resolve()
    episode_dates = _load_episode_dates(episode_index)
    if args.episode_date not in episode_dates:
        raise ValueError(
            f"Unknown episode date {args.episode_date!r}. Available dates: {episode_dates}"
        )
    seed_dir = _episode_seed_dir(episode_index, str(args.episode_date))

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
    run_id = args.run_id or f"infrence2_365_store_stats_{timestamp}"
    output_dir = (
        Path(args.output_dir).expanduser()
        if args.output_dir
        else DEFAULT_LOG_ROOT / run_id
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    output_csv = (
        Path(args.output_csv).expanduser()
        if args.output_csv
        else output_dir / "store_stats_365.csv"
    )
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    specs = _build_model_specs(args)
    runnable_specs: list[ModelSpec] = []
    for spec in specs:
        if args.dry_run_noop or os.getenv(spec.api_key_env):
            runnable_specs.append(spec)
            continue
        if args.skip_missing_keys:
            LOGGER.warning("Skipping %s because %s is not set.", spec.label, spec.api_key_env)
            continue
        raise RuntimeError(
            f"Missing API key for {spec.label}: env var {spec.api_key_env} is not set."
        )
    if not runnable_specs:
        raise RuntimeError("No runnable models after API-key filtering.")

    all_rows: list[dict[str, Any]] = []
    LOGGER.info("Writing daily store stats to %s", output_csv)
    with output_csv.open("w", newline="", encoding="utf-8") as csv_handle:
        writer = csv.DictWriter(csv_handle, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for spec in runnable_specs:
            client = (
                AsyncOpenAI(api_key="dry-run")
                if args.dry_run_noop
                else _client_for_spec(spec)
            )
            try:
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
                    dry_run_noop=bool(args.dry_run_noop),
                )
                all_rows.extend(rows)
            finally:
                await client.close()

    LOGGER.info("Wrote %d daily rows to %s", len(all_rows), output_csv)
    for spec in runnable_specs:
        model_rows = [row for row in all_rows if row["model_label"] == spec.label]
        if not model_rows:
            continue
        final = model_rows[-1]
        LOGGER.info(
            "%s final_day=%s cash=%.0f profit=%.0f rows=%d",
            spec.label,
            final["committed_day"],
            final["bank_balance_inr"],
            final["cumulative_profit_inr"],
            len(model_rows),
        )
    return 0


def main() -> None:
    raise SystemExit(asyncio.run(_async_main()))


if __name__ == "__main__":
    main()
