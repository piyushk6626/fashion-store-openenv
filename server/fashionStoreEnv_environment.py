"""Fashion Store OpenEnv simulation."""

from __future__ import annotations

import csv
import math
import os
import random
import re
from copy import deepcopy
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np

try:
    from .._compat import Environment, State
    from ..models import (
        AvailableActionSpec,
        BuyingSearchRequest,
        BuyingSearchResult,
        FashionstoreenvAction,
        FashionstoreenvObservation,
        INTERNAL_TOOL_CALL_METADATA_KEY,
        Note,
        NoteOperation,
        NotesRequest,
        OrderRequest,
        PendingOrder,
        PriceUpdate,
        RecentSale,
        SocialMediaRequest,
        SocialPost,
        StockItem,
        StoreActionCatalogItem,
        StoreSnapshot,
        ToolSpec,
    )
    from .buying_search import BuyingSearchClient
except ImportError:  # pragma: no cover - supports direct module imports
    from _compat import Environment, State
    from models import (
        AvailableActionSpec,
        BuyingSearchRequest,
        BuyingSearchResult,
        FashionstoreenvAction,
        FashionstoreenvObservation,
        INTERNAL_TOOL_CALL_METADATA_KEY,
        Note,
        NoteOperation,
        NotesRequest,
        OrderRequest,
        PendingOrder,
        PriceUpdate,
        RecentSale,
        SocialMediaRequest,
        SocialPost,
        StockItem,
        StoreActionCatalogItem,
        StoreSnapshot,
        ToolSpec,
    )
    from server.buying_search import BuyingSearchClient

_PACKAGE_DATA_DIR = Path(__file__).resolve().parents[1] / "data"
DATA_DIR = (
    Path(os.environ["FASHION_STORE_DATA_DIR"]).expanduser().resolve()
    if os.environ.get("FASHION_STORE_DATA_DIR")
    else _PACKAGE_DATA_DIR
)
DEMAND_PATH = _PACKAGE_DATA_DIR / "demand.npz"
SOCIAL_DIR = Path(__file__).resolve().parents[1] / "social_media"
LOCATION_CAPACITY = {"folded": 500, "hanger": 250, "display": 50}
LOCATION_DEMAND_LIFT = {"folded": 0.0, "hanger": 5.0, "display": 10.0}
LOCATION_PLACEMENT_PRIORITY = ("display", "hanger", "folded")
DEFAULT_SELLING_MULTIPLIER = 1.25
DEMAND_PRICE_PENALTY_THRESHOLD_INR = 3000.0
DEMAND_PRICE_PENALTY_STEP_INR = 1000.0
DEMAND_PRICE_PENALTY_RATE = 0.05
SELLER_ETA_PROFILES = {
    "Buying Search": {"offsets": [-1, 0, 1], "weights": [1, 5, 2]},
    "Supplier X": {"offsets": [0, 1, 2], "weights": [3, 3, 1]},
    "Seed": {"offsets": [0], "weights": [1]},
    "Catalog": {"offsets": [0], "weights": [1]},
}


class FashionstoreenvEnvironment(Environment):
    """Simulation for a trend-aware fashion retail store."""

    SUPPORTS_CONCURRENT_SESSIONS: bool = True
    EPISODE_HORIZON_DAYS = 90
    COMMIT_WINDOW_DAYS = 3
    REWARD_HORIZON_DAYS = 6

    def __init__(self, data_dir: Path | str | None = None) -> None:
        self._data_dir = (
            Path(data_dir).expanduser().resolve() if data_dir is not None else DATA_DIR
        )
        self._state = State(episode_id=str(uuid4()), step_count=0)
        self._reset_count = 0
        self._rng = random.Random(0)
        self._buying_search_client = BuyingSearchClient.from_env()
        self._daily_demand = self._load_daily_demand()
        self._runtime = self._build_initial_runtime()

    def reset(self) -> FashionstoreenvObservation:
        """Reset the environment back to the seed CSV state."""

        self._state = State(episode_id=str(uuid4()), step_count=0)
        self._reset_count += 1
        self._rng = random.Random(self._reset_count)
        self._buying_search_client = BuyingSearchClient.from_env()
        self._runtime = self._build_initial_runtime()
        return self._build_observation(
            self._runtime,
            reward=0.0,
            done=False,
            summary=(
                "Fashion store loaded with roughly 500 unique starting SKUs. "
                "Submit one bundled action for the next 3-day decision window."
            ),
            metadata={
                "reset_count": self._reset_count,
                "simulation": {
                    "commit_window_days": self.COMMIT_WINDOW_DAYS,
                    "reward_horizon_days": self.REWARD_HORIZON_DAYS,
                    "episode_horizon_days": self.EPISODE_HORIZON_DAYS,
                },
            },
        )

    def step(self, action: FashionstoreenvAction) -> FashionstoreenvObservation:  # type: ignore[override]
        """Execute one bundled decision window."""

        tool_observation = self._handle_internal_tool_call(action)
        if tool_observation is not None:
            return tool_observation

        self._validate_action(action)
        live_runtime = self._runtime
        start_day = live_runtime["store"]["day"]
        starting_capital = self._capital(live_runtime)
        starting_profit = float(live_runtime["store"]["cumulative_profit_inr"])
        score_before = self._total_product_selling_score(live_runtime)

        prepared_bundle = self._prepare_bundle(action, live_runtime)
        commit_branch = deepcopy(live_runtime)
        reward_branch = deepcopy(live_runtime)
        self._apply_bundle(commit_branch, prepared_bundle)
        self._apply_bundle(reward_branch, prepared_bundle)

        score_after = self._total_product_selling_score(commit_branch)
        next_satisfaction = self._updated_customer_satisfaction(
            live_runtime["store"]["customer_satisfaction"],
            score_before,
            score_after,
        )
        commit_branch["store"]["customer_satisfaction"] = next_satisfaction
        reward_branch["store"]["customer_satisfaction"] = next_satisfaction
        self._update_customer_satisfaction_after_action(commit_branch, prepared_bundle)
        self._update_customer_satisfaction_after_action(reward_branch, prepared_bundle)

        commit_metrics = self._simulate_days(commit_branch, self.COMMIT_WINDOW_DAYS)
        reward_metrics = self._simulate_days(reward_branch, self.REWARD_HORIZON_DAYS)

        ending_capital = self._capital(reward_branch)
        profit_earned = float(reward_branch["store"]["cumulative_profit_inr"]) - starting_profit
        normalized_profit = 0.0 if starting_capital <= 0 else profit_earned / starting_capital
        reward = self._clamp(0.5 + normalized_profit, 0.0, 1.0)

        self._runtime = commit_branch
        self._state.step_count += 1

        done_reason = ""
        if self._runtime["store"]["bank_balance_inr"] < 0:
            done_reason = "bank_balance_below_zero"
        elif self._runtime["store"]["day"] > self.EPISODE_HORIZON_DAYS:
            done_reason = "episode_horizon_reached"
        done = bool(done_reason)

        summary = (
            f"Committed days {start_day}-{self._runtime['store']['day'] - 1}. "
            f"Reward forecast extends through day {reward_branch['store']['day'] - 1}."
        )
        metadata = {
            "reward_breakdown": {
                "starting_capital_inr": self._round(starting_capital),
                "ending_capital_inr": self._round(ending_capital),
                "starting_profit_inr": self._round(starting_profit),
                "ending_profit_inr": self._round(
                    float(reward_branch["store"]["cumulative_profit_inr"])
                ),
                "profit_earned_inr": self._round(profit_earned),
                "normalized_profit": self._round(normalized_profit, digits=6),
                "reward": self._round(reward, digits=6),
                "reward_horizon_days": self.REWARD_HORIZON_DAYS,
                "commit_window_days": self.COMMIT_WINDOW_DAYS,
                "recurring_costs_paid_inr": self._round(
                    reward_metrics["recurring_costs_paid_inr"]
                ),
            },
            "commit_metrics": self._rounded_metrics(commit_metrics),
            "reward_metrics": self._rounded_metrics(reward_metrics),
            "done_reason": done_reason,
        }
        return self._build_observation(
            self._runtime,
            reward=reward,
            done=done,
            summary=summary,
            metadata=metadata,
        )

    @property
    def state(self) -> State:
        """Return the OpenEnv transport state."""

        return self._state

    def buying_search(
        self,
        *,
        query: str,
        gender: str,
        limit: int = 10,
    ) -> list[BuyingSearchResult]:
        """Tool-style product search the agent can use before ordering."""

        request = BuyingSearchRequest(query=query, gender=gender, limit=limit)  # type: ignore[arg-type]
        results = self._buying_search_client.search(
            query=request.query,
            gender=request.gender,
            limit=request.limit,
            day=int(self._runtime["store"]["day"]),
        )
        latest_results = [self._dump(row) for row in results]
        self._runtime["latest_buying_search_results"] = latest_results
        self._runtime["buying_search_results"] = self._merged_search_results(
            self._runtime.get("buying_search_results", []),
            latest_results,
        )
        return results

    def social_media(self, *, days: int = 3, mode: str = "compact") -> list[SocialPost]:
        """Tool-style social-media lookup, capped to the last 30 days."""

        request = SocialMediaRequest(days=days, mode=mode)  # type: ignore[arg-type]
        return [
            SocialPost(**row)
            for row in self._social_posts(
                runtime=self._runtime,
                days=request.days,
                mode=request.mode,
            )
        ]

    def edit_notes(self, operations: list[NoteOperation]) -> list[Note]:
        """Tool-style note editor for strategy memory."""

        self._validate_note_operations(operations)
        self._apply_note_operations(self._runtime, operations)
        return [Note(**row) for row in self._runtime["notes"]]

    def _handle_internal_tool_call(
        self,
        action: FashionstoreenvAction,
    ) -> FashionstoreenvObservation | None:
        metadata = getattr(action, "metadata", {}) or {}
        tool_call = metadata.get(INTERNAL_TOOL_CALL_METADATA_KEY)
        if tool_call is None:
            return None
        if not isinstance(tool_call, dict):
            raise ValueError("Internal tool call metadata must be an object.")

        tool_name = str(tool_call.get("name", "")).lower()
        arguments = tool_call.get("arguments") or {}
        if not isinstance(arguments, dict):
            raise ValueError("Internal tool call arguments must be an object.")

        result = self._execute_internal_tool(tool_name, arguments)
        return self._build_observation(
            self._runtime,
            reward=0.0,
            done=False,
            summary=f"Executed tool {tool_name!r} without advancing the simulation.",
            metadata={
                "tool_call": {"name": tool_name, "arguments": arguments},
                "tool_result": self._dump_tool_result(result),
            },
        )

    def _execute_internal_tool(self, tool_name: str, arguments: dict[str, Any]) -> Any:
        if tool_name == "buying_search":
            return self.buying_search(
                query=str(arguments.get("query", "")),
                gender=str(arguments.get("gender", "unisex")),
                limit=int(arguments.get("limit", 10)),
            )
        if tool_name == "social_media":
            return self.social_media(
                days=int(arguments.get("days", 3)),
                mode=str(arguments.get("mode", "compact")),
            )
        if tool_name == "edit_notes":
            operations = [
                NoteOperation(
                    operation=item["operation"],
                    note_id=item.get("note_id"),
                    text=item.get("text"),
                )
                for item in arguments.get("operations", [])
                if isinstance(item, dict)
            ]
            return self.edit_notes(operations)
        raise ValueError(f"Unknown internal tool call {tool_name!r}.")

    def _build_initial_runtime(self) -> dict[str, Any]:
        store_rows = self._read_csv("store_state.csv")
        stock_rows = self._read_csv("stock.csv")
        demand_rows = self._read_csv("demand_scores.csv")
        pending_order_rows = self._read_csv("pending_orders.csv")
        action_rows = self._read_csv("store_actions.csv")
        if len(store_rows) != 1:
            raise ValueError("store_state.csv must contain exactly one row")

        store_row = store_rows[0]
        demand_by_id = {row["id"]: row for row in demand_rows}
        stock = []
        for row in stock_rows:
            quantity = float(row.get("quantity_on_hand") or 12)
            buying_price = float(row["buying_price"])
            demand_row = demand_by_id.get(row["id"], {})
            stock.append(
                {
                    "id": row["id"],
                    "product_name": row["product_name"],
                    "gender": self._normalize_gender(row["gender"]),
                    "buying_price": buying_price,
                    "date_purchased": row["date_purchased"],
                    "selling_price": float(row["selling_price"]),
                    "location": row["location"],
                    "quantity_on_hand": quantity,
                    "demand_score": float(demand_row.get("demand_score") or 20),
                    "source": demand_row.get("source") or "Seed",
                    "stock_value": buying_price * quantity,
                }
            )

        runtime = {
            "store": {
                "day": int(store_row["day"]),
                "date": store_row["date"],
                "bank_balance_inr": float(store_row["bank_balance_inr"]),
                "customer_satisfaction": float(store_row["customer_satisfaction"]),
                "daily_sales_capacity": float(store_row["daily_sales_capacity"]),
                "cumulative_profit_inr": float(store_row["cumulative_profit_inr"]),
                "sku_capacity": int(store_row["sku_capacity"]),
                "folded_capacity": int(store_row["folded_capacity"]),
                "hanger_capacity": int(store_row["hanger_capacity"]),
                "display_capacity": int(store_row["display_capacity"]),
            },
            "stock": stock,
            "pending_orders": [
                {
                    "order_id": row["order_id"],
                    "product_name": row["product_name"],
                    "gender": self._normalize_gender(row["gender"]),
                    "quantity": int(row["quantity"]),
                    "location": row["location"],
                    "source": row["source"],
                    "buying_price": float(row["buying_price"]),
                    "selling_price": float(row["selling_price"]),
                    "days_remaining": int(row["days_remaining"]),
                    "status": row["status"],
                    "created_day": int(row["created_day"]),
                }
                for row in pending_order_rows
            ],
            "store_actions_catalog": [
                {
                    "action_id": int(row["action_id"]),
                    "description": row["description"],
                    "goal": row.get("goal", ""),
                    "customer_satisfaction_delta": int(row["customer_satisfaction_delta"]),
                    "cost_inr": float(row["cost_inr"]),
                    "recurring_cost_inr": float(row["recurring_cost_inr"]),
                    "daily_sales_capacity_delta": float(row["daily_sales_capacity_delta"]),
                }
                for row in action_rows
            ],
            "active_action_ids": set(),
            "notes": [],
            "sales_history": [],
            "product_catalog": self._build_product_catalog(stock),
            "latest_buying_search_results": [],
            "buying_search_results": [],
            "next_order_id": len(pending_order_rows) + 1,
            "next_note_id": 1,
        }
        self._refresh_daily_demand_scores(runtime)
        self._validate_capacity_invariants(runtime)
        return runtime

    def _read_csv(self, name: str) -> list[dict[str, str]]:
        with (self._data_dir / name).open(newline="", encoding="utf-8") as handle:
            return list(csv.DictReader(handle))

    def _load_daily_demand(self) -> dict[str, Any]:
        path = DEMAND_PATH
        if not path.exists():
            return {
                "id_to_row": {},
                "date_to_column": {},
                "demand": np.empty((0, 0)),
                "catalog_by_product": {},
            }

        with np.load(path, allow_pickle=True) as demand_data:
            required_keys = {"ids", "dates", "demand"}
            missing_keys = required_keys - set(demand_data.files)
            if missing_keys:
                raise KeyError(f"Missing required demand.npz keys: {', '.join(sorted(missing_keys))}")

            ids = [str(product_id) for product_id in demand_data["ids"]]
            dates = [str(raw_date) for raw_date in demand_data["dates"]]
            demand = demand_data["demand"].astype(float)
            catalog_by_product = self._catalog_by_product_from_npz(demand_data)

        return {
            "id_to_row": {product_id: index for index, product_id in enumerate(ids)},
            "date_to_column": {date_key: index for index, date_key in enumerate(dates)},
            "demand": demand,
            "catalog_by_product": catalog_by_product,
        }

    def _validate_action(self, action: FashionstoreenvAction) -> None:
        stock_by_product = {row["product_name"]: row for row in self._runtime["stock"]}
        action_ids = {row["action_id"] for row in self._runtime["store_actions_catalog"]}
        seen_price_products: set[str] = set()
        for update in action.prices or []:
            if update.product not in stock_by_product:
                raise ValueError(f"Cannot set price for unknown stocked SKU {update.product!r}.")
            if update.product in seen_price_products:
                raise ValueError(f"Duplicate price update for {update.product!r}.")
            if update.price is None and update.discount_percent is None and update.location is None:
                raise ValueError("Price updates need price, discount_percent, or location.")
            seen_price_products.add(update.product)
        self._validate_price_location_capacity(action.prices or [])

        seen_action_ids: set[int] = set()
        for action_id in action.action_ids:
            if action_id not in action_ids:
                raise ValueError(f"Unknown store action id {action_id}.")
            if action_id in seen_action_ids:
                raise ValueError(f"Duplicate store action id {action_id}.")
            if action_id in self._runtime["active_action_ids"]:
                raise ValueError(f"Store action {action_id} is already active.")
            seen_action_ids.add(action_id)

        orderable_by_product = self._orderable_results_by_product(self._runtime)
        for order in action.orders:
            if order.product not in orderable_by_product:
                raise ValueError(
                    f"Cannot order {order.product!r}; call buying_search first and use an exact returned product."
                )

        self._validate_note_operations(action.notes)
        self._validate_capacity(action.orders)

    def _prepare_bundle(
        self,
        action: FashionstoreenvAction,
        runtime: dict[str, Any],
    ) -> dict[str, Any]:
        orderable_by_product = self._orderable_results_by_product(runtime)
        stock_by_product = {row["product_name"]: row for row in runtime["stock"]}
        pending_location_by_product = {
            row["product_name"]: row["location"]
            for row in runtime["pending_orders"]
        }
        assigned_order_locations = self._assign_order_locations(action.orders, runtime)
        next_order_id = runtime["next_order_id"]

        prepared_orders = []
        for index, request in enumerate(action.orders):
            result = orderable_by_product.get(request.product)
            if result is None:
                raise ValueError(
                    f"Cannot order {request.product!r}; call buying_search first and use an exact returned product."
                )
            source = result.get("source") or request.source or "Buying Search"
            result_buying_price = float(result["buying_price"])
            result_demand_score = result.get("demand_score")
            if result_demand_score is None:
                result_demand_score = self._price_adjusted_demand_score(
                    self._fallback_order_demand_score(runtime),
                    result_buying_price,
                )

            prepared_orders.append(
                {
                    "order_id": f"FASH-{next_order_id + index:04d}",
                    "id": result.get("id")
                    or f"SKU-{len(runtime['stock']) + next_order_id + index:04d}",
                    "product_name": result["product_name"],
                    "gender": result["gender"],
                    "quantity": int(request.quantity),
                    "location": (
                        assigned_order_locations.get(request.product)
                        or pending_location_by_product.get(request.product)
                        or stock_by_product.get(request.product, {}).get("location")
                        or "folded"
                    ),
                    "source": source,
                    "buying_price": result_buying_price,
                    "selling_price": float(result["default_selling_price"]),
                    "demand_score": float(result_demand_score),
                    "days_remaining": self._sample_actual_eta(
                        source,
                        int(result.get("eta_days") or 3),
                    ),
                    "status": "pending",
                    "created_day": int(runtime["store"]["day"]),
                }
            )

        action_by_id = {row["action_id"]: row for row in runtime["store_actions_catalog"]}
        selected_actions = [deepcopy(action_by_id[action_id]) for action_id in action.action_ids]
        return {
            "price_updates": list(action.prices or []),
            "new_orders": prepared_orders,
            "selected_actions": selected_actions,
            "new_action_ids": list(action.action_ids),
            "note_operations": list(action.notes),
            "customer_satisfaction_delta": sum(
                row["customer_satisfaction_delta"] for row in selected_actions
            ),
        }

    def _apply_bundle(self, runtime: dict[str, Any], bundle: dict[str, Any]) -> None:
        stock_by_product = {row["product_name"]: row for row in runtime["stock"]}
        for update in bundle["price_updates"]:
            self._apply_price_update(stock_by_product[update.product], update)

        for store_action in bundle["selected_actions"]:
            runtime["store"]["bank_balance_inr"] -= store_action["cost_inr"]
            runtime["store"]["cumulative_profit_inr"] -= store_action["cost_inr"]
            runtime["store"]["daily_sales_capacity"] += store_action[
                "daily_sales_capacity_delta"
            ]
            runtime["active_action_ids"].add(store_action["action_id"])

        for order in bundle["new_orders"]:
            runtime["store"]["bank_balance_inr"] -= order["buying_price"] * order["quantity"]
            runtime["pending_orders"].append(deepcopy(order))

        self._apply_note_operations(runtime, bundle["note_operations"])
        runtime["next_order_id"] += len(bundle["new_orders"])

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
            daily_expense = 6500 + recurring_cost
            runtime["store"]["bank_balance_inr"] += revenue - daily_expense
            runtime["store"]["cumulative_profit_inr"] += revenue - cogs - daily_expense

            recurring_costs_paid += recurring_cost
            total_revenue += revenue
            total_cogs += cogs
            total_units_sold += units_sold
            total_unmet_demand += unmet_demand

            self._advance_pending_orders(runtime)
            self._prune_sold_out_stock(runtime)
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

    def _run_daily_sales(self, runtime: dict[str, Any]) -> tuple[float, float, float, float]:
        daily_order_processing = (
            runtime["store"]["daily_sales_capacity"]
            * runtime["store"]["customer_satisfaction"]
            / 100.0
        )
        if daily_order_processing <= 0:
            return 0.0, 0.0, 0.0, 0.0
        daily_unit_capacity = int(math.floor(daily_order_processing + 0.5))
        if daily_unit_capacity <= 0:
            return 0.0, 0.0, 0.0, daily_order_processing

        candidates: list[tuple[dict[str, Any], float]] = []
        total_score = 0.0
        for row in runtime["stock"]:
            if int(row["quantity_on_hand"]) <= 0:
                continue
            score = self._product_selling_score(row)
            if score <= 0:
                continue
            candidates.append((row, score))
            total_score += score

        if total_score <= 0:
            return 0.0, 0.0, 0.0, daily_order_processing

        allocations = []
        for row, score in candidates:
            desired_sales = daily_unit_capacity * score / total_score
            available_units = int(row["quantity_on_hand"])
            allocated_units = min(available_units, int(math.floor(desired_sales)))
            allocations.append(
                {
                    "row": row,
                    "score": score,
                    "desired_sales": desired_sales,
                    "available_units": available_units,
                    "allocated_units": allocated_units,
                }
            )

        remaining_units = min(
            daily_unit_capacity,
            sum(item["available_units"] for item in allocations),
        ) - sum(item["allocated_units"] for item in allocations)
        while remaining_units > 0:
            eligible_allocations = [
                item
                for item in allocations
                if item["allocated_units"] < item["available_units"]
            ]
            if not eligible_allocations:
                break
            eligible_allocations.sort(
                key=lambda item: (
                    item["desired_sales"] - item["allocated_units"],
                    item["score"],
                ),
                reverse=True,
            )
            for item in eligible_allocations:
                if remaining_units <= 0:
                    break
                item["allocated_units"] += 1
                remaining_units -= 1

        revenue = 0.0
        cogs = 0.0
        units_sold = 0.0
        for item in allocations:
            row = item["row"]
            actual_sales = int(item["allocated_units"])
            if actual_sales <= 0:
                continue
            row["quantity_on_hand"] -= actual_sales
            sale_revenue = actual_sales * row["selling_price"]
            sale_cogs = actual_sales * row["buying_price"]
            revenue += sale_revenue
            cogs += sale_cogs
            units_sold += actual_sales
            runtime.setdefault("sales_history", []).append(
                {
                    "day": int(runtime["store"]["day"]),
                    "date": runtime["store"]["date"],
                    "id": row["id"],
                    "product_name": row["product_name"],
                    "gender": row["gender"],
                    "buying_price": row["buying_price"],
                    "selling_price": row["selling_price"],
                    "location": row["location"],
                    "source": row.get("source") or "Seed",
                    "demand_score": row.get("demand_score"),
                    "units_sold": actual_sales,
                    "revenue_inr": sale_revenue,
                    "cogs_inr": sale_cogs,
                }
            )
            self._refresh_stock_value(row)

        unmet_demand = max(0.0, daily_order_processing - units_sold)
        return revenue, cogs, units_sold, unmet_demand

    def _product_selling_score(self, stock_row: dict[str, Any]) -> float:
        demand = float(stock_row["demand_score"]) + LOCATION_DEMAND_LIFT.get(
            stock_row["location"],
            0.0,
        )
        margin = self._margin_percent(stock_row)
        return max(0.0, demand - (margin * 3.0))

    def _refresh_daily_demand_scores(self, runtime: dict[str, Any]) -> None:
        demand = self._daily_demand["demand"]
        if demand.size == 0:
            return

        date_column = self._daily_demand["date_to_column"].get(
            self._demand_file_date_key(runtime["store"]["date"])
        )
        if date_column is None:
            return

        id_to_row = self._daily_demand["id_to_row"]
        for stock_row in runtime["stock"]:
            demand_row = id_to_row.get(stock_row["id"])
            if demand_row is None:
                continue
            stock_row["demand_score"] = self._price_adjusted_demand_score(
                float(demand[demand_row, date_column]),
                float(stock_row["buying_price"]),
            )
            stock_row["source"] = f"demand.npz:{runtime['store']['date']}"

    def _price_adjusted_demand_score(
        self,
        demand_score: float,
        buying_price: float,
    ) -> float:
        if buying_price <= DEMAND_PRICE_PENALTY_THRESHOLD_INR:
            return float(demand_score)

        penalty_steps = (
            buying_price - DEMAND_PRICE_PENALTY_THRESHOLD_INR
        ) / DEMAND_PRICE_PENALTY_STEP_INR
        penalty_factor = max(0.0, 1.0 - (penalty_steps * DEMAND_PRICE_PENALTY_RATE))
        return max(0.0, float(demand_score) * penalty_factor)

    def _fallback_order_demand_score(self, runtime: dict[str, Any]) -> float:
        demand = self._daily_demand["demand"]
        if demand.size == 0:
            return 30.0

        date_column = self._daily_demand["date_to_column"].get(
            self._demand_file_date_key(runtime["store"]["date"])
        )
        if date_column is None:
            return 30.0

        return float(np.median(demand[:, date_column]))

    def _total_product_selling_score(self, runtime: dict[str, Any]) -> float:
        return sum(
            self._product_selling_score(row)
            for row in runtime["stock"]
            if row["quantity_on_hand"] > 0
        )

    def _updated_customer_satisfaction(
        self,
        before_satisfaction: float,
        before_score: float,
        after_score: float,
    ) -> float:
        if after_score <= 0:
            return self._clamp(before_satisfaction, 1.0, 100.0)
        updated = (
            1.0 + ((after_score - before_score) / after_score)
        ) * before_satisfaction
        return self._clamp(updated, 1.0, 100.0)

    def _margin_percent(self, stock_row: dict[str, Any]) -> float:
        selling_price = float(stock_row["selling_price"])
        if selling_price <= 0:
            return 0.0
        return ((selling_price - float(stock_row["buying_price"])) / selling_price) * 100.0

    def _price_factor(self, stock_row: dict[str, Any]) -> float:
        recommended_price = max(1.0, stock_row["buying_price"] * DEFAULT_SELLING_MULTIPLIER)
        ratio = stock_row["selling_price"] / recommended_price
        if ratio < 0.8:
            return 1.35
        if ratio < 1.0:
            return 1.0 + ((1.0 - ratio) * 1.3)
        return max(0.15, 1.0 / (1.0 + ((ratio - 1.0) * 2.8)))

    def _social_product_boost(self, product_name: str, social_posts: list[dict[str, Any]]) -> float:
        tokens = self._tokens(product_name)
        if not tokens:
            return 0.0
        boost = 0.0
        for post in social_posts:
            overlap = tokens.intersection(self._tokens(post["post"]))
            if overlap:
                boost += math.log10(max(1000, int(post["views"]))) * min(3, len(overlap))
        return min(40.0, boost)

    def _age_factor(self, purchased_at: str, current_date: str) -> float:
        age_days = max(0, (self._parse_iso_date(current_date) - self._parse_iso_date(purchased_at)).days)
        if age_days <= 30:
            return 1.0
        if age_days <= 90:
            return max(0.55, 1.0 - ((age_days - 30) / 120))
        return 0.45

    def _advance_pending_orders(self, runtime: dict[str, Any]) -> None:
        remaining_orders = []
        for order in runtime["pending_orders"]:
            order["days_remaining"] -= 1
            if order["days_remaining"] <= 0:
                self._receive_order(runtime, order)
            else:
                remaining_orders.append(order)
        runtime["pending_orders"] = remaining_orders

    def _receive_order(self, runtime: dict[str, Any], order: dict[str, Any]) -> None:
        stock_by_product = {row["product_name"]: row for row in runtime["stock"]}
        if order["product_name"] in stock_by_product:
            stock_row = stock_by_product[order["product_name"]]
            existing_quantity = stock_row["quantity_on_hand"]
            new_quantity = existing_quantity + order["quantity"]
            stock_row["buying_price"] = (
                (existing_quantity * stock_row["buying_price"])
                + (order["quantity"] * order["buying_price"])
            ) / new_quantity
            stock_row["quantity_on_hand"] = new_quantity
            self._refresh_stock_value(stock_row)
            return

        runtime["stock"].append(
            {
                "id": order["id"],
                "product_name": order["product_name"],
                "gender": order["gender"],
                "buying_price": order["buying_price"],
                "date_purchased": runtime["store"]["date"],
                "selling_price": order["selling_price"],
                "location": order["location"],
                "quantity_on_hand": float(order["quantity"]),
                "demand_score": float(order.get("demand_score") or 30.0),
                "source": order["source"],
                "stock_value": order["buying_price"] * order["quantity"],
            }
        )

    def _update_customer_satisfaction_after_action(
        self,
        runtime: dict[str, Any],
        bundle: dict[str, Any],
    ) -> None:
        price_penalty = 0.0
        for update in bundle["price_updates"]:
            stock_row = next(
                row for row in runtime["stock"] if row["product_name"] == update.product
            )
            if stock_row["selling_price"] > stock_row["buying_price"] * DEFAULT_SELLING_MULTIPLIER * 1.5:
                price_penalty += 1.5

        delta = bundle["customer_satisfaction_delta"] - price_penalty
        runtime["store"]["customer_satisfaction"] = self._clamp(
            runtime["store"]["customer_satisfaction"] + delta,
            1.0,
            100.0,
        )

    def _adjust_daily_satisfaction(self, runtime: dict[str, Any], unmet_demand: float) -> None:
        stale_count = sum(
            1
            for row in runtime["stock"]
            if self._age_factor(row["date_purchased"], runtime["store"]["date"]) < 0.6
            and row["quantity_on_hand"] > 0
        )
        stockout_penalty = min(3.5, unmet_demand / 25.0)
        stale_penalty = min(2.0, stale_count / 120.0)
        availability_bonus = 0.3 if unmet_demand < 5 else 0.0
        runtime["store"]["customer_satisfaction"] = self._clamp(
            runtime["store"]["customer_satisfaction"]
            + availability_bonus
            - stockout_penalty
            - stale_penalty,
            1.0,
            100.0,
        )

    def _apply_price_update(self, stock_row: dict[str, Any], update: PriceUpdate) -> None:
        if update.price is not None:
            stock_row["selling_price"] = float(update.price)
        if update.discount_percent is not None:
            stock_row["selling_price"] *= 1.0 - (float(update.discount_percent) / 100.0)
        if update.location is not None:
            stock_row["location"] = update.location
        stock_row["selling_price"] = max(1.0, stock_row["selling_price"])
        self._refresh_stock_value(stock_row)

    def _apply_note_operations(
        self,
        runtime: dict[str, Any],
        operations: list[NoteOperation],
    ) -> None:
        notes_by_id = {row["note_id"]: row for row in runtime["notes"]}
        for operation in operations:
            if operation.operation == "create":
                note_id = f"NOTE-{runtime['next_note_id']:04d}"
                runtime["next_note_id"] += 1
                runtime["notes"].append(
                    {
                        "note_id": note_id,
                        "text": operation.text or "",
                        "created_day": int(runtime["store"]["day"]),
                        "updated_day": int(runtime["store"]["day"]),
                    }
                )
                continue
            if operation.note_id not in notes_by_id:
                raise ValueError(f"Unknown note id {operation.note_id!r}.")
            if operation.operation == "update":
                notes_by_id[operation.note_id]["text"] = operation.text or ""
                notes_by_id[operation.note_id]["updated_day"] = int(runtime["store"]["day"])
                continue
            runtime["notes"] = [
                row for row in runtime["notes"] if row["note_id"] != operation.note_id
            ]

    def _validate_note_operations(self, operations: list[NoteOperation]) -> None:
        existing_note_ids = {row["note_id"] for row in self._runtime["notes"]}
        for operation in operations:
            if operation.operation == "create" and not operation.text:
                raise ValueError("Creating a note requires text.")
            if operation.operation in {"update", "delete"} and not operation.note_id:
                raise ValueError(f"{operation.operation} note operation requires note_id.")
            if operation.operation == "update" and not operation.text:
                raise ValueError("Updating a note requires text.")
            if operation.note_id and operation.note_id not in existing_note_ids:
                raise ValueError(f"Unknown note id {operation.note_id!r}.")

    def _validate_capacity(self, orders: list[OrderRequest]) -> None:
        stock_products = {row["product_name"] for row in self._runtime["stock"]}
        pending_new_products = {
            row["product_name"]
            for row in self._runtime["pending_orders"]
            if row["product_name"] not in stock_products
        }
        projected_new_products = set(pending_new_products)
        location_counts = self._location_counts(include_pending=True)
        for order in orders:
            if order.product in stock_products or order.product in projected_new_products:
                continue
            projected_new_products.add(order.product)
            location = self._first_available_location(location_counts, self._runtime)
            if location is None:
                raise ValueError("No location capacity available for new ordered SKUs.")
            location_counts[location] = location_counts.get(location, 0) + 1

        projected_total = len(stock_products) + len(projected_new_products)
        sku_capacity = int(self._runtime["store"]["sku_capacity"])
        if projected_total > sku_capacity:
            raise ValueError(f"Unique SKU capacity exceeded: {projected_total}/{sku_capacity}.")
        for location, count in location_counts.items():
            capacity = int(self._runtime["store"][f"{location}_capacity"])
            if count > capacity:
                raise ValueError(f"{location} SKU capacity exceeded: {count}/{capacity}.")

    def _location_counts(self, *, include_pending: bool) -> dict[str, int]:
        return self._location_counts_for_runtime(self._runtime, include_pending=include_pending)

    def _location_counts_for_runtime(
        self,
        runtime: dict[str, Any],
        *,
        include_pending: bool,
    ) -> dict[str, int]:
        counts = {location: 0 for location in LOCATION_CAPACITY}
        for row in runtime["stock"]:
            counts[row["location"]] += 1
        if include_pending:
            stock_products = {row["product_name"] for row in runtime["stock"]}
            for row in runtime["pending_orders"]:
                if row["product_name"] not in stock_products:
                    counts[row["location"]] += 1
        return counts

    def _assign_order_locations(
        self,
        orders: list[OrderRequest],
        runtime: dict[str, Any],
    ) -> dict[str, str]:
        stock_products = {row["product_name"] for row in runtime["stock"]}
        projected_new_products = {
            row["product_name"]
            for row in runtime["pending_orders"]
            if row["product_name"] not in stock_products
        }
        location_counts = self._location_counts_for_runtime(runtime, include_pending=True)
        assignments: dict[str, str] = {}
        for order in orders:
            if order.product in stock_products or order.product in projected_new_products:
                continue
            location = self._first_available_location(location_counts, runtime)
            if location is None:
                raise ValueError("No location capacity available for new ordered SKUs.")
            assignments[order.product] = location
            projected_new_products.add(order.product)
            location_counts[location] += 1
        return assignments

    def _first_available_location(
        self,
        location_counts: dict[str, int],
        runtime: dict[str, Any],
    ) -> str | None:
        for location in LOCATION_PLACEMENT_PRIORITY:
            if location_counts[location] < int(runtime["store"][f"{location}_capacity"]):
                return location
        return None

    def _validate_price_location_capacity(self, updates: list[PriceUpdate]) -> None:
        if not any(update.location is not None for update in updates):
            return

        stock_by_product = {row["product_name"]: row for row in self._runtime["stock"]}
        location_counts = self._location_counts(include_pending=True)
        for update in updates:
            if update.location is None:
                continue
            stock_row = stock_by_product[update.product]
            old_location = stock_row["location"]
            new_location = update.location
            if old_location == new_location:
                continue
            location_counts[old_location] -= 1
            location_counts[new_location] = location_counts.get(new_location, 0) + 1
            capacity = int(self._runtime["store"][f"{new_location}_capacity"])
            if location_counts[new_location] > capacity:
                raise ValueError(
                    f"{new_location} SKU capacity exceeded: "
                    f"{location_counts[new_location]}/{capacity}."
                )

    def _social_posts(
        self,
        *,
        runtime: dict[str, Any],
        days: int,
        mode: str,
    ) -> list[dict[str, Any]]:
        current_date = self._parse_iso_date(runtime["store"]["date"])
        bounded_days = max(1, min(int(days), 30))
        rows: list[dict[str, Any]] = []
        for offset in range(bounded_days):
            target_date = current_date - timedelta(days=offset)
            date_key = self._social_file_key(target_date)
            path = SOCIAL_DIR / f"{date_key}.json"
            if not path.exists():
                continue
            import json

            with path.open(encoding="utf-8") as handle:
                day_rows = json.load(handle)
            if mode == "compact":
                day_rows = day_rows[:5]
            rows.extend(day_rows)
        rows.sort(key=lambda row: row["views"], reverse=True)
        return rows if mode == "all" else rows[: max(5, bounded_days * 5)]

    def _search_results_by_product(self, runtime: dict[str, Any]) -> dict[str, dict[str, Any]]:
        return {
            row["product_name"]: row
            for row in runtime.get("buying_search_results", [])
            or runtime.get("latest_buying_search_results", [])
        }

    def _catalog_by_product_from_npz(self, demand_data: Any) -> dict[str, dict[str, Any]]:
        required_keys = {
            "catalog_ids",
            "catalog_product_names",
            "catalog_gender",
            "catalog_buying_price",
            "catalog_default_selling_price",
        }
        if not required_keys.issubset(set(demand_data.files)):
            return {}

        ids = [str(value) for value in demand_data["catalog_ids"]]
        product_names = [str(value).strip() for value in demand_data["catalog_product_names"]]
        raw_titles = (
            [str(value).strip() for value in demand_data["catalog_raw_titles"]]
            if "catalog_raw_titles" in demand_data.files
            else product_names
        )
        raw_title_counts: dict[str, int] = {}
        for raw_title in raw_titles:
            raw_title_counts[raw_title] = raw_title_counts.get(raw_title, 0) + 1
        genders = [self._normalize_gender(str(value)) for value in demand_data["catalog_gender"]]
        buying_prices = demand_data["catalog_buying_price"].astype(float)
        selling_prices = demand_data["catalog_default_selling_price"].astype(float)
        sources = (
            [str(value) for value in demand_data["catalog_source"]]
            if "catalog_source" in demand_data.files
            else ["Catalog"] * len(ids)
        )

        catalog_by_product: dict[str, dict[str, Any]] = {}
        for index, product_id in enumerate(ids):
            product_name = product_names[index]
            if not product_id or not product_name:
                continue
            row = {
                "id": product_id,
                "product_name": product_name,
                "gender": genders[index],
                "buying_price": float(buying_prices[index]),
                "default_selling_price": float(selling_prices[index]),
                "source": sources[index] or "Catalog",
                "eta_days": 3,
            }
            catalog_by_product[product_name] = row
            raw_title = raw_titles[index] if index < len(raw_titles) else ""
            if raw_title and raw_title_counts.get(raw_title, 0) == 1:
                catalog_by_product[raw_title] = row
        return catalog_by_product

    def _build_product_catalog(self, stock: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
        catalog = {
            product_name: deepcopy(row)
            for product_name, row in self._daily_demand.get("catalog_by_product", {}).items()
        }
        for stock_row in stock:
            catalog[stock_row["product_name"]] = self._order_result_from_stock(stock_row)
        return catalog

    def _order_result_from_stock(self, row: dict[str, Any]) -> dict[str, Any]:
        return {
            "id": row["id"],
            "product_name": row["product_name"],
            "gender": row["gender"],
            "buying_price": row["buying_price"],
            "default_selling_price": row["selling_price"],
            "source": row.get("source") or "Seed",
            "demand_score": row.get("demand_score"),
            "eta_days": 3,
        }

    def _pending_order_results_by_product(self, runtime: dict[str, Any]) -> dict[str, dict[str, Any]]:
        return {
            row["product_name"]: {
                "id": row.get("id") or f"PENDING-{row['product_name']}",
                "product_name": row["product_name"],
                "gender": row["gender"],
                "buying_price": row["buying_price"],
                "default_selling_price": row["selling_price"],
                "source": row.get("source") or "Catalog",
                "demand_score": row.get("demand_score"),
                "eta_days": row.get("days_remaining") or 3,
            }
            for row in runtime["pending_orders"]
        }

    def _sales_history_results_by_product(self, runtime: dict[str, Any]) -> dict[str, dict[str, Any]]:
        results: dict[str, dict[str, Any]] = {}
        for row in runtime.get("sales_history", []):
            if not {"gender", "buying_price", "selling_price"}.issubset(row):
                continue
            results[row["product_name"]] = {
                "id": row["id"],
                "product_name": row["product_name"],
                "gender": row["gender"],
                "buying_price": row["buying_price"],
                "default_selling_price": row["selling_price"],
                "source": row.get("source") or "Catalog",
                "demand_score": row.get("demand_score"),
                "eta_days": 3,
            }
        return results

    def _orderable_results_by_product(self, runtime: dict[str, Any]) -> dict[str, dict[str, Any]]:
        results: dict[str, dict[str, Any]] = {}
        for product_name, row in runtime.get("product_catalog", {}).items():
            results[product_name] = self._catalog_result_for_runtime(row, runtime)
        results.update(self._sales_history_results_by_product(runtime))
        results.update(self._pending_order_results_by_product(runtime))
        results.update(
            {
                row["product_name"]: self._order_result_from_stock(row)
                for row in runtime["stock"]
            }
        )
        results.update(self._search_results_by_product(runtime))
        return results

    def _catalog_result_for_runtime(
        self,
        row: dict[str, Any],
        runtime: dict[str, Any],
    ) -> dict[str, Any]:
        result = deepcopy(row)
        demand_score = self._current_demand_score(
            str(result.get("id", "")),
            runtime,
            buying_price=float(result["buying_price"]),
        )
        if demand_score is not None:
            result["demand_score"] = demand_score
        result.setdefault("source", "Catalog")
        result.setdefault("eta_days", 3)
        return result

    def _current_demand_score(
        self,
        product_id: str,
        runtime: dict[str, Any],
        *,
        buying_price: float | None = None,
    ) -> float | None:
        demand = self._daily_demand["demand"]
        if demand.size == 0:
            return None
        demand_row = self._daily_demand["id_to_row"].get(product_id)
        if demand_row is None:
            return None
        date_column = self._daily_demand["date_to_column"].get(
            self._demand_file_date_key(runtime["store"]["date"])
        )
        if date_column is None:
            return None
        demand_score = float(demand[demand_row, date_column])
        if buying_price is None:
            return demand_score
        return self._price_adjusted_demand_score(demand_score, buying_price)

    def _merged_search_results(
        self,
        existing_results: list[dict[str, Any]],
        latest_results: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        results_by_product = {
            row["product_name"]: row
            for row in existing_results
        }
        results_by_product.update(
            {
                row["product_name"]: row
                for row in latest_results
            }
        )
        return list(results_by_product.values())

    def _active_recurring_cost(self, runtime: dict[str, Any]) -> float:
        actions_by_id = {
            row["action_id"]: row for row in runtime["store_actions_catalog"]
        }
        return float(
            sum(
                actions_by_id[action_id]["recurring_cost_inr"]
                for action_id in runtime["active_action_ids"]
            )
        )

    def _sample_actual_eta(self, source: str, quoted_eta: int) -> int:
        profile = SELLER_ETA_PROFILES.get(source, SELLER_ETA_PROFILES["Buying Search"])
        offset = self._rng.choices(
            profile["offsets"],
            weights=profile["weights"],
            k=1,
        )[0]
        return max(1, quoted_eta + int(offset))

    def _advance_date(self, runtime: dict[str, Any]) -> None:
        runtime["store"]["day"] += 1
        next_date = self._parse_iso_date(runtime["store"]["date"]) + timedelta(days=1)
        runtime["store"]["date"] = next_date.isoformat()

    def _capital(self, runtime: dict[str, Any]) -> float:
        return runtime["store"]["bank_balance_inr"] + sum(
            row["stock_value"] for row in runtime["stock"]
        )

    def _refresh_stock_value(self, stock_row: dict[str, Any]) -> None:
        stock_row["stock_value"] = stock_row["buying_price"] * stock_row["quantity_on_hand"]

    def _prune_sold_out_stock(self, runtime: dict[str, Any]) -> None:
        runtime["stock"] = [
            row for row in runtime["stock"] if float(row["quantity_on_hand"]) > 0
        ]

    def _recent_sales_by_sku(
        self,
        runtime: dict[str, Any],
        *,
        days: int = 3,
        limit: int = 25,
    ) -> list[dict[str, Any]]:
        current_day = int(runtime["store"]["day"])
        start_day = max(1, current_day - days)
        sales_by_sku: dict[str, dict[str, Any]] = {}

        for sale in runtime.get("sales_history", []):
            sale_day = int(sale["day"])
            if sale_day < start_day or sale_day >= current_day:
                continue

            sku = str(sale["id"])
            summary = sales_by_sku.setdefault(
                sku,
                {
                    "id": sku,
                    "product_name": sale["product_name"],
                    "units_sold": 0.0,
                    "revenue_inr": 0.0,
                },
            )
            summary["units_sold"] += float(sale["units_sold"])
            summary["revenue_inr"] += float(sale["revenue_inr"])

        rows = list(sales_by_sku.values())
        rows.sort(key=lambda row: (row["units_sold"], row["revenue_inr"]), reverse=True)
        return rows[:limit]

    def _build_observation(
        self,
        runtime: dict[str, Any],
        *,
        reward: float,
        done: bool,
        summary: str,
        metadata: dict[str, Any],
    ) -> FashionstoreenvObservation:
        active_action_ids = sorted(runtime["active_action_ids"])
        return FashionstoreenvObservation(
            store=StoreSnapshot(
                day=int(runtime["store"]["day"]),
                date=runtime["store"]["date"],
                bank_balance_inr=self._round(runtime["store"]["bank_balance_inr"]),
                customer_satisfaction=self._round(runtime["store"]["customer_satisfaction"]),
                daily_sales_capacity=self._round(runtime["store"]["daily_sales_capacity"]),
                cumulative_profit_inr=self._round(runtime["store"]["cumulative_profit_inr"]),
                active_action_ids=active_action_ids,
                active_recurring_cost_inr=self._round(self._active_recurring_cost(runtime)),
                total_skus=len(runtime["stock"]),
                sku_capacity=int(runtime["store"]["sku_capacity"]),
                folded_capacity=int(runtime["store"]["folded_capacity"]),
                hanger_capacity=int(runtime["store"]["hanger_capacity"]),
                display_capacity=int(runtime["store"]["display_capacity"]),
                episode_horizon_days=self.EPISODE_HORIZON_DAYS,
                commit_window_days=self.COMMIT_WINDOW_DAYS,
                reward_horizon_days=self.REWARD_HORIZON_DAYS,
            ),
            stock=[
                StockItem(
                    id=row["id"],
                    product_name=row["product_name"],
                    gender=row["gender"],
                    buying_price=self._round(row["buying_price"]),
                    date_purchased=row["date_purchased"],
                    selling_price=self._round(row["selling_price"]),
                    location=row["location"],
                    quantity_on_hand=self._round(row["quantity_on_hand"]),
                    stock_value=self._round(row["stock_value"]),
                )
                for row in runtime["stock"]
            ],
            pending_orders=[PendingOrder(**row) for row in runtime["pending_orders"]],
            store_actions=[
                StoreActionCatalogItem(
                    **row,
                    is_active=row["action_id"] in runtime["active_action_ids"],
                )
                for row in runtime["store_actions_catalog"]
            ],
            notes=[Note(**row) for row in runtime["notes"]],
            social_feed=[
                SocialPost(**row)
                for row in self._social_posts(runtime=runtime, days=3, mode="compact")
            ],
            recent_sales=[
                RecentSale(
                    id=row["id"],
                    product_name=row["product_name"],
                    units_sold=self._round(row["units_sold"]),
                    revenue_inr=self._round(row["revenue_inr"]),
                )
                for row in self._recent_sales_by_sku(runtime, days=self.COMMIT_WINDOW_DAYS)
            ],
            latest_buying_search_results=[
                BuyingSearchResult(**row)
                for row in runtime.get("latest_buying_search_results", [])
            ],
            available_action=self._available_action_spec(),
            summary=summary,
            reward=reward,
            done=done,
            metadata=metadata,
        )

    def _available_action_spec(self) -> AvailableActionSpec:
        return AvailableActionSpec(
            name="action",
            description=(
                "Submit one bundled business action for the next 3 committed days. "
                "Use separate tools for buying search, social history, and notes lookup."
            ),
            pass_action=FashionstoreenvAction(),
            example_action=FashionstoreenvAction(
                orders=[
                    OrderRequest(
                        product="Oversized Wool Coat Supplier Option 1",
                        gender="female",
                        quantity=8,
                    )
                ],
                prices=[
                    PriceUpdate(
                        product="Amethyst Purple Co-Ord Set Knit Cardigan And Trousers SKU 004",
                        discount_percent=10,
                        location="hanger",
                    )
                ],
                action_ids=[1],
                notes=[
                    NoteOperation(
                        operation="create",
                        text="Watch coat and knitwear demand before the winter peak.",
                    )
                ],
            ),
            tools=[
                ToolSpec(
                    name="buying_search",
                    description="Search concrete products by query, gender, and limit.",
                    input_schema=self._model_schema(BuyingSearchRequest),
                    notes=["Returned product names can be ordered in the next bundled action."],
                ),
                ToolSpec(
                    name="social_media",
                    description="Read recent posts in compact or all mode, capped at 30 days.",
                    input_schema=self._model_schema(SocialMediaRequest),
                ),
                ToolSpec(
                    name="edit_notes",
                    description=(
                        "Create, update, or delete strategy notes. "
                        "Read current notes from observation.notes."
                    ),
                    input_schema=self._model_schema(NotesRequest),
                ),
            ],
            notes=[
                "Unique SKU capacity is 800; units do not count toward the capacity limit.",
                "Location capacity: folded=500, hanger=250, display=50.",
                "Default selling price for newly bought SKUs is 1.25 * buying_price.",
                "Higher prices reduce demand and realized sales capacity; discounts increase conversion but reduce margin.",
                "Store actions are durable for the rest of the episode; recurring costs are paid every simulated day after activation.",
                "Treat each action goal as a use case, not a guaranteed outcome; activate actions only when cash, inventory, and demand signals match.",
            ],
        )

    def _validate_capacity_invariants(self, runtime: dict[str, Any]) -> None:
        if len(runtime["stock"]) > int(runtime["store"]["sku_capacity"]):
            raise ValueError("Seed stock exceeds unique SKU capacity.")
        counts = {location: 0 for location in LOCATION_CAPACITY}
        for row in runtime["stock"]:
            counts[row["location"]] += 1
        for location, count in counts.items():
            capacity = int(runtime["store"][f"{location}_capacity"])
            if count > capacity:
                raise ValueError(f"Seed stock exceeds {location} capacity.")

    def _normalize_gender(self, value: str) -> str:
        normalized = value.strip().lower()
        if normalized in {"male", "female", "unisex"}:
            return normalized
        return "unisex"

    def _parse_iso_date(self, value: str) -> date:
        return datetime.strptime(value, "%Y-%m-%d").date()

    def _demand_file_date_key(self, value: str) -> str:
        parsed_date = self._parse_iso_date(value)
        return f"{parsed_date.month}-{parsed_date.day}-{parsed_date.year}"

    def _social_file_key(self, value: date) -> str:
        return f"{value.month}_{value.day}_{value.year}"

    def _tokens(self, value: str) -> set[str]:
        stopwords = {"and", "with", "for", "the", "sku", "men", "women", "male", "female"}
        return {
            token
            for token in re.findall(r"[a-z0-9]+", value.lower())
            if len(token) > 2 and token not in stopwords
        }

    def _dump(self, model: Any) -> dict[str, Any]:
        if hasattr(model, "model_dump"):
            return model.model_dump()
        if hasattr(model, "dict"):
            return model.dict()
        return dict(model)

    def _dump_tool_result(self, result: Any) -> Any:
        if isinstance(result, list):
            return [self._dump_tool_result(item) for item in result]
        if hasattr(result, "model_dump") or hasattr(result, "dict"):
            return self._dump(result)
        if isinstance(result, dict):
            return {key: self._dump_tool_result(value) for key, value in result.items()}
        return result

    def _model_schema(self, model: Any) -> dict[str, Any]:
        if hasattr(model, "model_json_schema"):
            return model.model_json_schema()
        return model.schema()

    def _rounded_metrics(self, metrics: dict[str, float]) -> dict[str, float]:
        return {
            key: self._round(value) if key != "days_simulated" else float(value)
            for key, value in metrics.items()
        }

    def _round(self, value: float, *, digits: int = 2) -> float:
        return round(float(value), digits)

    def _clamp(self, value: float, lower: float, upper: float) -> float:
        return min(upper, max(lower, value))
