"""
Inference script for the Fashion Store OpenEnv environment.

Uses OpenAI to play the fashion-store simulation.
Emits structured [START], [STEP], [END] logs for evaluation scoring.

Per-task Markdown files under STORE_RUN_LOG_DIR (default: logs/) record each step with
store state tables, orders, price changes, notes, and the full LLM response.

Required env vars:
    OPENAI_API_KEY – OpenAI API key

Optional:
    OPENAI_MODEL       – model identifier (default: gpt-5.4-mini)
    MODEL_NAME         – legacy model override, used if OPENAI_MODEL is unset
    OPENAI_BASE_URL    – custom OpenAI-compatible endpoint
    STORE_RUN_LOG_DIR  – directory for per-task Markdown logs (default: logs)
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, TextIO

from openai import AsyncOpenAI

from dotenv import load_dotenv

try:
    from .client import FashionstoreenvEnv
    from .models import (
        FashionstoreenvAction,
        FashionstoreenvObservation,
        NoteOperation,
        OrderRequest,
        PriceUpdate,
        dump_model,
    )
except ImportError:  # pragma: no cover - supports direct script execution
    from client import FashionstoreenvEnv
    from models import (
        FashionstoreenvAction,
        FashionstoreenvObservation,
        NoteOperation,
        OrderRequest,
        PriceUpdate,
        dump_model,
    )

PACKAGE_DIR = Path(__file__).resolve().parent

load_dotenv(PACKAGE_DIR / ".env")

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL")
MODEL_NAME = os.getenv("OPENAI_MODEL") or os.getenv("MODEL_NAME") or "gpt-5.4"
MAX_TOOL_CALLS_PER_TURN = 10

BENCHMARK = "fashionStoreEnv"

TASKS: list[dict[str, Any]] = [
    {
        "name": "fashion_store_90_day_run",
        "description": (
            "Run the fashion store profitably over 30 decision windows (90 simulated days; "
            "each window commits 3 days)."
        ),
        "max_steps": 30,
        "success_threshold": 0.5,
    },
]

ENV_URL = os.environ.get("ENV_URL", "http://localhost:8000")
STORE_RUN_LOG_DIR = os.environ.get("STORE_RUN_LOG_DIR", "logs")


def _tabular_orders(raw: dict[str, Any]) -> str:
    rows: list[str] = []
    for o in raw.get("orders") or []:
        if not isinstance(o, dict):
            continue
        rows.append(
            f"{o.get('product', '')}\t{o.get('gender', '')}\t"
            f"{o.get('quantity', '')}"
        )
    return " | ".join(rows) if rows else ""


def _tabular_prices(raw: dict[str, Any]) -> str:
    rows: list[str] = []
    for p in raw.get("prices") or []:
        if not isinstance(p, dict):
            continue
        price = p.get("price")
        discount = p.get("discount_percent")
        location = p.get("location")
        rows.append(
            f"{p.get('product', '')}\t"
            f"price={price if price is not None else '-'}\t"
            f"discount={discount if discount is not None else '-'}\t"
            f"location={location if location is not None else '-'}"
        )
    return " | ".join(rows) if rows else ""


def _tabular_action_ids(raw: dict[str, Any]) -> str:
    ids = raw.get("action_ids") or []
    if not isinstance(ids, list):
        return ""
    return ",".join(str(x) for x in ids)


def _build_action_history_summary(
    step: int,
    raw_action: dict[str, Any],
    reward: float,
    obs: FashionstoreenvObservation,
) -> str:
    """Build a concise summary of one step's action + outcome for LLM context."""
    parts: list[str] = [f"[Step {step}]"]

    orders = raw_action.get("orders") or []
    if orders:
        order_strs = [
            f"{o.get('product', '?')} ({o.get('gender', '?')}) "
            f"x{o.get('quantity', '?')}"
            for o in orders if isinstance(o, dict)
        ]
        parts.append(f"  Orders: {', '.join(order_strs)}")
    else:
        parts.append("  Orders: none")

    prices = raw_action.get("prices") or []
    if prices:
        price_strs = [
            f"{p.get('product', '?')} price={p.get('price', '-')} "
            f"discount={p.get('discount_percent', '-')} "
            f"location={p.get('location', '-')}"
            for p in prices if isinstance(p, dict)
        ]
        parts.append(f"  Price changes: {', '.join(price_strs)}")

    action_ids = raw_action.get("action_ids") or []
    if action_ids:
        parts.append(f"  Store actions activated: {action_ids}")

    notes = raw_action.get("notes") or []
    if notes:
        note_strs = [
            f"{n.get('operation', '?')}: {n.get('text') or n.get('note_id') or ''}"
            for n in notes if isinstance(n, dict)
        ]
        parts.append(f"  Notes: {', '.join(note_strs)}")

    store = obs.store
    inventory_val = sum(s.stock_value for s in obs.stock)
    parts.append(
        f"  Result: reward={reward:+.4f}, cash=₹{store.bank_balance_inr:,.0f}, "
        f"inventory=₹{inventory_val:,.0f}, total_asset=₹{store.bank_balance_inr + inventory_val:,.0f}, "
        f"profit=₹{store.cumulative_profit_inr:,.0f}, "
        f"satisfaction={store.customer_satisfaction:.0f}, "
        f"daily_sales_capacity={store.daily_sales_capacity:.0f}, day={store.day}"
    )
    if store.bank_balance_inr < 20000:
        parts.append("  ⚠️ WARNING: Cash critically low — reduce order sizes!")
    return "\n".join(parts)


class MarkdownLogWriter:
    """Append per-step logs as a readable Markdown file."""

    def __init__(self, path: Path, task: str, model: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._path = path
        self._file: TextIO = path.open("w", encoding="utf-8")
        self._file.write(f"# Store Run Log\n\n")
        self._file.write(f"- **Task**: {task}\n")
        self._file.write(f"- **Model**: {model}\n")
        self._file.write(f"- **Started**: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}\n\n")
        self._file.write("---\n\n")
        self._file.flush()

    def write_step(
        self,
        *,
        step: int,
        day: int,
        reasoning: str,
        orders: list[dict[str, Any]],
        prices: list[dict[str, Any]],
        action_ids: list[int],
        reward_input: float,
        env_reward: float,
        cash: float,
        inventory_value: float,
        total_asset: float,
        cumulative_profit: float,
        last_3_day_profit: float,
        customer_satisfaction: float,
        daily_sales_capacity: float,
        done: bool,
        error: str | None,
        raw_llm_response: str,
        notes: list[dict[str, Any]],
    ) -> None:
        f = self._file
        f.write(f"## Step {step} — Day {day}\n\n")

        f.write("### Store State\n\n")
        f.write("| Metric | Value |\n")
        f.write("|---|---|\n")
        f.write(f"| Cash (Bank Balance) | ₹{cash:,.2f} |\n")
        f.write(f"| Inventory Value | ₹{inventory_value:,.2f} |\n")
        f.write(f"| Total Assets | ₹{total_asset:,.2f} |\n")
        f.write(f"| Cumulative Profit | ₹{cumulative_profit:,.2f} |\n")
        f.write(f"| Last 3-Day Profit | ₹{last_3_day_profit:,.2f} |\n")
        f.write(f"| Customer Satisfaction | {customer_satisfaction:.1f} |\n")
        f.write(f"| Daily Sales Capacity | {daily_sales_capacity:.1f} |\n")
        f.write(f"| Reward (input to LLM) | {reward_input:+.4f} |\n")
        f.write(f"| Reward (from env) | {env_reward:+.4f} |\n")
        f.write(f"| Done | {'Yes' if done else 'No'} |\n")
        if error:
            f.write(f"| Error | {error} |\n")
        f.write("\n")

        if reasoning:
            f.write(f"### Reasoning\n\n> {reasoning}\n\n")

        if orders:
            f.write("### Orders Placed\n\n")
            f.write("| # | Product | Gender | Qty | Location | Source |\n")
            f.write("|---|---|---|---|---|---|\n")
            for i, o in enumerate(orders, 1):
                f.write(
                    f"| {i} | {o.get('product', '-')} | {o.get('gender', '-')} | "
                    f"{o.get('quantity', '-')} | {o.get('location', '-')} | "
                    f"{o.get('source', '-')} |\n"
                )
            f.write("\n")
        else:
            f.write("### Orders Placed\n\nNone\n\n")

        if prices:
            f.write("### Price Changes\n\n")
            f.write("| Product | New Price (₹) | Discount (%) |\n")
            f.write("|---|---|---|\n")
            for p in prices:
                f.write(
                    f"| {p.get('product', '-')} | {p.get('price', '-')} | "
                    f"{p.get('discount_percent', '-')} |\n"
                )
            f.write("\n")

        if action_ids:
            f.write(f"### Store Actions Activated\n\n{action_ids}\n\n")

        if notes:
            f.write("### Notes\n\n")
            f.write("| Operation | Note ID | Text |\n")
            f.write("|---|---|---|\n")
            for note in notes:
                f.write(
                    f"| {note.get('operation', '-')} | {note.get('note_id', '-')} | "
                    f"{note.get('text', '-')} |\n"
                )
            f.write("\n")

        f.write("<details>\n<summary>Raw LLM Response</summary>\n\n")
        f.write(f"```json\n{raw_llm_response}\n```\n\n")
        f.write("</details>\n\n")

        f.write("---\n\n")
        f.flush()

    def write_summary(
        self,
        *,
        steps: int,
        score: float,
        success: bool,
        rewards: list[float],
    ) -> None:
        f = self._file
        f.write("## Run Summary\n\n")
        f.write(f"- **Steps completed**: {steps}\n")
        f.write(f"- **Score**: {score:.4f}\n")
        f.write(f"- **Success**: {'Yes' if success else 'No'}\n")
        f.write(f"- **Avg reward**: {sum(rewards) / len(rewards):.4f}\n" if rewards else "")
        f.write(f"- **Min reward**: {min(rewards):.4f}\n" if rewards else "")
        f.write(f"- **Max reward**: {max(rewards):.4f}\n" if rewards else "")
        f.write(f"- **All rewards**: {', '.join(f'{r:.4f}' for r in rewards)}\n\n")
        f.flush()

    def close(self) -> None:
        self._file.close()

    @property
    def path(self) -> Path:
        return self._path


def log_start(*, task: str, env: str, model: str) -> None:
    print(f"[START] task={task} env={env} model={model}", flush=True)


def log_step(
    *,
    step: int,
    action: dict[str, Any] | str,
    reward: float,
    done: bool,
    error: str | None,
) -> None:
    done_str = "true" if done else "false"
    error_str = error if error else "null"
    print(
        f"[STEP] step={step} action={action} reward={reward:.2f} "
        f"done={done_str} error={error_str}",
        flush=True,
    )


def log_end(
    *,
    success: bool,
    steps: int,
    score: float,
    rewards: list[float],
) -> None:
    success_str = "true" if success else "false"
    rewards_str = ",".join(f"{r:.2f}" for r in rewards)
    print(
        f"[END] success={success_str} steps={steps} score={score:.2f} "
        f"rewards={rewards_str}",
        flush=True,
    )


def _location_occupancy(obs: FashionstoreenvObservation) -> dict[str, dict[str, int]]:
    """Count unique SKU slots occupied by current stock plus pending new SKUs."""

    store = obs.store
    capacities = {
        "display": int(store.display_capacity),
        "hanger": int(store.hanger_capacity),
        "folded": int(store.folded_capacity),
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
            "capacity": capacity,
            "occupied": counts.get(location, 0),
            "available": max(0, capacity - counts.get(location, 0)),
        }
        for location, capacity in capacities.items()
    }


def _sanitize_action_for_observation(
    action: FashionstoreenvAction,
    obs: FashionstoreenvObservation,
) -> FashionstoreenvAction:
    """Drop obvious stale updates that would reject the whole action bundle."""

    prices = list(action.prices or [])
    notes = list(action.notes or [])
    sanitized_prices: list[PriceUpdate] = []
    if prices:
        stock_locations = {item.product_name: item.location for item in obs.stock}
        location_occupancy = _location_occupancy(obs)
        occupied_by_location = {
            location: stats["occupied"]
            for location, stats in location_occupancy.items()
        }
        capacity_by_location = {
            location: stats["capacity"]
            for location, stats in location_occupancy.items()
        }
        seen_price_products: set[str] = set()

        for update in prices:
            if update.product in seen_price_products:
                continue
            seen_price_products.add(update.product)

            old_location = stock_locations.get(update.product)
            if old_location is None:
                continue
            if update.location is None or update.location == old_location:
                sanitized_prices.append(update)
                continue

            new_location = update.location
            if occupied_by_location[new_location] >= capacity_by_location[new_location]:
                continue

            occupied_by_location[old_location] -= 1
            occupied_by_location[new_location] += 1
            stock_locations[update.product] = new_location
            sanitized_prices.append(update)

    existing_note_ids = {note.note_id for note in obs.notes}
    sanitized_notes: list[NoteOperation] = []
    notes_changed = False
    for operation in notes:
        if operation.operation == "create":
            if operation.text:
                sanitized_notes.append(
                    NoteOperation(operation="create", text=operation.text)
                )
                notes_changed = notes_changed or operation.note_id is not None
            else:
                notes_changed = True
            continue
        if operation.operation == "update":
            if operation.note_id in existing_note_ids and operation.text:
                sanitized_notes.append(operation)
            else:
                notes_changed = True
            continue
        if operation.note_id in existing_note_ids:
            sanitized_notes.append(operation)
        else:
            notes_changed = True

    if (
        len(sanitized_prices) == len(prices)
        and len(sanitized_notes) == len(notes)
        and not notes_changed
    ):
        return action

    action_data = dump_model(action)
    action_data["prices"] = sanitized_prices or None
    action_data["notes"] = sanitized_notes
    return FashionstoreenvAction(**action_data)


def _format_observation(obs: FashionstoreenvObservation) -> str:
    """Build a concise text summary of the observation for the LLM prompt."""
    store = obs.store
    inventory_value = sum(item.stock_value for item in obs.stock)
    location_occupancy = _location_occupancy(obs)
    lines = [
        "=== Fashion Store Snapshot ===",
        f"Day: {store.day}/{store.episode_horizon_days}",
        f"Date: {store.date}",
        f"Bank Balance: ₹{store.bank_balance_inr:,.2f}",
        f"Customer Satisfaction: {store.customer_satisfaction}",
        f"Daily Sales Capacity: {store.daily_sales_capacity}",
        f"Cumulative Profit: ₹{store.cumulative_profit_inr:,.2f}",
        f"Active Recurring Cost: ₹{store.active_recurring_cost_inr:,.2f}",
        f"Active Action IDs: {store.active_action_ids}",
        f"Inventory Value: ₹{inventory_value:,.2f}",
        f"SKU Capacity: {store.total_skus}/{store.sku_capacity}",
        "Location Capacity & Occupancy:",
        *[
            f"  {location}: occupied={stats['occupied']}/{stats['capacity']}, "
            f"available={stats['available']} unique SKU slots"
            for location, stats in location_occupancy.items()
        ],
        "",
        "=== Current Stock (top items by value) ===",
    ]
    sorted_stock = sorted(obs.stock, key=lambda s: s.stock_value, reverse=True)
    for item in sorted_stock[:25]:
        margin = (
            ((item.selling_price - item.buying_price) / item.selling_price) * 100
            if item.selling_price > 0
            else 0
        )
        lines.append(
            f"  {item.product_name} ({item.gender}, {item.location}): "
            f"qty={item.quantity_on_hand:.1f}, buy=₹{item.buying_price}, "
            f"sell=₹{item.selling_price}, margin={margin:.1f}%, "
            f"value=₹{item.stock_value:.0f}"
        )

    lines.append("")
    lines.append("=== SKU Sales In Last 3 Days ===")
    if obs.recent_sales:
        for sale in obs.recent_sales[:25]:
            lines.append(
                f"  {sale.id}: {sale.product_name}: "
                f"sold={sale.units_sold:.1f}, revenue=₹{sale.revenue_inr:.0f}"
            )
    else:
        lines.append("  None yet.")

    if obs.pending_orders:
        lines.append("")
        lines.append("=== Pending Orders ===")
        for po in obs.pending_orders:
            lines.append(
                f"  {po.order_id}: {po.product_name} ({po.gender}) x{po.quantity}, "
                f"location={po.location}, source={po.source}, arrives in {po.days_remaining}d"
            )

    lines.append("")
    lines.append("=== Store Actions (inactive only) ===")
    for ma in obs.store_actions:
        if not ma.is_active:
            goal = f" | goal={ma.goal}" if ma.goal else ""
            lines.append(
                f"  ID {ma.action_id}: {ma.description} | "
                f"cost=₹{ma.cost_inr}, recurring=₹{ma.recurring_cost_inr}/day, "
                f"satisfaction_delta={ma.customer_satisfaction_delta:+d}, "
                f"daily_sales_capacity_delta={ma.daily_sales_capacity_delta:+.0f}"
                f"{goal}"
            )

    if obs.social_feed:
        lines.append("")
        lines.append("=== Recent Social Media Signals ===")
        for post in obs.social_feed[:10]:
            lines.append(f"  {post.date}: {post.post} ({post.views:,} views)")

    if obs.latest_buying_search_results:
        lines.append("")
        lines.append("=== Latest Buying Search Results ===")
        for result in obs.latest_buying_search_results[:10]:
            lines.append(
                f"  {result.product_name} ({result.gender}): buy=₹{result.buying_price}, "
                f"default_sell=₹{result.default_selling_price}, source={result.source}, "
                f"eta={result.eta_days}d"
            )

    if obs.notes:
        lines.append("")
        lines.append("=== Strategy Notes ===")
        for note in obs.notes:
            lines.append(f"  {note.note_id}: {note.text}")

    if obs.metadata:
        rb = obs.metadata.get("reward_breakdown")
        if rb:
            lines.append("")
            lines.append("=== Last Reward Breakdown ===")
            lines.append(f"  Starting Capital: ₹{rb.get('starting_capital_inr', 'N/A')}")
            lines.append(f"  Ending Capital: ₹{rb.get('ending_capital_inr', 'N/A')}")
            lines.append(f"  Difference: ₹{rb.get('difference_inr', 'N/A')}")
            lines.append(f"  Recurring Costs: ₹{rb.get('recurring_costs_paid_inr', 'N/A')}")

    return "\n".join(lines)


SYSTEM_PROMPT = """\
You are a store management AI agent controlling a trend-aware fashion retail store in India.

## Objective

Maximize cumulative profit over the episode. That is your sole aim.

## Key Insight

Sales depend on product appeal, price, available stock, customer satisfaction, and daily sales capacity.
Discounts can increase conversion but reduce margin. Higher prices protect margin but reduce demand.

## Simulation Mechanics

Each step you submit ONE bundled action for the next 3-day decision window:
1. orders: list of stock orders [{"product": "...", "gender": "male|female|unisex", "quantity": N}]
2. prices: list of price/location updates [{"product": "...", "price": N}], [{"product": "...", "discount_percent": N}], or [{"product": "...", "location": "folded|hanger|display"}] for in-stock products only
3. action_ids: list of marketing/operational action IDs to activate
4. notes: optional strategy note operations [{"operation": "create|update|delete", "note_id": "...", "text": "..."}]

Before the final bundled action, you may call tools advertised by the environment.
Use buying_search to discover new SKUs, then order exact product names returned by that tool.

## Key Constraints
- Episode: up to 90 simulated days (30 x 3-day windows); each step commits 3 days; reward horizon = 6 days.
- CRITICAL: Bank balance < 0 ends the episode immediately. Before placing orders or actions, keep a cash buffer.
- Store actions are durable: one-time cost plus possible permanent recurring daily cost.
- Unique SKU capacity is limited. Units of existing SKUs do not count toward unique SKU capacity.
- Location capacity matters for unique SKUs, not units. Read "Location Capacity & Occupancy" before using prices.location.
- If a target location has 0 available slots, do not move another SKU into it unless the same prices list first moves one existing SKU out of that location.
- New orders are placed automatically wherever capacity is available.
- This runner submits only the bundled action. You may call buying_search multiple times before the action; order exact product names returned by any of those searches.
- Call at most 10 tools in a single assistant turn, then wait for the tool results before deciding whether more evidence is needed.
- Product names must exactly match the observed catalog/search result names.
- For notes, create new notes without note_id. Only update/delete note_ids copied from the current Strategy Notes section (for example NOTE-0001); never invent semantic ids like trend_plan.

## Response Format
You MUST respond with ONLY valid JSON:
{
  "reasoning": "brief explanation of your decision",
  "orders": [{"product": "...", "gender": "female", "quantity": N}],
  "prices": [{"product": "...", "discount_percent": N, "location": "hanger"}],
  "action_ids": [N],
  "notes": [{"operation": "create", "text": "..."}]
}
Use empty lists when you choose not to take an action. No extra text outside JSON.
"""


def _build_task_system_prompt(task: dict[str, Any]) -> str:
    max_steps = task["max_steps"]
    goal = (
        f"## Task: {task['name']}\n\n"
        f"You have {max_steps} decision windows to maximize profit."
    )
    return SYSTEM_PROMPT + f"\n\n{goal}"


def _openai_tool_definitions(obs: FashionstoreenvObservation) -> list[dict[str, Any]]:
    """Convert the observation's OpenEnv tool specs to OpenAI tool definitions."""

    return [
        {
            "type": "function",
            "function": {
                "name": tool.name,
                "description": tool.description,
                "parameters": tool.input_schema,
            },
        }
        for tool in obs.available_action.tools
    ]


def _message_content_text(message: Any) -> str:
    content = (
        message.get("content")
        if isinstance(message, dict)
        else getattr(message, "content", "")
    )
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text") or ""))
        return "".join(parts)
    return ""


def _extract_json_object_at(text: str, start: int) -> tuple[str, int] | None:
    brace_start = text.find("{", start)
    if brace_start == -1:
        return None

    depth = 0
    in_string = False
    escaped = False
    for index in range(brace_start, len(text)):
        char = text[index]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue

        if char == '"':
            in_string = True
            continue
        if char == "{":
            depth += 1
            continue
        if char == "}":
            depth -= 1
            if depth == 0:
                return text[brace_start : index + 1], index + 1

    return None


def _extract_inline_tool_calls(
    content: str,
    *,
    valid_tool_names: list[str] | None = None,
    max_tool_calls: int = MAX_TOOL_CALLS_PER_TURN,
) -> list[dict[str, Any]]:
    """Recover decoded Harmony tool calls emitted as assistant text."""

    if "to=functions." not in content and "<|recipient|>functions." not in content:
        return []

    names = [name for name in (valid_tool_names or []) if name]
    if names:
        name_pattern = "|".join(
            re.escape(name) for name in sorted(names, key=len, reverse=True)
        )
        decoded_pattern = re.compile(
            rf"(?:assistant\s+)?to=functions\.({name_pattern})(?:commentary)?\s+json\s*"
        )
        canonical_pattern = re.compile(
            rf"<\|recipient\|>functions\.({name_pattern})(?:.*?)<\|message\|>",
            re.DOTALL,
        )
    else:
        decoded_pattern = re.compile(
            r"(?:assistant\s+)?to=functions\.([A-Za-z_][A-Za-z0-9_]*?)(?:commentary)?\s+json\s*"
        )
        canonical_pattern = re.compile(
            r"<\|recipient\|>functions\.([A-Za-z_][A-Za-z0-9_]*?)(?:.*?)<\|message\|>",
            re.DOTALL,
        )

    matches = [
        (match.start(), match.end(), match.group(1))
        for match in decoded_pattern.finditer(content)
    ]
    matches.extend(
        (match.start(), match.end(), match.group(1))
        for match in canonical_pattern.finditer(content)
    )
    matches.sort(key=lambda item: item[0])

    tool_calls: list[dict[str, Any]] = []
    for _start, end, name in matches[:max_tool_calls]:
        extracted = _extract_json_object_at(content, end)
        if extracted is None:
            continue
        raw_arguments, _json_end = extracted
        try:
            parsed_arguments = json.loads(raw_arguments)
        except json.JSONDecodeError:
            parsed_arguments = {}
        if not isinstance(parsed_arguments, dict):
            parsed_arguments = {}
        tool_calls.append(
            {
                "id": f"inline_tool_call_{len(tool_calls) + 1}",
                "type": "function",
                "function": {
                    "name": name,
                    "arguments": json.dumps(parsed_arguments, ensure_ascii=False),
                },
            }
        )

    return tool_calls


def _tool_call_id(tool_call: Any) -> str:
    if isinstance(tool_call, dict):
        return str(tool_call.get("id", ""))
    return str(getattr(tool_call, "id", ""))


def _tool_call_name(tool_call: Any) -> str:
    if isinstance(tool_call, dict):
        function = tool_call.get("function") or {}
        return str(function.get("name", ""))
    function = getattr(tool_call, "function", None)
    return str(getattr(function, "name", ""))


def _tool_call_arguments(tool_call: Any) -> dict[str, Any]:
    if isinstance(tool_call, dict):
        function = tool_call.get("function") or {}
        raw_arguments = function.get("arguments", "{}") or "{}"
        parsed = json.loads(raw_arguments)
        return parsed if isinstance(parsed, dict) else {}
    function = getattr(tool_call, "function", None)
    raw_arguments = getattr(function, "arguments", "{}") or "{}"
    parsed = json.loads(raw_arguments)
    return parsed if isinstance(parsed, dict) else {}


def _assistant_message_with_tool_calls(
    message: Any,
    tool_calls: list[Any] | None = None,
    *,
    content: str | None = None,
) -> dict[str, Any]:
    tool_calls = (
        tool_calls
        if tool_calls is not None
        else getattr(message, "tool_calls", None) or []
    )
    serialized_tool_calls = [
        tool_call.model_dump()
        if hasattr(tool_call, "model_dump")
        else dict(tool_call)
        for tool_call in tool_calls
    ]
    return {
        "role": "assistant",
        "content": _message_content_text(message) if content is None else content,
        "tool_calls": serialized_tool_calls,
    }


def _jsonable(value: Any) -> Any:
    if isinstance(value, list):
        return [_jsonable(item) for item in value]
    if hasattr(value, "model_dump") or hasattr(value, "dict"):
        return dump_model(value)
    if isinstance(value, dict):
        return {key: _jsonable(item) for key, item in value.items()}
    return value


async def _execute_env_tool(
    env: FashionstoreenvEnv,
    tool_name: str,
    arguments: dict[str, Any],
) -> Any:
    normalized_name = tool_name.lower()
    if normalized_name == "buying_search":
        return await env.buying_search(
            query=str(arguments.get("query", "")),
            gender=str(arguments.get("gender", "unisex")),
            limit=int(arguments.get("limit", 10)),
        )
    if normalized_name == "social_media":
        return await env.social_media(
            days=int(arguments.get("days", 3)),
            mode=str(arguments.get("mode", "compact")),
        )
    if normalized_name == "edit_notes":
        operations = [
            NoteOperation(
                operation=item["operation"],
                note_id=item.get("note_id"),
                text=item.get("text"),
            )
            for item in arguments.get("operations", [])
            if isinstance(item, dict)
        ]
        return await env.edit_notes(operations)
    raise ValueError(f"Unknown tool call {tool_name!r}.")


async def _execute_tool_call(env: FashionstoreenvEnv, tool_call: Any) -> str:
    tool_name = _tool_call_name(tool_call)
    try:
        result = await _execute_env_tool(
            env=env,
            tool_name=tool_name,
            arguments=_tool_call_arguments(tool_call),
        )
        return json.dumps({"ok": True, "result": _jsonable(result)}, ensure_ascii=False)
    except Exception as exc:
        return json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False)


async def fetch_llm_raw_response(
    client: AsyncOpenAI,
    env: FashionstoreenvEnv,
    step: int,
    obs: FashionstoreenvObservation,
    observation_text: str,
    last_reward: float,
    action_history: list[str],
    task_system_prompt: str,
) -> str:
    """Call the LLM and return the full assistant message (no truncation)."""
    if action_history:
        history_text = "\n\n".join(action_history[-5:])
        history_section = (
            f"=== Your Past Actions & Outcomes (last {min(len(action_history), 5)} steps) ===\n"
            f"{history_text}"
        )
    else:
        history_section = "=== Your Past Actions & Outcomes ===\nNo actions taken yet (first step)."

    user_msg = (
        f"Step {step} | Last reward: {last_reward:+.4f}\n\n"
        f"{history_section}\n\n"
        f"Current observation:\n{observation_text}\n\n"
        "Decide your next action. Respond with ONLY valid JSON."
    )

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": task_system_prompt},
        {"role": "user", "content": user_msg},
    ]
    tools = _openai_tool_definitions(obs)
    tool_names = [str((tool.get("function") or {}).get("name") or "") for tool in tools]

    for _ in range(4):
        request_kwargs: dict[str, Any] = {
            "model": MODEL_NAME,
            "messages": messages,
            "response_format": {"type": "json_object"},
        }
        if tools:
            request_kwargs["tools"] = tools
            request_kwargs["tool_choice"] = "auto"

        response = await client.chat.completions.create(**request_kwargs)
        message = response.choices[0].message
        tool_calls = getattr(message, "tool_calls", None) or []
        if not tool_calls:
            tool_calls = _extract_inline_tool_calls(
                _message_content_text(message),
                valid_tool_names=tool_names,
            )
        if not tool_calls:
            return message.content or ""

        messages.append(_assistant_message_with_tool_calls(message, list(tool_calls), content=""))
        for tool_call in tool_calls:
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": _tool_call_id(tool_call),
                    "content": await _execute_tool_call(env, tool_call),
                }
            )

    return "{}"


def parse_llm_action_json(content: str) -> dict[str, Any]:
    """Strip thinking/code fences/Harmony channels and parse JSON into a dict.

    Handles three common shapes returned by hosted samplers:

    1. Plain JSON, optionally wrapped in ```json ... ``` fences.
    2. ``<think>...</think>{json}`` reasoning prefixes.
    3. gpt-oss Harmony output where the OAI sampler returns the *decoded*
       channel markup as plain text, e.g.::

           assistant to=functions.X commentary json{...}assistantfinal{json}

       or the canonical form ``<|channel|>final<|message|>{json}<|return|>``.
       In both cases, the action JSON we want is everything after the last
       ``final`` channel marker.
    """

    text = (content or "").strip()
    if not text:
        return {}

    canonical_final = text.rfind("<|channel|>final<|message|>")
    if canonical_final != -1:
        text = text[canonical_final + len("<|channel|>final<|message|>"):]
        for terminator in ("<|return|>", "<|end|>", "<|endoftext|>"):
            cut = text.find(terminator)
            if cut != -1:
                text = text[:cut]
        text = text.strip()
    else:
        decoded_final = text.rfind("assistantfinal")
        if decoded_final != -1:
            text = text[decoded_final + len("assistantfinal"):].strip()
        elif text.startswith("final"):
            text = text[len("final"):].strip()

    think_end = text.find("</think>")
    if think_end != -1:
        text = text[think_end + len("</think>"):].strip()

    if text.startswith("```"):
        text = text.split("\n", 1)[-1]
        if text.endswith("```"):
            text = text[: -len("```")]
        text = text.strip()

    if not text:
        # Channel/think/code-fence stripping consumed everything (e.g. the model
        # emitted ``<|channel|>final<|message|><|return|>`` or ``assistantfinal``
        # followed only by whitespace). Treat as a no-op rather than letting
        # ``json.loads("")`` raise ``Expecting value: line 1 column 1``.
        return {}

    json_start = _find_json_object_start(text)
    if json_start > 0:
        text = text[json_start:]

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        # Best-effort: extract the largest balanced ``{...}`` substring and
        # retry. Covers cases where the final channel contains the JSON action
        # surrounded by stray prose or trailing commentary.
        recovered = _extract_first_json_object(text)
        if recovered is not None:
            return recovered
        raise


def _find_json_object_start(text: str) -> int:
    """Index of the first ``{`` if it precedes any other non-whitespace, else 0."""
    for index, char in enumerate(text):
        if char.isspace():
            continue
        return index if char == "{" else 0
    return 0


def _extract_first_json_object(text: str) -> dict[str, Any] | None:
    """Return the first balanced ``{...}`` parsed as a dict, or ``None``."""
    depth = 0
    in_string = False
    escaped = False
    start = -1
    for index, char in enumerate(text):
        if char == "{" and not in_string and start == -1:
            start = index
        if start == -1:
            continue
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                snippet = text[start : index + 1]
                try:
                    parsed = json.loads(snippet)
                except json.JSONDecodeError:
                    return None
                return parsed if isinstance(parsed, dict) else None
    return None


def _action_summary_for_stdout(raw: dict[str, Any]) -> str:
    """Single-line summary for [STEP] logs (not JSON)."""
    parts = [
        f"orders={_tabular_orders(raw) or '-'}",
        f"prices={_tabular_prices(raw) or '-'}",
        f"action_ids={_tabular_action_ids(raw) or '-'}",
        f"notes={len(raw.get('notes') or [])}",
    ]
    return " ".join(parts)


def _parse_action(raw: dict[str, Any]) -> FashionstoreenvAction:
    """Convert the LLM JSON response into a FashionstoreenvAction."""
    orders = [
        OrderRequest(
            product=o["product"],
            gender=o["gender"],
            quantity=int(o["quantity"]),
            source=o.get("source"),
        )
        for o in raw.get("orders") or []
        if isinstance(o, dict)
    ]
    prices = [
        PriceUpdate(
            product=p["product"],
            price=p.get("price"),
            discount_percent=p.get("discount_percent"),
            location=p.get("location"),
        )
        for p in raw.get("prices") or []
        if isinstance(p, dict)
    ] or None
    action_ids = [int(a) for a in raw.get("action_ids") or []]
    notes = [
        NoteOperation(
            operation=n["operation"],
            note_id=n.get("note_id"),
            text=n.get("text"),
        )
        for n in raw.get("notes") or []
        if isinstance(n, dict)
    ]
    return FashionstoreenvAction(
        orders=orders,
        prices=prices,
        action_ids=action_ids,
        notes=notes,
    )


async def run_task(
    llm_client: AsyncOpenAI,
    task: dict[str, Any],
) -> float:
    """Run a single task episode and return the clamped score."""
    task_name = task["name"]
    max_steps = task["max_steps"]
    threshold = task["success_threshold"]
    task_system_prompt = _build_task_system_prompt(task)

    action_history: list[str] = []
    rewards: list[float] = []
    profit_history: list[float] = []
    steps_taken = 0
    score = 0.0
    success = False

    log_start(task=task_name, env=BENCHMARK, model=MODEL_NAME)

    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    safe_task = "".join(c if c.isalnum() or c in "-_" else "_" for c in task_name)
    log_path = Path(STORE_RUN_LOG_DIR) / f"{safe_task}_{ts}.md"
    step_logger = MarkdownLogWriter(log_path, task=task_name, model=MODEL_NAME)
    print(f"[DEBUG] Step-by-step log (Markdown): {log_path.resolve()}", flush=True)

    env = FashionstoreenvEnv(base_url=ENV_URL)

    try:
        result = await env.reset()
        obs = result.observation
        obs_text = _format_observation(obs)
        last_reward = 0.0
        profit_history.append(obs.store.cumulative_profit_inr)

        for step in range(1, max_steps + 1):
            if obs.done:
                break

            raw_action: dict[str, Any] = {}
            action_str = ""
            error = None
            reward_input_to_llm = last_reward

            raw_llm_full = ""
            try:
                raw_llm_full = await fetch_llm_raw_response(
                    llm_client,
                    env,
                    step,
                    obs,
                    obs_text,
                    last_reward,
                    action_history,
                    task_system_prompt,
                )
                raw_action = parse_llm_action_json(raw_llm_full)
                action = _parse_action(raw_action)
                action = _sanitize_action_for_observation(action, obs)
                action_str = _action_summary_for_stdout(raw_action)
            except Exception as e:
                print(f"[DEBUG] Action parse error at step {step}: {e}", flush=True)
                raw_action = {}
                action = FashionstoreenvAction()
                action_str = "(parse failed)"
                error = str(e)

            try:
                result = await env.step(action)
            except Exception as e:
                print(f"[DEBUG] Step error at step {step}: {e}", flush=True)
                action = FashionstoreenvAction()
                action_str = "(step failed)"
                error = str(e)
                try:
                    result = await env.step(action)
                except Exception as e2:
                    print(f"[DEBUG] Pass-step also failed: {e2}", flush=True)
                    error = str(e2)
                    break

            obs = result.observation
            reward = result.reward or 0.0
            done = result.done

            rewards.append(reward)
            steps_taken = step
            obs_text = _format_observation(obs)
            last_reward = reward

            store = obs.store
            cash = store.bank_balance_inr
            inventory_val = sum(s.stock_value for s in obs.stock)
            total_asset = cash + inventory_val
            cum_profit = store.cumulative_profit_inr
            profit_history.append(cum_profit)

            if len(profit_history) >= 2:
                lookback = min(len(profit_history) - 1, 1)
                last_3_day_profit = cum_profit - profit_history[-1 - lookback]
            else:
                last_3_day_profit = 0.0

            log_step(
                step=step,
                action=action_str,
                reward=reward,
                done=done,
                error=error,
            )

            reasoning_val = raw_action.get("reasoning", "")
            if not isinstance(reasoning_val, str):
                reasoning_val = ""

            step_logger.write_step(
                step=step,
                day=store.day,
                reasoning=reasoning_val,
                orders=[o for o in (raw_action.get("orders") or []) if isinstance(o, dict)],
                prices=[p for p in (raw_action.get("prices") or []) if isinstance(p, dict)],
                action_ids=[int(a) for a in (raw_action.get("action_ids") or [])],
                reward_input=reward_input_to_llm,
                env_reward=reward,
                cash=cash,
                inventory_value=inventory_val,
                total_asset=total_asset,
                cumulative_profit=cum_profit,
                last_3_day_profit=last_3_day_profit,
                customer_satisfaction=store.customer_satisfaction,
                daily_sales_capacity=store.daily_sales_capacity,
                done=done,
                error=error,
                raw_llm_response=raw_llm_full,
                notes=[n for n in (raw_action.get("notes") or []) if isinstance(n, dict)],
            )

            action_history.append(
                _build_action_history_summary(step, raw_action, reward, obs)
            )

            if done:
                break

        score = sum(rewards) / (max_steps * 1.0) if max_steps > 0 else 0.0
        score = min(max(score, 0.0), 1.0)
        success = score >= threshold

    finally:
        try:
            step_logger.write_summary(
                steps=steps_taken, score=score, success=success, rewards=rewards,
            )
            step_logger.close()
        except Exception as e:
            print(f"[DEBUG] step log close: {e}", flush=True)
        try:
            await env.close()
        except Exception as e:
            print(f"[DEBUG] env.close() error (container cleanup): {e}", flush=True)
        log_end(success=success, steps=steps_taken, score=score, rewards=rewards)

    return score


async def main() -> None:
    if not OPENAI_API_KEY:
        raise RuntimeError("OPENAI_API_KEY is missing. Add it to your environment or .env file.")

    client_kwargs: dict[str, Any] = {"api_key": OPENAI_API_KEY}
    if OPENAI_BASE_URL:
        client_kwargs["base_url"] = OPENAI_BASE_URL

    llm_client = AsyncOpenAI(**client_kwargs)

    print(f"[DEBUG] Starting inference with model={MODEL_NAME}", flush=True)
    print(f"[DEBUG] OPENAI_BASE_URL={OPENAI_BASE_URL or 'OpenAI default'}", flush=True)
    print(f"[DEBUG] ENV_URL={ENV_URL}", flush=True)
    print(f"[DEBUG] Tasks: {[t['name'] for t in TASKS]}", flush=True)

    all_scores: list[float] = []

    for task in TASKS:
        print(f"\n[DEBUG] === Running task: {task['name']} ===", flush=True)
        t0 = time.time()
        task_score = await run_task(llm_client, task)
        elapsed = time.time() - t0
        all_scores.append(task_score)
        print(
            f"[DEBUG] Task {task['name']} completed: score={task_score:.4f}, "
            f"elapsed={elapsed:.1f}s",
            flush=True,
        )

    avg_score = sum(all_scores) / len(all_scores) if all_scores else 0.0
    print(f"\n[DEBUG] All task scores: {all_scores}", flush=True)
    print(f"[DEBUG] Average score: {avg_score:.4f}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
