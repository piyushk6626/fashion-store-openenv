---
title: Fashion Store Env
emoji: 👗
colorFrom: pink
colorTo: indigo
sdk: docker
app_port: 8000
pinned: false
short_description: 90-day Indian fashion retail OpenEnv simulation (FastAPI).
---
# Fashion Store Environment (`fashionStoreEnv`)

An **OpenEnv** simulation of a 90-day, trend-aware Indian fashion retail store, exposed over HTTP/WebSocket via FastAPI. The agent receives a typed Pydantic **observation** every 3 simulated days and submits one bundled **action** (orders, prices, store-action activations, strategy notes), plus three side-channel **tools** (`buying_search`, `social_media`, `edit_notes`).

This document is the contract. It enumerates: initial state, time model, every observation/action/tool field, the full sales/reward physics, the HTTP API, the bundled LLM runner, and every config knob. If a behavior is not described here, it is not in the code.

---

## Table of contents

1. [TL;DR / quickstart](#tldr--quickstart)
2. [Repo and package layout](#repo-and-package-layout)
3. [Initial seed state](#initial-seed-state)
4. [Time model and episode lifecycle](#time-model-and-episode-lifecycle)
5. [Observation (`FashionstoreenvObservation`)](#observation-fashionstoreenvobservation)
6. [Bundled action (`FashionstoreenvAction`, `POST /step`)](#bundled-action-fashionstoreenvaction-post-step)
7. [Tools API (HTTP + in-process)](#tools-api-http--in-process)
8. [Background simulation (sales, costs, arrivals)](#background-simulation-sales-costs-arrivals)
9. [Reward, `done`, and metadata](#reward-done-and-metadata)
10. [HTTP server and deployment](#http-server-and-deployment)
11. [LLM runner (`infranse.py`)](#llm-runner-infransepy)
12. [Configuration / environment variables](#configuration--environment-variables)
13. [Data files](#data-files)
14. [Tests](#tests)
15. [Sharp edges and gotchas](#sharp-edges-and-gotchas)

---

## TL;DR / quickstart

```bash
# from the workspace containing fashionStoreEnv/
uv sync --project fashionStoreEnv --extra dev

# 1) start the OpenEnv HTTP server on :8000
uv run --project fashionStoreEnv server
# or: uv run --project fashionStoreEnv python -m fashionStoreEnv.server.app

# 2) (separate shell) run the bundled LLM agent against the local server
export OPENAI_API_KEY=...
export ENV_URL=http://localhost:8000
uv run --project fashionStoreEnv --with openai --with python-dotenv \
    python -m fashionStoreEnv.infranse

# 3) tests
uv run --project fashionStoreEnv pytest
```

Minimal in-process usage (no server):

```python
from fashionStoreEnv.server.fashionStoreEnv_environment import FashionstoreenvEnvironment
from fashionStoreEnv.models import FashionstoreenvAction, OrderRequest

env = FashionstoreenvEnvironment()
obs = env.reset()
results = env.buying_search(query="oversized wool coat", gender="female", limit=5)
obs = env.step(FashionstoreenvAction(orders=[OrderRequest(
    product=results[0].product_name, gender="female", quantity=4,
)]))
```

---

## Package layout

```
fashionStoreEnv/                  # self-contained OpenEnv package
├── __init__.py                   # re-exports FashionstoreenvEnv, action/obs models
├── _compat.py                    # Action/Observation/State/EnvClient fallbacks
├── client.py                     # FashionstoreenvEnv: async HTTP client
├── infranse.py                   # LLM driver (NOT part of OpenEnv contract)
├── models.py                     # all Pydantic types (action, observation, tool I/O)
├── openenv.yaml                  # spec_version=1, runtime=fastapi, app=server.app:app
├── pyproject.toml                # project + [project.scripts] server entry
├── Dockerfile                    # multi-stage build on openenv-base; HEALTHCHECK /health
├── data/
│   ├── store_state.csv           # 1 row: bank, satisfaction, capacity, day, date
│   ├── stock.csv                 # initial 500 SKUs
│   ├── demand_scores.csv         # initial demand_score + source per SKU id
│   ├── demand.npz                # demand matrix + compact catalog metadata
│   ├── pending_orders.csv        # seed pending (default empty)
│   └── store_actions.csv         # activatable marketing/ops actions
├── server/
│   ├── app.py                    # create_app(...), max_concurrent_envs=1
│   ├── fashionStoreEnv_environment.py  # the simulator
│   ├── buying_search.py          # external adapter + local synthetic fallback
│   └── requirements.txt          # openenv[core], fastapi, uvicorn (Docker-only hint)
├── scripts/
│   ├── generate_seed_data.py     # rebuild seed CSVs from bundled demand.npz
│   └── generate_social_media.py
├── social_media/                 # 357 daily JSON files: M_D_Y.json
└── tests/test_fashion_store_env.py
```

Runtime file reads stay inside `fashionStoreEnv/`: seed CSV/NPZ files under `data/`, daily posts under `social_media/`, and optional `.env` beside the package files for the LLM runner.

---

## Initial seed state

Every `reset()` reloads from `data/*.csv` (no randomness in seed loading) and re-seeds the RNG with `random.Random(reset_count)`. The first `reset()` after construction uses seed `1`, the second `2`, etc. (`reset_count` is incremented on each call). Episode-internal RNG is only used by `_sample_actual_eta`.


| Quantity                                                   | Initial value                                                                             |
| ---------------------------------------------------------- | ----------------------------------------------------------------------------------------- |
| `day`                                                      | `1`                                                                                       |
| `date`                                                     | `2026-01-01`                                                                              |
| `bank_balance_inr`                                         | `500_000` (₹5 lakh)                                                                       |
| `customer_satisfaction`                                    | `70` (clamped to `[1, 100]`)                                                              |
| `daily_sales_capacity`                                     | `180` (units/day before satisfaction multiplier)                                          |
| `cumulative_profit_inr`                                    | `0`                                                                                       |
| `sku_capacity`                                             | `800` unique SKUs store-wide                                                              |
| `folded_capacity` / `hanger_capacity` / `display_capacity` | `500` / `250` / `50` unique SKUs per location                                             |
| Initial `stock` rows                                       | exactly **500** SKUs (50 p90 + 125 p75 + 150 p50 + 125 p25 + 50 p10 by demand percentile) |
| Initial `pending_orders`                                   | empty                                                                                     |
| `notes`                                                    | empty                                                                                     |
| `latest_buying_search_results`                             | empty (must call `buying_search` to populate)                                             |
| `active_action_ids`                                        | empty                                                                                     |
| `social_media/`                                            | 357 daily JSON files indexed by `M_D_Y.json`                                              |


### Store-action catalog (`store_actions.csv`)

Each can be activated **once per episode**. On activation: `bank -= cost_inr`, `cumulative_profit -= cost_inr`, `daily_sales_capacity += daily_sales_capacity_delta`, the id joins `active_action_ids`. While active, `recurring_cost_inr` is paid every simulated day. `customer_satisfaction_delta` is **defined but currently unused** by the live `step` path (see Sharp edges).


| id  | Description                                     | satisfaction Δ | one-time ₹ | recurring ₹/day | capacity Δ |
| --- | ----------------------------------------------- | -------------- | ---------- | --------------- | ---------- |
| 1   | Move top social-trend SKUs to front display     | +2             | 2,500      | 0               | +12        |
| 2   | Hire weekend stylist for outfit recommendations | +5             | 12,000     | 700             | +25        |
| 3   | Influencer micro-campaign for new arrivals      | +4             | 18,000     | 1,500           | +18        |
| 4   | Trial-room refresh and faster billing queue     | +6             | 35,000     | 300             | +40        |
| 5   | Clearance rack for aging slow movers            | −1             | 1,200      | 0               | +10        |
| 6   | Add premium hanger bay for high-margin apparel  | +1             | 22,000     | 100             | +8         |
| 7   | Same-day local delivery tie-up                  | +5             | 28,000     | 1,100           | +35        |
| 8   | Customer loyalty points on repeat purchases     | +4             | 8,000      | 550             | 0          |


---

## Time model and episode lifecycle


| Constant               | Value | Meaning                                                                              |
| ---------------------- | ----- | ------------------------------------------------------------------------------------ |
| `EPISODE_HORIZON_DAYS` | 90    | Episode ends naturally when `day > 90`.                                              |
| `COMMIT_WINDOW_DAYS`   | 3     | One `step()` advances the **live** runtime by 3 simulated days.                      |
| `REWARD_HORIZON_DAYS`  | 6     | A separate 6-day forward simulation is used **only** to compute the scalar `reward`. |


A natural full episode is **30 steps × 3 days = 90 days**. With the bundled task (`infranse.py`), `max_steps=30` and `success_threshold=0.5`.

### What one `step()` does, in order

1. `_validate_action` — all bundle items are checked against the **live** runtime (unknown SKUs, duplicate updates, capacity, valid action ids, valid note ops, valid order targets).
2. Snapshot pre-bundle metrics on the live runtime: `starting_capital`, `starting_profit`, `score_before` (sum of `_product_selling_score` over in-stock SKUs with `qty > 0`).
3. Deep-copy the live runtime into `**commit_branch`** and `**reward_branch**`.
4. `_apply_bundle(commit_branch, prepared_bundle)` and `_apply_bundle(reward_branch, prepared_bundle)`. Bundle apply order is fixed: **prices → store-action activations → new orders → notes**. Cash is debited at order placement (`buying_price * quantity`) and at activation (`cost_inr`). Pending rows get `days_remaining = _sample_actual_eta(source, quoted_eta)`.
5. Compute `score_after` on `commit_branch`, derive `next_satisfaction` once via the assortment-appeal formula, and write it to **both** branches' `customer_satisfaction`.
6. `_simulate_days(commit_branch, 3)` and `_simulate_days(reward_branch, 6)` — each day: refresh per-SKU demand from `demand.npz`, run sales, accrue revenue/COGS/expense, advance pending orders, prune sold-out rows, advance the calendar.
7. Compute `reward` from the `reward_branch` end-state (see [Reward](#reward-done-and-metadata)).
8. Promote `commit_branch` to live: `self._runtime = commit_branch`. Increment `state.step_count`.
9. Decide `done`: bankrupt (`bank_balance_inr < 0`) or `day > 90`. Emit observation.

The live runtime always reflects **exactly 3 days** of physics per `step`. The 6-day reward simulation is throwaway — its only output is `reward` plus `metadata.reward_metrics` and `metadata.reward_breakdown`.

---

## Observation (`FashionstoreenvObservation`)

Returned by both `reset()` and `step()`. Inherits `reward: float | None`, `done: bool`, `metadata: dict` from the OpenEnv base.


| Field                          | Type                           | Notes                                                                                                                                                                                                                                                                 |
| ------------------------------ | ------------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `store`                        | `StoreSnapshot`                | See below.                                                                                                                                                                                                                                                            |
| `stock`                        | `list[StockItem]`              | **Active** sellable SKUs only — sold-out rows (`quantity_on_hand <= 0`) are pruned every simulated day. The internal `demand_score` and `source` fields are deliberately **not** exposed.                                                                             |
| `pending_orders`               | `list[PendingOrder]`           | In-transit orders with `days_remaining`, placement `location`, `created_day`, `status`, `buying_price`, `selling_price`.                                                                                                                                              |
| `store_actions`                | `list[StoreActionCatalogItem]` | Full catalog of 8 actions with `is_active` reflecting current state.                                                                                                                                                                                                  |
| `notes`                        | `list[Note]`                   | All strategy notes the agent has created/updated this episode (`note_id`, `text`, `created_day`, `updated_day`).                                                                                                                                                      |
| `social_feed`                  | `list[SocialPost]`             | Always built with `days=3, mode="compact"` (see `social_media` tool below). Each: `post`, `views`, `date`.                                                                                                                                                            |
| `latest_buying_search_results` | `list[BuyingSearchResult]`     | Sticky cache from the **last** `buying_search` call; required to order any product not already in `stock`.                                                                                                                                                            |
| `available_action`             | `AvailableActionSpec`          | LLM-facing guide: `name`, `description`, `pass_action`, `example_action`, `tools[]` (each `name`, `description`, `input_schema` JSON Schema, `notes[]`), and four standing advisory `notes[]` (capacity, default selling multiplier, pricing-vs-conversion tradeoff). |
| `summary`                      | `str`                          | One-line human summary of the step.                                                                                                                                                                                                                                   |
| `reward`                       | `float | None`                 | `0.0` on `reset()`, the clamped reward on `step()`.                                                                                                                                                                                                                   |
| `done`                         | `bool`                         | True iff bankrupt or past horizon.                                                                                                                                                                                                                                    |
| `metadata`                     | `dict`                         | See [Reward, `done`, and metadata](#reward-done-and-metadata).                                                                                                                                                                                                        |


### `StoreSnapshot`

```text
day, date (ISO YYYY-MM-DD),
bank_balance_inr, customer_satisfaction (1..100), daily_sales_capacity,
cumulative_profit_inr,
active_action_ids: list[int]  (sorted),
active_recurring_cost_inr,
total_skus, sku_capacity, folded_capacity, hanger_capacity, display_capacity,
episode_horizon_days, commit_window_days, reward_horizon_days
```

### `StockItem`

```text
id, product_name, gender ("male"|"female"|"unisex"),
buying_price, date_purchased (ISO), selling_price,
location ("folded"|"hanger"|"display"),
quantity_on_hand (float), stock_value (= buying_price * quantity_on_hand)
```

`id` for seed rows is a 32-hex catalog hash; for newly arrived ordered SKUs without a search-provided id, `_prepare_bundle` synthesizes `SKU-####`.

### `PendingOrder`

```text
order_id ("FASH-####"),
product_name, gender, quantity (int),
location, source,
buying_price, selling_price,
days_remaining (decremented each simulated day),
status ("pending"), created_day
```

### `BuyingSearchResult`

```text
product_name, gender,
price (vendor list price; informational),
buying_price (what your bank is debited per unit),
default_selling_price (= buying_price * 1.25),
source, eta_days (default 3), query
```

When the external service does not return a `buying_price`, the adapter assumes `buying_price = source_price * 0.5`, then `default_selling_price = round(buying_price * 1.25, 2)`.

---

## Bundled action (`FashionstoreenvAction`, `POST /step`)

Every 3-day window, send one `FashionstoreenvAction` (all fields optional with sensible defaults).


| Field        | Type                       | Notes                                                      |
| ------------ | -------------------------- | ---------------------------------------------------------- |
| `orders`     | `list[OrderRequest]`       | Default `[]`.                                              |
| `prices`     | `list[PriceUpdate] | None` | Default `None`.                                            |
| `action_ids` | `list[int]`                | Default `[]`.                                              |
| `notes`      | `list[NoteOperation]`      | Default `[]`. Equivalent to calling the `edit_notes` tool. |


A pure pass action is `FashionstoreenvAction()` (this is also exposed as `observation.available_action.pass_action`).

### `OrderRequest`


| Param      | Type                       | Validation                                                                                                                                                                                                                            |
| ---------- | -------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `product`  | `str`                      | **Exact** match to either an in-stock `product_name` (re-order) **or** a name in `latest_buying_search_results` (new SKU). Otherwise rejected at `_validate_action`.                                                                  |
| `gender`   | `"male"|"female"|"unisex"` | —                                                                                                                                                                                                                                     |
| `quantity` | `int`                      | `> 0`. Duplicate order lines for the same product are accepted and create separate pending rows.                                                                                                                                      |
| `source`   | `str`                      | Default `"Buying Search"`. For re-orders the existing stock row's source wins; for new SKUs the search result's source wins; `request.source` is only a fallback. ETA distribution is keyed on this source via `SELLER_ETA_PROFILES`. |


**On placement:** `bank_balance_inr -= buying_price * quantity` immediately. A pending row is appended with `order_id = FASH-{next_order_id:04d}` and `days_remaining = max(1, quoted_eta + sampled_offset)`.

**Location assignment:**

```text
location = assigned_order_locations[product]                # net-new SKUs only
        or pending_location_by_product[product]            # match an in-flight order
        or stock_by_product[product]["location"]           # match the live SKU
        or "folded"                                        # safety default
```

For **net-new** SKUs `_assign_order_locations` picks the first slot from `LOCATION_PLACEMENT_PRIORITY = ("display", "hanger", "folded")` that has remaining unique-SKU capacity. If none, the action is rejected.

### `PriceUpdate`


| Param              | Type                                 | Notes                                                                                             |
| ------------------ | ------------------------------------ | ------------------------------------------------------------------------------------------------- |
| `product`          | `str`                                | Must be an in-stock `product_name`. Duplicate `product` in one bundle is rejected.                |
| `price`            | `float | None`                       | If set, `> 0`; new selling price (₹).                                                             |
| `discount_percent` | `float | None`                       | If set, `0..90`. Multiplicative on the **post-price** value: `selling_price *= 1 - discount/100`. |
| `location`         | `"folded"|"hanger"|"display" | None` | If set, moves the SKU; per-location capacity is rechecked.                                        |


At least one of the three must be set per item. After applying, `selling_price = max(1.0, selling_price)` and `stock_value` is refreshed.

### `NoteOperation`


| Param       | Type                         | When required                                         |
| ----------- | ---------------------------- | ----------------------------------------------------- |
| `operation` | `"create"|"update"|"delete"` | Always.                                               |
| `note_id`   | `str | None`                 | Required for `update` / `delete`; must already exist. |
| `text`      | `str | None`                 | Required for `create` and `update`.                   |


`note_id` is assigned as `NOTE-{next_note_id:04d}` on create. Listing notes is done by reading `observation.notes` — there is no `list` operation.

---

## Tools API (HTTP + in-process)

All three tools also exist as in-process methods on `FashionstoreenvEnvironment` and as JSON-Schema-typed `ToolSpec` entries in `observation.available_action.tools`.

The async HTTP client (`FashionstoreenvEnv` in `client.py`) probes these tool endpoints in order until one returns a non-404, with three payload shapes per path:

```text
POST /tools/{name}        | /tool/{name}      | /tools/{name}/call
POST /tools/call          | /call_tool
payloads tried: arguments, {"name", "arguments"}, {"tool_name", "arguments"}
```

### 1. `buying_search(query, gender, limit=10)` → `list[BuyingSearchResult]`


| Param    | Type  | Bounds                                        |
| -------- | ----- | --------------------------------------------- |
| `query`  | `str` | non-empty (trimmed)                           |
| `gender` | `str` | normalized to `male`/`female`/`unisex`        |
| `limit`  | `int` | clamped to `1..50` (Pydantic + adapter clamp) |


**Effect.** Replaces `runtime["latest_buying_search_results"]` with serialized rows and returns them.

**Caching.** `BuyingSearchClient` keeps an in-memory cache keyed by `(day, query.lower(), gender, limit)`. Repeated calls within the same simulated day are free.

**Adapter.** `server/buying_search.py` POSTs JSON to `BUYING_SEARCH_BASE_URL + "/search"` (the `/search` suffix is auto-added unless the URL already ends with it). Optional `Authorization: Bearer <BUYING_SEARCH_AUTH_TOKEN>`, timeout `BUYING_SEARCH_TIMEOUT_SECONDS` (default 8). Setting `BUYING_SEARCH_BASE_URL=""` switches to deterministic local synthetic results — used by tests.

The default `BUYING_SEARCH_BASE_URL` is `https://fashion-mcp-875220715838.europe-west1.run.app`.

The adapter accepts payloads shaped as a list, or `{"results"|"items"|"products": [...]}`. Per row it accepts:

```text
product_name | name | title           → product_name (else "<query.title()> Option <i>")
gender                                → product_gender (default = request gender)
price | selling_price | mrp           → source_price (else deterministic fallback)
buying_price (optional)               → buying_price (else source_price * 0.5)
source | seller (optional)            → source (default "Buying Search")
eta_days (optional, default 3)        → eta_days
```

### 2. `social_media(days=3, mode="compact")` → `list[SocialPost]`


| Param  | Type              | Bounds                   |
| ------ | ----------------- | ------------------------ |
| `days` | `int`             | `1..30` (Pydantic clamp) |
| `mode` | `"compact"|"all"` | —                        |


Reads `social_media/M_D_Y.json` for each of the last `days` calendar days from the live `runtime["store"]["date"]`. In `compact` mode each daily file is truncated to its first 5 rows; results are then sorted by `views` DESC and capped at `max(5, days*5)`. In `all` mode every row is returned (still sorted by views DESC). **Read-only**, never mutates commercial state.

The default observation `social_feed` is built with `days=3, mode="compact"` regardless of whether the agent calls the tool.

### 3. `edit_notes(operations)` → `list[Note]`

Same `operations` shape and validation as `FashionstoreenvAction.notes`. Returns the updated full notes list. Equivalent to bundling `notes` in the next `step()`.

The advertised input schema is the `**NotesRequest`** Pydantic model: `{"operations": [...]}`.

---

## Background simulation (sales, costs, arrivals)

All names match `server/fashionStoreEnv_environment.py`.

### Constants

```python
LOCATION_CAPACITY = {"folded": 500, "hanger": 250, "display": 50}
LOCATION_DEMAND_LIFT = {"folded": 0.0, "hanger": 5.0, "display": 10.0}
LOCATION_PLACEMENT_PRIORITY = ("display", "hanger", "folded")
DEFAULT_SELLING_MULTIPLIER = 1.25
SELLER_ETA_PROFILES = {
    "Buying Search": {"offsets": [-1, 0, 1], "weights": [1, 5, 2]},
    "Supplier X":    {"offsets": [ 0, 1, 2], "weights": [3, 3, 1]},
    "Seed":          {"offsets": [ 0],       "weights": [1]},
}
DAILY_BASE_EXPENSE_INR = 6500   # hardcoded in _simulate_days
```

`_sample_actual_eta(source, quoted_eta)` returns `max(1, quoted_eta + offset)` where `offset` is sampled per source's distribution. Unknown sources fall back to the `"Buying Search"` profile.

### Per-SKU selling score (per simulated day, per branch)

```text
demand    = stock.demand_score + LOCATION_DEMAND_LIFT[stock.location]
margin_pct = ((selling_price - buying_price) / selling_price) * 100   # 0 if selling_price <= 0
score     = max(0, demand - margin_pct * 3)
```

`demand_score` is **not** in the observation. It is refreshed at the start (and end) of each simulated day from `demand.npz` for the current ISO date — only for SKUs whose `id` is present in `demand.npz`. The matching key is the non-zero-padded `M-D-YYYY` form (e.g. `1-4-2026`). When refreshed, `stock.source` is rewritten to `"demand.npz:<ISO date>"`.

For new orders whose product isn't in `demand.npz`, `_fallback_order_demand_score` returns `np.median(demand[:, today])`, or `30.0` if `demand.npz` is empty / today is missing.

### One simulated day

```text
1. _refresh_daily_demand_scores(runtime)
2. recurring_cost = sum(catalog[id].recurring_cost_inr for id in active_action_ids)
3. (revenue, cogs, units_sold, unmet_demand) = _run_daily_sales(runtime)
4. daily_expense = 6500 + recurring_cost
   bank_balance_inr      += revenue - daily_expense
   cumulative_profit_inr += revenue - cogs - daily_expense
5. _advance_pending_orders(runtime)   # decrement days_remaining; receive at <= 0
6. _prune_sold_out_stock(runtime)     # drop rows where quantity_on_hand <= 0
7. _advance_date(runtime)             # day += 1; date = next ISO day
8. _refresh_daily_demand_scores(runtime)  # also refreshed end-of-day for next loop
```

### `_run_daily_sales` (the allocator)

```text
daily_order_processing = daily_sales_capacity * customer_satisfaction / 100
if daily_order_processing <= 0:           return (0, 0, 0, 0)

# Build candidates: in-stock with quantity_on_hand > 0 and score > 0
total_score = sum(score_sku for sku in candidates)
if total_score <= 0:                      return (0, 0, 0, daily_order_processing)

# Allocate proportionally
for sku in candidates:
    desired_sales = daily_order_processing * score_sku / total_score
    actual_sales  = min(quantity_on_hand_sku, desired_sales)
    unmet_demand += max(0, desired_sales - actual_sales)
    quantity_on_hand_sku -= actual_sales
    revenue              += actual_sales * selling_price_sku
    cogs                 += actual_sales * buying_price_sku
    units_sold           += actual_sales
    refresh stock_value
return (revenue, cogs, units_sold, unmet_demand)
```

### Order arrivals (`_receive_order`)

When `days_remaining <= 0`:

- **Existing SKU** (matching `product_name`):
  - `new_qty = old_qty + order.quantity`
  - `buying_price` becomes the **weighted average**: `(old_qty * old_buying + order.qty * order.buying) / new_qty`
  - `quantity_on_hand = new_qty`; refresh `stock_value`
- **New SKU**: append a new stock row with the order's `location`, `selling_price`, `gender`, `source`, and `demand_score` from the order (search-provided or median fallback). `date_purchased` is set to the current day.

### Customer-satisfaction update (once per `step`, not per day)

After `_apply_bundle` on `commit_branch`:

```text
if score_after <= 0:
    next_satisfaction = clamp(prior_satisfaction, 1, 100)
else:
    next_satisfaction = (1 + (score_after - score_before) / score_after) * prior_satisfaction
    next_satisfaction = clamp(next_satisfaction, 1, 100)
```

`score_before` is computed on the **live** runtime (pre-bundle); `score_after` on `commit_branch` (post-bundle, before any day rolls). New orders do not appear in `stock` until they arrive, so the score change is dominated by **prices, locations, in-stock quantities** and by capacity changes from store-action activations. The same `next_satisfaction` is then written to **both** `commit_branch` and `reward_branch`.

The helpers `_update_customer_satisfaction_after_action` and `_adjust_daily_satisfaction` are defined but **never called** in the live `step` path. The store-action `customer_satisfaction_delta` is therefore inert today.

### Capacity validation (`_validate_capacity` + `_validate_price_location_capacity`)

Computed against the live runtime (not the branch copies):

```text
unique_total = |distinct stock product_names|
             + |pending NEW product_names not in stock|
             + |action.orders for NEW products|
must satisfy: unique_total <= sku_capacity                        # default 800

per location:
  count = stock at location + pending NEW at location + assigned NEW from this bundle
  must satisfy: count <= {folded: 500, hanger: 250, display: 50}
```

Re-orders (units of an existing SKU, or another order for an in-flight new SKU) **don't** consume unique-SKU budget. Moving an in-stock SKU via `prices[].location` triggers a destination-only capacity recheck.

---

## Reward, `done`, and metadata

### Reward formula

```text
starting_capital = bank_balance_inr + sum(stock_value)   # live runtime, pre-bundle
starting_profit  = cumulative_profit_inr                 # live runtime, pre-bundle

# After _apply_bundle + 6-day _simulate_days on reward_branch:
ending_profit    = reward_branch.cumulative_profit_inr
ending_capital   = reward_branch.bank_balance_inr + sum(reward_branch.stock_value)

profit_earned     = ending_profit - starting_profit
normalized_profit = 0.0 if starting_capital <= 0 else profit_earned / starting_capital
reward            = clamp(0.5 + normalized_profit, 0.0, 1.0)
```

Centered at `0.5` for zero net-worth-normalized profit. The denominator is **start-of-step net worth**, not horizon profit.

### `done`

```text
if bank_balance_inr < 0:                done_reason = "bank_balance_below_zero"
elif day > EPISODE_HORIZON_DAYS (90):   done_reason = "episode_horizon_reached"
done = bool(done_reason)
```

These checks run on the **live** runtime after `commit_branch` has been promoted, so `day` will equal `start_day + 3` at the time of the check.

### `metadata` keys

```text
metadata.reward_breakdown = {
  starting_capital_inr, ending_capital_inr,
  starting_profit_inr, ending_profit_inr,
  profit_earned_inr, normalized_profit (rounded to 6 dp),
  reward (rounded to 6 dp),
  reward_horizon_days, commit_window_days,
  recurring_costs_paid_inr,            # from the 6-day reward branch
}
metadata.commit_metrics = {
  days_simulated, revenue_inr, cogs_inr, units_sold,
  unmet_demand, recurring_costs_paid_inr,
}
metadata.reward_metrics = {  ... same keys, from the 6-day branch ... }
metadata.done_reason    = "" | "bank_balance_below_zero" | "episode_horizon_reached"
```

`reset()` returns `metadata = {"reset_count": int, "simulation": {commit_window_days, reward_horizon_days, episode_horizon_days}}` and `reward = 0.0`.

---

## HTTP server and deployment

`server/app.py` calls `openenv.core.env_server.http_server.create_app(...)` with `max_concurrent_envs=1` (the env class declares `SUPPORTS_CONCURRENT_SESSIONS = True`, but the app caps it). The OpenEnv app exposes:


| Method | Path                                                                                  | Purpose                                                                                   |
| ------ | ------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------- |
| `POST` | `/reset`                                                                              | Reset and return the first observation.                                                   |
| `POST` | `/step`                                                                               | Body is a JSON-serialized `FashionstoreenvAction`. Returns `{observation, reward, done}`. |
| `GET`  | `/state`                                                                              | Current `State`: `episode_id`, `step_count`.                                              |
| `GET`  | `/schema`                                                                             | Action/observation JSON schemas.                                                          |
| `GET`  | `/health`                                                                             | Liveness probe (used by `Dockerfile` HEALTHCHECK).                                        |
| `WS`   | `/ws`                                                                                 | Persistent session.                                                                       |
| `POST` | `/tools/{name}` (and 4 other variants — see [Tools API](#tools-api-http--in-process)) | Tool calls.                                                                               |


### Local

```bash
uv run --project fashionStoreEnv server                       # console_script
uv run --project fashionStoreEnv python -m fashionStoreEnv.server.app
uv run --project fashionStoreEnv python -m fashionStoreEnv.server.app --port 8001
# or:
uvicorn fashionStoreEnv.server.app:app --host 0.0.0.0 --port 8000 --workers 4
```

Bound at `/` on port 8000 by default.

### Hugging Face Space (Docker)

The README front matter declares `sdk: docker`, `app_port: 8000`, `base_path: /web`. The Dockerfile is multi-stage: build args `BASE_IMAGE` (default `ghcr.io/meta-pytorch/openenv-base:latest`), `BUILD_MODE` (`in-repo` or `standalone`), and `ENV_NAME` (`fashionStoreEnv`). Runtime sets `PATH=/app/.venv/bin:$PATH`, `PYTHONPATH=/app/env:$PYTHONPATH`, runs `uvicorn server.app:app --host 0.0.0.0 --port 8000`, and a `HEALTHCHECK` curls `/health` every 30s.

When hosted on a Space, agents should target `https://<space>/web` instead of `/`.

---

## LLM runner (`infranse.py`)

`infranse.py` is **not** part of the OpenEnv contract; it's a reference client demonstrating how to "play" the env with an OpenAI-compatible model.

### Per step

1. `await env.reset()` once per task, then loop.
2. Build prompt via `_format_observation(obs)` + a 5-step rolling history of `(reward, cash, inventory, profit, satisfaction, day)` summaries.
3. Call OpenAI Chat Completions with `response_format={"type": "json_object"}`, supplying the env's tools as OpenAI function tools (derived from `observation.available_action.tools[].input_schema`).
4. If the model responds with tool calls, execute each via the same `FashionstoreenvEnv` HTTP session (`buying_search`, `social_media`, `edit_notes`) and feed the JSON results back as `role="tool"` messages. **Cap: 4 tool-call rounds per step.** If the model still doesn't yield a final JSON action, the script proceeds with `{}` (empty action).
5. Parse the model JSON into `orders / prices / action_ids / notes` (+ `reasoning` for logs only). Map to `FashionstoreenvAction`. Call `await env.step(...)`.
6. On `step` exception, retry once with a pass action (`FashionstoreenvAction()`); if that also fails, break.

### Observation rendering

`_format_observation` prints:

- Store header (day, date, bank, satisfaction, capacities, recurring cost, active action ids, inventory value).
- **Top 25 stock items by `stock_value`** (name, gender, location, qty, buy/sell price, margin %, value).
- **Low-stock alert** for any in-stock SKU with `0 < quantity_on_hand < 15`.
- Pending orders, inactive store actions, top 10 social posts, search results, notes, and the last `reward_breakdown`.

### Tasks and scoring

```python
TASKS = [{
  "name": "fashion_store_90_day_run",
  "max_steps": 30,             # one episode if no early bankruptcy
  "success_threshold": 0.5,
}]
score   = clamp(sum(rewards) / max_steps, 0, 1)
success = score >= success_threshold
```

### Logs

- Stdout: `[START] task=... env=... model=...`, `[STEP] step=... action=... reward=... done=... error=...`, `[END] success=... steps=... score=... rewards=...`.
- Markdown per-task log at `STORE_RUN_LOG_DIR/<task>_<UTCstamp>.md` with full per-step tables and the raw LLM response inside a `<details>` block.

### JSON shape the model must return

```json
{
  "reasoning": "string (kept in logs, not sent to env)",
  "orders":     [{"product": "exact name", "gender": "female", "quantity": 4}],
  "prices":     [{"product": "exact name", "discount_percent": 10, "location": "hanger"}],
  "action_ids": [1],
  "notes":      [{"operation": "create", "text": "..."}]
}
```

`reasoning` is stripped before serializing the action.

---

## Configuration / environment variables


| Variable                                  | Default                                                 | Used by                                                                           |
| ----------------------------------------- | ------------------------------------------------------- | --------------------------------------------------------------------------------- |
| `OPENAI_API_KEY`                          | *(required for `infranse.py`)*                          | `infranse.py`                                                                     |
| `OPENAI_MODEL` *(or legacy `MODEL_NAME`)* | `gpt-5.4-mini`                                          | `infranse.py`                                                                     |
| `OPENAI_BASE_URL`                         | OpenAI default                                          | `infranse.py` (use to point at compatible endpoints)                              |
| `ENV_URL`                                 | `http://localhost:8000`                                 | `infranse.py` (target OpenEnv server)                                             |
| `STORE_RUN_LOG_DIR`                       | `logs`                                                  | `infranse.py` (per-task Markdown logs)                                            |
| `BUYING_SEARCH_BASE_URL`                  | `https://fashion-mcp-875220715838.europe-west1.run.app` | `server/buying_search.py`. Set to `""` for deterministic local synthetic results. |
| `BUYING_SEARCH_AUTH_TOKEN`                | *(unset)*                                               | Adds `Authorization: Bearer <token>` to outbound search calls.                    |
| `BUYING_SEARCH_TIMEOUT_SECONDS`           | `8`                                                     | HTTP timeout for the search adapter.                                              |


`infranse.py` also calls `dotenv.load_dotenv()` for an optional `.env` file inside `fashionStoreEnv/`.

---

## Data files


| Path                      | Schema                                                                                                                                                             | Role                                                                                    |
| ------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------ | --------------------------------------------------------------------------------------- |
| `data/store_state.csv`    | `day,date,bank_balance_inr,customer_satisfaction,daily_sales_capacity,cumulative_profit_inr,sku_capacity,folded_capacity,hanger_capacity,display_capacity` (1 row) | Initial run state.                                                                      |
| `data/stock.csv`          | `id,product_name,gender,buying_price,date_purchased,selling_price,location,quantity_on_hand`                                                                       | 500 seed SKUs.                                                                          |
| `data/demand_scores.csv`  | `id,product_name,demand_score,source`                                                                                                                              | Initial internal `demand_score` and `source` per `id`. **Not** exposed via `StockItem`. |
| `data/demand.npz`         | npz keys: `ids` (N), `dates` (D, formatted `M-D-YYYY`), `demand` (N×D float), `gender`, and `catalog_*` metadata arrays.                                      | Per-day demand matrix and compact orderable catalog; refreshed into matching live SKUs each simulated day. |
| `data/store_actions.csv`  | `action_id,description,customer_satisfaction_delta,cost_inr,recurring_cost_inr,daily_sales_capacity_delta`                                                         | Activatable catalog.                                                                    |
| `data/pending_orders.csv` | `order_id,product_name,gender,quantity,location,source,buying_price,selling_price,days_remaining,status,created_day`                                               | Seed pending (default empty).                                                           |
| `social_media/M_D_Y.json` | `[{"post": str, "views": int (>=1000 in dataset), "date": ISO}]`                                                                                                   | Per-day posts. 357 daily files cover the full simulated year.                           |


### Regenerating seed data

```bash
uv run --project fashionStoreEnv python fashionStoreEnv/scripts/generate_seed_data.py --date 2026-01-01
```

Reads bundled `data/demand.npz` for the requested date column, partitions products into p10/p25/p50/p75/p90 demand buckets (targets 50/125/150/125/50 = 500), looks up `product_name` and `base_price` from the compact `catalog_*` arrays in the same NPZ, and writes `stock.csv`, `demand_scores.csv`, `store_state.csv`, `pending_orders.csv`, `store_actions.csv`. Demand scores are min-max normalized to `[20, 100]` per the requested day. `selling_price = round(buying_price * 1.25, 2)`.

`scripts/generate_social_media.py` rebuilds the `social_media/` corpus only from optional source assets placed inside `fashionStoreEnv/social_media_source/`. The runtime uses the already-bundled `social_media/*.json` files.

---

## Tests

```bash
uv run --project fashionStoreEnv pytest                       # all
uv run --project fashionStoreEnv pytest -k buying_search      # subset
```

Covered today:

- Reset loads exactly 500 SKUs, capacities match seed, social feed populated, and `StockItem` correctly hides `demand_score` / `source`.
- `BuyingSearchClient._normalize_payload` extracts `buying_price` and computes `default_selling_price = buying_price * 1.25`; `eta_days` defaults to 3.
- External search posts `POST {base}/search` with the expected JSON body and `Content-Type: application/json`.
- `social_media` `compact` ⊆ `all`; all returned posts have `views >= 1000`.
- Notes persist across steps; the `edit_notes` schema is list-shaped (`{"operations": [...]}`).
- `step` advances `day` from 1 → 4 and produces a numeric `reward`.
- `reward = 0.5 + (profit_earned / starting_capital)` for monkey-patched 6-day branches; zero profit ⇒ `0.5`; ±10⁹ ⇒ clamped to `1.0` / `0.0`.
- Sold-out SKUs (`quantity_on_hand <= 0`) are pruned from the next observation.
- `_run_daily_sales` allocator: `daily_sales_capacity=10, satisfaction=2 ⇒ units_sold=0.2`.
- `_product_selling_score` matches `max(0, demand_with_lift − margin*3)`.
- Daily demand scores refresh from `demand.npz`'s `1-4-2026` column on the next day.
- A search-result product can be ordered and appears in the next observation's stock.
- `prices[].location` moves an in-stock SKU into a target location (capacity-checked).

---

## Sharp edges and gotchas

These bite agents and benchmark comparisons. Read carefully.

- **Reward is centered at 0.5** for zero step-profit, with the denominator `starting_capital` (bank + inventory at the start of the step). Profit increases it, loss decreases it, clamped to `[0, 1]`.
- `**stock` is the active sellable list**: rows with `quantity_on_hand <= 0` are pruned every simulated day. `total_skus` reflects the live row count. Plan re-orders **before** they sell out, because once pruned they have to be reordered as new SKUs.
- **Search-backed ordering is stateful and per-session**: a new SKU can only be ordered after `buying_search` has populated `latest_buying_search_results`. `infranse.py` advertises tools to the LLM and executes them inline; bespoke clients must do the same.
- `**buying_search` is cached per `(day, query, gender, limit)`** in process. Repeated calls return the cached list and don't re-hit the external service or refresh `latest_buying_search_results` differently.
- `**max_concurrent_envs=1**` in `server/app.py` even though `FashionstoreenvEnvironment.SUPPORTS_CONCURRENT_SESSIONS = True`. Increase if you want parallel sessions.
- **Inference dependencies are not in `pyproject.toml`**: `openai` and `python-dotenv` are imported by `infranse.py` only; install with `--with openai --with python-dotenv` when using `uv run`.
- **OpenEnv Space vs local paths differ**: front matter declares `base_path: /web` for Space hosting; local server binds at `/` on port 8000.
- `**StockItem` deliberately hides `demand_score` and `source`** even though they exist internally and drive the sales allocator. Agents must infer demand from sales velocity, social signals, and category context.
- **Notes are read-only via observation** — `observation.notes` IS the listing API. There is no `list` op in `edit_notes`.
- **Store-action `customer_satisfaction_delta` is currently inert** in the live `step` path. Activations move `daily_sales_capacity` and pay cash; satisfaction is only nudged via the assortment-appeal score-ratio formula.
- `**_apply_bundle` order is fixed**: prices → store-action activations → orders → notes. Cash is deducted at activation/order placement, not at arrival.
- **Pending order ETAs are sampled** from `SELLER_ETA_PROFILES` and floored at 1, so an order with `eta_days=3` and a `Buying Search` source can arrive after 2, 3, or 4 days.
- **Repeat orders inherit the existing/pending location**, not a freshly-assigned one. Only net-new SKUs follow `display → hanger → folded` priority.
- **Pricing operator order**: `price` first, then `discount_percent` multiplicatively, then floored at `1.0`. Setting both in one update is allowed.
- **Weighted-average buying price** on order arrival changes future margin math for the SKU.
- **Demand date keys are non-zero-padded `M-D-YYYY`** (e.g. `1-4-2026`, not `01-04-2026`). The seed-gen script accepts both `YYYY-MM-DD` and `M-D-YYYY` on its CLI.
- **Episode end** triggers when `day > 90`, not `day == 90`. Because each step commits 3 days, the last `done=True` observation will have `day == 91` (if you started at day 1 and took 30 steps without bankruptcy).

This document, `fashionStoreEnv_environment.py`, and `models.py` together fully define the contract; if you find a divergence between them, the code wins and this README has a bug to file.