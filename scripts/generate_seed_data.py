"""Generate deterministic seed CSVs for the fashion-store simulation."""

from __future__ import annotations

import csv
import json
from collections import Counter
import argparse
from datetime import date, timedelta
from pathlib import Path
from statistics import quantiles
from typing import Any

PACKAGE_DIR = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PACKAGE_DIR / "data"
DEMAND_PATH = OUTPUT_DIR / "demand.npz"
START_DATE = date(2026, 1, 1)
EPISODE_ROOT = OUTPUT_DIR / "episodes"
EPISODE_START = date(2026, 1, 1)
EPISODE_STEP_DAYS = 15
EPISODE_COUNT = 19
REQUIRED_CATALOG_METADATA_KEYS = {
    "catalog_ids",
    "catalog_product_names",
    "catalog_gender",
    "catalog_buying_price",
    "catalog_default_selling_price",
}


def location_for(rank: int) -> str:
    if rank < 50:
        return "display"
    if rank < 300:
        return "hanger"
    return "folded"


def purchase_date_for(percentile_name: str, index: int, stock_date: date) -> str:
    ages = {
        "p90": 8,
        "p75": 18,
        "p50": 35,
        "p25": 70,
        "p10": 115,
    }
    days_old = ages[percentile_name] + (index % 11)
    return (stock_date - timedelta(days=days_old)).isoformat()


def demand_date_key(value: str) -> str:
    raw_value = value.strip()
    if not raw_value:
        raise ValueError("Date is required.")

    try:
        parsed_date = date.fromisoformat(raw_value)
        return f"{parsed_date.month}-{parsed_date.day}-{parsed_date.year}"
    except ValueError:
        pass

    normalized_value = raw_value.replace("_", "-")
    month, day, year = normalized_value.split("-", maxsplit=2)
    parsed_date = date(int(year), int(month), int(day))
    return f"{parsed_date.month}-{parsed_date.day}-{parsed_date.year}"


def demand_date_iso(value: str) -> str:
    month, day, year = demand_date_key(value).split("-")
    return date(int(year), int(month), int(day)).isoformat()


def load_demand_candidates(target_date: str) -> list[dict[str, Any]]:
    try:
        import numpy as np
    except ImportError as exc:  # pragma: no cover - depends on local environment
        raise RuntimeError("Generating seed stock from demand.npz requires numpy.") from exc

    target_key = demand_date_key(target_date)
    with np.load(DEMAND_PATH, allow_pickle=True) as demand_data:
        required_keys = {"ids", "gender", "dates", "demand"}
        missing_keys = required_keys - set(demand_data.files)
        if missing_keys:
            raise KeyError(f"Missing required demand.npz keys: {', '.join(sorted(missing_keys))}")

        ids = demand_data["ids"]
        genders = demand_data["gender"]
        dates = demand_data["dates"]
        demand = demand_data["demand"]
        date_to_column = {str(row): index for index, row in enumerate(dates)}
        column_index = date_to_column.get(target_key)
        if column_index is None:
            first_date = str(dates[0])
            last_date = str(dates[-1])
            raise ValueError(
                f"Date {target_date!r} was not found in {DEMAND_PATH}. "
                f"Available demand dates are {first_date} through {last_date}."
            )

        raw_demand_scores = demand[:, column_index].astype(float)
        min_demand_score = float(raw_demand_scores.min())
        max_demand_score = float(raw_demand_scores.max())
        if max_demand_score <= min_demand_score:
            demand_scores = [100.0 for _ in raw_demand_scores]
        else:
            demand_scores = [
                20.0
                + (
                    (float(score) - min_demand_score)
                    / (max_demand_score - min_demand_score)
                    * 80.0
                )
                for score in raw_demand_scores
            ]
        return [
            {
                "id": str(product_id),
                "gender": str(product_gender).strip().lower(),
                "demand_score": round(float(demand_score), 2),
                "source": f"demand.npz:{target_key}",
            }
            for product_id, product_gender, demand_score in zip(ids, genders, demand_scores)
        ]


def _load_npz_catalog_rows(product_ids: set[str] | None = None) -> list[dict[str, Any]]:
    try:
        import numpy as np
    except ImportError as exc:  # pragma: no cover - depends on local environment
        raise RuntimeError("Reading bundled catalog metadata from demand.npz requires numpy.") from exc

    with np.load(DEMAND_PATH, allow_pickle=True) as demand_data:
        missing_keys = REQUIRED_CATALOG_METADATA_KEYS - set(demand_data.files)
        if missing_keys:
            raise KeyError(
                "demand.npz is missing bundled catalog metadata keys: "
                f"{', '.join(sorted(missing_keys))}"
            )

        ids = [str(value).strip() for value in demand_data["catalog_ids"]]
        product_names = [
            str(value).strip()
            for value in demand_data["catalog_product_names"]
        ]
        raw_titles = (
            [str(value).strip() for value in demand_data["catalog_raw_titles"]]
            if "catalog_raw_titles" in demand_data.files
            else product_names
        )
        genders = [str(value).strip().lower() for value in demand_data["catalog_gender"]]
        buying_prices = demand_data["catalog_buying_price"].astype(float)
        selling_prices = demand_data["catalog_default_selling_price"].astype(float)
        sources = (
            [str(value).strip() for value in demand_data["catalog_source"]]
            if "catalog_source" in demand_data.files
            else ["Catalog"] * len(ids)
        )

    selected_ids = set(product_ids or [])
    rows: list[dict[str, Any]] = []
    for index, product_id in enumerate(ids):
        if product_ids is not None and product_id not in selected_ids:
            continue
        product_name = product_names[index] if index < len(product_names) else ""
        if not product_id or not product_name:
            continue
        rows.append(
            {
                "id": product_id,
                "raw_title": raw_titles[index] if index < len(raw_titles) else product_name,
                "product_name": product_name,
                "gender": genders[index] if index < len(genders) else "unisex",
                "buying_price": round(float(buying_prices[index]), 2),
                "default_selling_price": round(float(selling_prices[index]), 2),
                "source": sources[index] if index < len(sources) and sources[index] else "Catalog",
            }
        )

    if product_ids is not None:
        found_ids = {row["id"] for row in rows}
        missing_ids = selected_ids - found_ids
        if missing_ids:
            sample_ids = ", ".join(sorted(missing_ids)[:5])
            raise ValueError(
                f"Missing bundled catalog metadata for {len(missing_ids)} product IDs: {sample_ids}"
            )
    return rows


def load_catalog_metadata(product_ids: set[str]) -> dict[str, dict[str, Any]]:
    return {
        row["id"]: {
            "product_name": row["product_name"],
            "base_price": row["buying_price"],
        }
        for row in _load_npz_catalog_rows(product_ids)
    }

def load_full_catalog_metadata() -> list[dict[str, Any]]:
    return _load_npz_catalog_rows()


def update_demand_catalog_metadata() -> None:
    """Validate bundled catalog metadata kept in demand.npz.

    The environment no longer reads root-level catalog JSON files. The compact
    catalog arrays already embedded in demand.npz are the source of truth.
    """

    load_full_catalog_metadata()


def percentile_bucket(value: float, cutoffs: list[float]) -> str:
    if value >= cutoffs[3]:
        return "p90"
    if value >= cutoffs[2]:
        return "p75"
    if value >= cutoffs[1]:
        return "p50"
    if value >= cutoffs[0]:
        return "p25"
    return "p10"


def select_seed_stock(candidates: list[dict[str, Any]], stock_date: date) -> list[dict[str, Any]]:
    demand_values = [row["demand_score"] for row in candidates]
    cutoffs = quantiles(demand_values, n=5)
    buckets: dict[str, list[dict[str, Any]]] = {key: [] for key in ["p90", "p75", "p50", "p25", "p10"]}
    for row in candidates:
        buckets[percentile_bucket(float(row["demand_score"]), cutoffs)].append(row)

    selected: list[dict[str, Any]] = []
    targets = {"p90": 50, "p75": 125, "p50": 150, "p25": 125, "p10": 50}
    for bucket_name, target in targets.items():
        bucket_rows = sorted(
            buckets[bucket_name],
            key=lambda row: (-float(row["demand_score"]), row["id"]),
        )
        for row in bucket_rows[:target]:
            item = dict(row)
            item["date_purchased"] = purchase_date_for(bucket_name, len(selected), stock_date)
            selected.append(item)

    selected.sort(key=lambda row: (-float(row["demand_score"]), row["id"]))
    metadata_by_id = load_catalog_metadata({str(row["id"]) for row in selected})
    product_name_counts = Counter(
        metadata_by_id[str(row["id"])]["product_name"] for row in selected
    )
    for index, row in enumerate(selected):
        metadata = metadata_by_id[str(row["id"])]
        buying_price = float(metadata["base_price"])
        product_name = str(metadata["product_name"])
        if product_name_counts[product_name] > 1:
            product_name = f"{product_name} ({str(row['id'])[:8]})"
        row["product_name"] = product_name
        row["buying_price"] = round(buying_price, 2)
        row["selling_price"] = round(buying_price * 1.25, 2)
        row["location"] = location_for(index)
        row["quantity_on_hand"] = 4 + (index % 5)
    return selected[:500]


def write_csv(
    output_dir: Path,
    name: str,
    fieldnames: list[str],
    rows: list[dict[str, Any]],
) -> None:
    path = output_dir / name
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def generate_seed_data(
    target_date: str = START_DATE.isoformat(),
    output_dir: Path | None = None,
) -> None:
    resolved_output_dir = output_dir if output_dir is not None else OUTPUT_DIR
    resolved_output_dir.mkdir(parents=True, exist_ok=True)
    update_demand_catalog_metadata()
    stock_date = date.fromisoformat(demand_date_iso(target_date))
    stock_rows = select_seed_stock(load_demand_candidates(target_date), stock_date)
    write_csv(
        resolved_output_dir,
        "stock.csv",
        [
            "id",
            "product_name",
            "gender",
            "buying_price",
            "date_purchased",
            "selling_price",
            "location",
            "quantity_on_hand",
        ],
        stock_rows,
    )
    write_csv(
        resolved_output_dir,
        "demand_scores.csv",
        [
            "id",
            "product_name",
            "demand_score",
            "source",
        ],
        stock_rows,
    )
    write_csv(
        resolved_output_dir,
        "store_state.csv",
        [
            "day",
            "date",
            "bank_balance_inr",
            "customer_satisfaction",
            "daily_sales_capacity",
            "cumulative_profit_inr",
            "sku_capacity",
            "folded_capacity",
            "hanger_capacity",
            "display_capacity",
        ],
        [
            {
                "day": 1,
                "date": stock_date.isoformat(),
                "bank_balance_inr": 500000,
                "customer_satisfaction": 70,
                "daily_sales_capacity": 180,
                "cumulative_profit_inr": 0,
                "sku_capacity": 800,
                "folded_capacity": 500,
                "hanger_capacity": 250,
                "display_capacity": 50,
            }
        ],
    )
    write_csv(
        resolved_output_dir,
        "pending_orders.csv",
        [
            "order_id",
            "product_name",
            "gender",
            "quantity",
            "location",
            "source",
            "buying_price",
            "selling_price",
            "days_remaining",
            "status",
            "created_day",
        ],
        [],
    )
    write_csv(
        resolved_output_dir,
        "store_actions.csv",
        [
            "action_id",
            "description",
            "goal",
            "customer_satisfaction_delta",
            "cost_inr",
            "recurring_cost_inr",
            "daily_sales_capacity_delta",
        ],
        [
            {
                "action_id": 1,
                "description": "Trend window and display reset",
                "goal": "Convert current social-trend SKUs using existing display and hanger space",
                "customer_satisfaction_delta": 1,
                "cost_inr": 9000,
                "recurring_cost_inr": 0,
                "daily_sales_capacity_delta": 10,
            },
            {
                "action_id": 2,
                "description": "Checkout queue and POS speed upgrade",
                "goal": "Reduce lost sales when sales capacity is the bottleneck",
                "customer_satisfaction_delta": 3,
                "cost_inr": 65000,
                "recurring_cost_inr": 400,
                "daily_sales_capacity_delta": 28,
            },
            {
                "action_id": 3,
                "description": "Part-time fitting room stylist rota",
                "goal": "Lift conversion on premium outfits during high traffic periods",
                "customer_satisfaction_delta": 4,
                "cost_inr": 32000,
                "recurring_cost_inr": 1200,
                "daily_sales_capacity_delta": 16,
            },
            {
                "action_id": 4,
                "description": "Targeted creator reel for fresh arrivals",
                "goal": "Create a short demand pulse for newly ordered trend stock",
                "customer_satisfaction_delta": 2,
                "cost_inr": 45000,
                "recurring_cost_inr": 0,
                "daily_sales_capacity_delta": 12,
            },
            {
                "action_id": 5,
                "description": "Markdown rail for aging inventory",
                "goal": "Clear stale stock and release cash while accepting a small brand penalty",
                "customer_satisfaction_delta": -1,
                "cost_inr": 7000,
                "recurring_cost_inr": 0,
                "daily_sales_capacity_delta": 8,
            },
            {
                "action_id": 6,
                "description": "Premium hanger and signage bay",
                "goal": "Improve presentation for high-margin apparel without adding heavy labour",
                "customer_satisfaction_delta": 1,
                "cost_inr": 38000,
                "recurring_cost_inr": 150,
                "daily_sales_capacity_delta": 10,
            },
            {
                "action_id": 7,
                "description": "Same-day local delivery partnership",
                "goal": "Support high-volume online demand after cash and stock depth are strong",
                "customer_satisfaction_delta": 4,
                "cost_inr": 85000,
                "recurring_cost_inr": 2200,
                "daily_sales_capacity_delta": 22,
            },
            {
                "action_id": 8,
                "description": "Loyalty and referral wallet",
                "goal": "Improve repeat purchase satisfaction with modest throughput impact",
                "customer_satisfaction_delta": 3,
                "cost_inr": 28000,
                "recurring_cost_inr": 900,
                "daily_sales_capacity_delta": 4,
            },
            {
                "action_id": 9,
                "description": "Festival bundle merchandising",
                "goal": "Push coordinated ethnic sets when social posts show festive outfit demand",
                "customer_satisfaction_delta": 2,
                "cost_inr": 18000,
                "recurring_cost_inr": 0,
                "daily_sales_capacity_delta": 14,
            },
            {
                "action_id": 10,
                "description": "Demand sensing and buying dashboard",
                "goal": "Make replenishment planning faster for trend spikes across the 90 day run",
                "customer_satisfaction_delta": 1,
                "cost_inr": 24000,
                "recurring_cost_inr": 300,
                "daily_sales_capacity_delta": 6,
            },
            {
                "action_id": 11,
                "description": "Weekend cashier and packing staff",
                "goal": "Add immediate throughput for busy windows at a real daily labour cost",
                "customer_satisfaction_delta": 0,
                "cost_inr": 12000,
                "recurring_cost_inr": 1600,
                "daily_sales_capacity_delta": 32,
            },
            {
                "action_id": 12,
                "description": "Customer returns and alteration desk",
                "goal": "Reduce friction on fit-sensitive products and protect satisfaction",
                "customer_satisfaction_delta": 5,
                "cost_inr": 70000,
                "recurring_cost_inr": 1300,
                "daily_sales_capacity_delta": 8,
            },
        ],
    )


def episode_start_dates() -> list[date]:
    return [EPISODE_START + timedelta(days=EPISODE_STEP_DAYS * i) for i in range(EPISODE_COUNT)]


def generate_all_episode_seeds(root: Path = EPISODE_ROOT) -> list[date]:
    root.mkdir(parents=True, exist_ok=True)
    starts = episode_start_dates()
    for start in starts:
        generate_seed_data(target_date=start.isoformat(), output_dir=root / start.isoformat())
    index_path = root / "index.json"
    index_path.write_text(
        json.dumps(
            {
                "episodes": [start.isoformat() for start in starts],
                "step_days": EPISODE_STEP_DAYS,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return starts


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate deterministic fashion-store seed CSVs.")
    parser.add_argument(
        "--catalog-only",
        action="store_true",
        help="Only validate compact catalog metadata already bundled in demand.npz.",
    )
    parser.add_argument(
        "--date",
        default=START_DATE.isoformat(),
        help=(
            "Demand date used to seed stock. Accepts YYYY-MM-DD or M-D-YYYY. "
            f"Default: {START_DATE.isoformat()}."
        ),
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help=(
            "Directory to write the seed CSVs into. Defaults to the canonical "
            f"package data directory ({OUTPUT_DIR})."
        ),
    )
    parser.add_argument(
        "--episodes",
        action="store_true",
        help=(
            f"Generate {EPISODE_COUNT} per-episode seed datasets stepping every "
            f"{EPISODE_STEP_DAYS} days from {EPISODE_START.isoformat()}. Ignores "
            "--date and --output-dir; writes under --episodes-root."
        ),
    )
    parser.add_argument(
        "--episodes-root",
        default=None,
        help=(
            "Root directory for --episodes output. Defaults to "
            f"{EPISODE_ROOT}."
        ),
    )
    return parser


if __name__ == "__main__":
    args = build_parser().parse_args()
    if args.catalog_only:
        update_demand_catalog_metadata()
        print(f"Validated bundled catalog metadata in {DEMAND_PATH}")
    elif args.episodes:
        episodes_root = Path(args.episodes_root) if args.episodes_root else EPISODE_ROOT
        starts = generate_all_episode_seeds(root=episodes_root)
        print(
            f"Generated {len(starts)} episode seed datasets under {episodes_root} "
            f"(first: {starts[0].isoformat()}, last: {starts[-1].isoformat()})"
        )
    else:
        output_dir = Path(args.output_dir) if args.output_dir else OUTPUT_DIR
        generate_seed_data(target_date=args.date, output_dir=output_dir)
        print(f"Generated seed data in {output_dir} for {demand_date_iso(args.date)}")
