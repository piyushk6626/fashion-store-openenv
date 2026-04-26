"""Generate day-wise fashion social-media rows from trend and post assets."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

PACKAGE_DIR = Path(__file__).resolve().parents[1]
SOURCE_DIR = PACKAGE_DIR / "social_media_source"
TREND_PATH = SOURCE_DIR / "trend.json"
POSTS_DIR = SOURCE_DIR / "posts"
OUTPUT_DIR = PACKAGE_DIR / "social_media"


def slugify(value: str) -> str:
    """Convert a trend name to the local post filename stem."""

    value = value.lower().replace("&", "and")
    value = re.sub(r"[^a-z0-9]+", "_", value)
    return value.strip("_")


def trend_views(value: float) -> int:
    """Convert trend intensity into integer views."""

    if value < 1:
        return 1000
    return int(round(value * 1000))


def extract_posts(payload: dict[str, Any]) -> list[str]:
    """Flatten generated post ideas into plain post text."""

    posts: list[str] = []
    for direction in payload.get("directions", []):
        for item in direction.get("post_ideas", []):
            post = str(item.get("post_idea", "")).strip()
            if post:
                posts.append(post)
    return posts


def load_post_cache() -> dict[str, list[str]]:
    """Load available posts keyed by trend slug."""

    cache: dict[str, list[str]] = {}
    for path in POSTS_DIR.glob("*.json"):
        with path.open(encoding="utf-8") as handle:
            payload = json.load(handle)
        posts = extract_posts(payload)
        if posts:
            cache[path.stem] = posts
    return cache


def build_social_media() -> int:
    """Create one JSON file per date and return file count."""

    if not TREND_PATH.exists() or not POSTS_DIR.exists():
        raise FileNotFoundError(
            "Social-media source assets must live under "
            f"{SOURCE_DIR.relative_to(PACKAGE_DIR)} inside {PACKAGE_DIR.name}. "
            "The runtime environment uses the bundled social_media/*.json files "
            "and does not read repository-level data/."
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with TREND_PATH.open(encoding="utf-8") as handle:
        trends_by_day: dict[str, list[dict[str, Any]]] = json.load(handle)
    post_cache = load_post_cache()

    file_count = 0
    for date_key, trends in trends_by_day.items():
        rows: list[dict[str, Any]] = []
        for trend in trends:
            trend_name = str(trend["trend"])
            posts = post_cache.get(slugify(trend_name))
            if not posts:
                continue
            value = float(trend["value"])
            post_index = int(value * 100) % len(posts)
            rows.append(
                {
                    "post": posts[post_index],
                    "views": trend_views(value),
                    "date": date_key,
                }
            )
        rows.sort(key=lambda row: row["views"], reverse=True)
        if rows:
            output_path = OUTPUT_DIR / f"{date_key.replace('-', '_')}.json"
            with output_path.open("w", encoding="utf-8") as handle:
                json.dump(rows, handle, indent=2, ensure_ascii=False)
            file_count += 1
    return file_count


if __name__ == "__main__":
    count = build_social_media()
    print(f"Generated {count} social media files in {OUTPUT_DIR}")
