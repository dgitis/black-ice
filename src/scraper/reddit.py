"""Reddit historical scraper using Arctic Shift API.

Two-step workflow:
  1. `scrape` — fetch all candidate posts from the API, save raw to CSV (network-heavy, do once)
  2. `filter` — apply relevance filters to the raw CSV, write filtered CSV (local-only, iterate freely)
"""

import csv
import re
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

BASE_URL = "https://arctic-shift.photon-reddit.com/api/posts/search"

SUBREDDITS = ["vancouvercycling", "vancouver"]

KEYWORDS = ["ice", "black ice", "slippery", "frost", "icy", "wipeout"]

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
RAW_PATH = DATA_DIR / "reddit_raw.csv"
FILTERED_PATH = DATA_DIR / "reddit_ice_reports.csv"

FIELDS = "id,created_utc,subreddit,title,selftext,url,score"

CSV_COLUMNS = ["date", "datetime_utc", "subreddit", "title", "text", "url", "score", "post_id"]

# --- Relevance filtering ---

# Posts from r/vancouvercycling mentioning ice are almost always relevant,
# but r/vancouver needs heavy filtering. We use a two-pass approach:
# 1. Reject posts matching exclusion patterns (ice cream, hockey, etc.)
# 2. Require posts to match at least one road-ice indicator pattern

# Patterns that indicate the post is NOT about road ice
EXCLUDE_PATTERNS = [
    r"\bice\s*cream\b",
    r"\biced\s+(coffee|tea|latte|drink|mocha|capp)\b",
    r"\bhockey\b",
    r"\bice\s*rink\b",
    r"\bskating\s*rink\b",
    r"\bice\s*skating\b",
    r"\bcurling\b",
    r"\bdisney\s+on\s+ice\b",
    r"\bice\s*bomb\b",
    r"\bicebreaker\b",
    r"\bice\s+climb\w*\b",
    r"\bICE\b(?![\s,.]*(road|street|bridge|path|bike|cycl|ride|commut|driv|walk|slip|fall|crash))",  # Immigration enforcement
    r"\bdry\s+ice\b",
    r"\bice\s+fish\b",
    r"\bice\s+wine\b",
    r"\bshaved\s+ice\b",
    r"\bice\s+cap\b",
    r"\bice\s+tea\b",
    r"\bice\s+cube\b",
    r"\bice\s+water\b",
    r"\bice\s+pack\b",
    r"\bice\s+bath\b",
    r"\brestaurant\b",
    r"\bErnest\s+Ice\b",
    r"\bRain\s+or\s+Shine\b",
    r"\bBella\s+Gelateria\b",
    r"\bcurrency\s+exchange\b",
]

# Patterns that indicate the post IS about road/weather ice conditions
ROAD_ICE_PATTERNS = [
    r"\bblack\s+ice\b",
    r"\bsheet\s+of\s+ice\b",
    r"\bpure\s+ice\b",
    r"\bicy\s+(road|street|path|sidewalk|bridge|hill|commut|morning|out\b|today|condition|patch)",
    r"\bice\s+on\s+(the\s+)?(road|street|path|sidewalk|bridge|seawall|bike)",
    r"\bicy\s+(out\s+there|this\s+morning|today)",
    r"\bit.{0,5}s?\s+icy\b",
    r"\bslippery\s+(road|street|path|sidewalk|bridge|out\b|today|morning|commut|condition)",
    r"\bfrost\s+(on|warning|advisory|today|this\s+morning|overnight)",
    r"\b(roads?|streets?|paths?|bridges?|sidewalks?)\s+(are\s+)?(icy|slippery|frozen|glazed|treacherous)",
    r"\b(roads?|streets?|paths?|bridges?|sidewalks?).{0,20}(icy|slippery|frozen|glazed|treacherous)",
    r"\b(wipe\s*out|crash|fell|slid|slip|slam)\b.{0,40}\b(ice|icy|frost|slippery)\b",
    r"\b(ice|icy|frost|slippery)\b.{0,40}\b(wipe\s*out|crash|fell|slid|slip|slam)\b",
    r"\bheads?\s+up\b.{0,60}\b(ice|icy|frost|slippery)\b",
    r"\bPSA\b.{0,60}\b(ice|icy|frost|slippery)\b",
    r"\b(bike|cycl|ride|riding|commut).{0,40}\b(ice|icy|frost|slippery)\b",
    r"\b(ice|icy|frost|slippery)\b.{0,40}\b(bike|cycl|ride|riding|commut)\b",
    r"\bfreezing\s+rain\b",
    r"\bwatch\s+out\b.{0,40}\b(ice|icy|frost|slippery)\b",
    r"\bcareful\b.{0,40}\b(ice|icy|frost|slippery)\b",
    r"\b(drive|driving)\b.{0,40}\b(ice|icy|slippery)\b",
    r"\bice\b.{0,30}\b(drive|driving)\b",
    r"\b(hwy|highway|off-ramp|ramp|overpass).{0,30}\b(ice|icy)\b",
    r"\bice\b.{0,30}\b(hwy|highway|off-ramp|ramp|overpass)\b",
    r"\bpedestrian.{0,30}(icy|slippery)\b",
    r"\b(icy|slippery).{0,30}pedestrian\b",
]

_exclude_re = [re.compile(p, re.IGNORECASE) for p in EXCLUDE_PATTERNS]
_road_ice_re = [re.compile(p, re.IGNORECASE) for p in ROAD_ICE_PATTERNS]


def is_relevant_ice_post(post: dict) -> bool:
    """Check if a post is actually about road/cycling ice conditions."""
    title = post.get("title", "")
    text = post.get("selftext", "") or post.get("text", "")
    combined = f"{title} {text}"
    subreddit = post.get("subreddit", "").lower()

    # r/vancouvercycling posts are much more likely to be relevant —
    # any mention of ice/frost/slippery in a cycling sub is probably real
    if subreddit == "vancouvercycling":
        for pattern in _exclude_re:
            if pattern.search(combined):
                return False
        return True

    # For r/vancouver, require both: no exclusion match AND a road-ice indicator
    for pattern in _exclude_re:
        if pattern.search(combined):
            return False

    for pattern in _road_ice_re:
        if pattern.search(combined):
            return True

    return False


# --- Scraping (network) ---

def search_subreddit(subreddit: str, query: str, after: str = "2015-01-01", before: str | None = None) -> list[dict]:
    """Search a subreddit for posts matching a query via Arctic Shift."""
    params = {
        "subreddit": subreddit,
        "query": query,
        "after": after,
        "before": before or datetime.now().strftime("%Y-%m-%d"),
        "sort": "asc",
        "limit": 100,
        "fields": FIELDS,
    }

    all_results = []
    current_after = after

    while True:
        params["after"] = current_after

        for attempt in range(3):
            resp = requests.get(BASE_URL, params=params, timeout=30)
            if resp.status_code == 429:
                wait = 2 ** (attempt + 1)
                print(f"  Rate limited, waiting {wait}s...")
                time.sleep(wait)
                continue
            resp.raise_for_status()
            break
        else:
            print(f"  Giving up after 3 rate limit retries")
            break

        data = resp.json().get("data", [])

        if not data:
            break

        all_results.extend(data)
        current_after = str(data[-1]["created_utc"])

        if len(data) < 100:
            break

        time.sleep(1)

    return all_results


def scrape(output_path: Path = RAW_PATH) -> None:
    """Fetch all candidate posts from the API and save raw (unfiltered) to CSV."""
    seen_ids = set()
    results = []

    for subreddit in SUBREDDITS:
        for keyword in KEYWORDS:
            print(f"Searching r/{subreddit} for '{keyword}'...")
            posts = search_subreddit(subreddit, keyword)
            for post in posts:
                if post["id"] not in seen_ids:
                    seen_ids.add(post["id"])
                    results.append(post)
            time.sleep(0.5)

    print(f"Found {len(results)} unique posts")

    output_path.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    for post in results:
        created = datetime.fromtimestamp(post["created_utc"], timezone.utc)
        rows.append({
            "date": created.strftime("%Y-%m-%d"),
            "datetime_utc": created.isoformat(),
            "subreddit": post.get("subreddit", ""),
            "title": post.get("title", ""),
            "text": post.get("selftext", ""),
            "url": post.get("url", ""),
            "score": post.get("score", 0),
            "post_id": post.get("id", ""),
        })

    rows.sort(key=lambda r: r["date"])

    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Wrote {len(rows)} raw posts to {output_path}")


# --- Filtering (local only) ---

def filter_posts(raw_path: Path = RAW_PATH, output_path: Path = FILTERED_PATH) -> None:
    """Apply relevance filter to the raw CSV and write filtered CSV."""
    import pandas as pd

    df = pd.read_csv(raw_path)
    before_count = len(df)

    relevant = []
    for _, row in df.iterrows():
        post = {
            "title": str(row.get("title", "")),
            "selftext": str(row.get("text", "")),
            "subreddit": str(row.get("subreddit", "")),
        }
        if is_relevant_ice_post(post):
            relevant.append(row)

    filtered = pd.DataFrame(relevant, columns=df.columns)
    filtered.to_csv(output_path, index=False)
    print(f"Filtered {before_count} -> {len(filtered)} relevant posts")
    print(f"Wrote to {output_path}")


def main():
    import sys
    usage = "Usage: python -m src.scraper.reddit [scrape|filter]"

    if len(sys.argv) < 2:
        print(usage)
        print("  scrape  — fetch posts from Arctic Shift API (slow, do once)")
        print("  filter  — apply relevance filter to raw data (fast, iterate freely)")
        sys.exit(1)

    command = sys.argv[1]
    if command == "scrape":
        scrape()
        filter_posts()
    elif command == "filter":
        filter_posts()
    else:
        print(usage)
        sys.exit(1)


if __name__ == "__main__":
    main()
