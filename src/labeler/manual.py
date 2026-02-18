"""Manual labeling tool for Reddit ice reports.

Presents each post and lets the user label it as:
  y - Confirmed ice: post confirms ice/frost was present on roads/paths
  c - Conditions concern: someone asking about or worried about ice, but not confirmed
  n - Noise: not about road/cycling ice conditions
  s - Skip (unsure)

Saves progress after each label so you can stop and resume anytime.
"""

import sys
from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
FILTERED_PATH = DATA_DIR / "reddit_ice_reports.csv"
LABELS_PATH = DATA_DIR / "manual_labels.csv"


def load_posts(filtered_path: Path = FILTERED_PATH) -> pd.DataFrame:
    return pd.read_csv(filtered_path)


def load_existing_labels(labels_path: Path = LABELS_PATH) -> dict[str, str]:
    """Load any existing manual labels."""
    if not labels_path.exists():
        return {}
    df = pd.read_csv(labels_path)
    return dict(zip(df["post_id"].astype(str), df["label"]))


def save_labels(labels: dict[str, str], labels_path: Path = LABELS_PATH) -> None:
    df = pd.DataFrame([
        {"post_id": pid, "label": label}
        for pid, label in labels.items()
    ])
    df.to_csv(labels_path, index=False)


def label_posts(
    filtered_path: Path = FILTERED_PATH,
    labels_path: Path = LABELS_PATH,
) -> None:
    """Interactive labeling session."""
    posts = load_posts(filtered_path)
    labels = load_existing_labels(labels_path)

    unlabeled = posts[~posts["post_id"].astype(str).isin(labels)]
    total = len(posts)
    done = len(labels)

    print(f"Total posts: {total}")
    print(f"Already labeled: {done}")
    print(f"Remaining: {len(unlabeled)}")
    print()
    print("Commands: y=confirmed ice, c=conditions concern, n=noise, s=skip, q=quit")
    print("=" * 60)

    for i, (_, row) in enumerate(unlabeled.iterrows()):
        post_id = str(row["post_id"])
        print(f"\n[{done + i + 1}/{total}] {row['date']}  r/{row['subreddit']}")
        print(f"Title: {row['title']}")
        text = str(row.get("text", ""))
        if text and text != "nan":
            # Show first 200 chars of body
            preview = text[:200]
            if len(text) > 200:
                preview += "..."
            print(f"Body: {preview}")
        print(f"Score: {row.get('score', '?')}  URL: {row.get('url', '')}")
        print()

        while True:
            try:
                choice = input("Label [y/c/n/s/q]: ").strip().lower()
            except (EOFError, KeyboardInterrupt):
                choice = "q"

            if choice in ("y", "c", "n", "s", "q"):
                break
            print("  Invalid input. Use y/c/n/s/q")

        if choice == "q":
            print(f"\nSaved {len(labels)} labels to {labels_path}")
            save_labels(labels, labels_path)
            return

        label_map = {"y": "ice", "c": "concern", "n": "noise", "s": "skip"}
        labels[post_id] = label_map[choice]
        save_labels(labels, labels_path)

    print(f"\nDone! All {total} posts labeled.")
    print(f"Saved to {labels_path}")

    # Print summary
    counts = pd.Series(labels.values()).value_counts()
    print(f"\nSummary:")
    for label, count in counts.items():
        print(f"  {label}: {count}")


def summary(labels_path: Path = LABELS_PATH) -> None:
    """Print summary of current labels."""
    labels = load_existing_labels(labels_path)
    if not labels:
        print("No labels yet. Run: python3 -m src.labeler.manual")
        return

    counts = pd.Series(labels.values()).value_counts()
    print(f"Total labeled: {len(labels)}")
    for label, count in counts.items():
        print(f"  {label}: {count}")


def main():
    if "--summary" in sys.argv:
        summary()
    else:
        label_posts()


if __name__ == "__main__":
    main()
