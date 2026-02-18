"""Label propagation across cold spells.

Joins Reddit ice report dates with weather data, then propagates positive
labels to adjacent days with similar cold conditions.
"""

from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[2] / "data"

REDDIT_PATH = DATA_DIR / "reddit_ice_reports.csv"
WEATHER_PATH = DATA_DIR / "weather_features.csv"
OUTPUT_PATH = DATA_DIR / "labeled_dataset.csv"

# Propagation parameters
MAX_PROPAGATION_DAYS = 5
COLD_TEMP_THRESHOLD = 4.0  # °C
HIGH_HUMIDITY_THRESHOLD = 75.0  # %


def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load Reddit reports and weather features."""
    reddit = pd.read_csv(REDDIT_PATH, parse_dates=["date"])
    weather = pd.read_csv(WEATHER_PATH, parse_dates=["date"])
    return reddit, weather


def get_report_dates(reddit: pd.DataFrame) -> set:
    """Extract unique dates from Reddit ice reports."""
    return set(reddit["date"].dt.normalize().unique())


def propagate_labels(reddit: pd.DataFrame, weather: pd.DataFrame) -> pd.DataFrame:
    """Create labeled dataset by propagating ice reports across cold spells.

    For each reported ice day, looks at adjacent days (up to MAX_PROPAGATION_DAYS
    forward and back). If the adjacent day has similar cold conditions
    (temp < COLD_TEMP_THRESHOLD and humidity > HIGH_HUMIDITY_THRESHOLD),
    propagates the positive label.
    """
    report_dates = get_report_dates(reddit)

    weather = weather.copy()
    weather["date"] = pd.to_datetime(weather["date"]).dt.normalize()
    weather = weather.sort_values("date").reset_index(drop=True)

    # Initialize labels
    weather["ice_label"] = 0
    weather["label_source"] = "negative"

    # Mark directly reported days
    for idx, row in weather.iterrows():
        if row["date"] in report_dates:
            weather.at[idx, "ice_label"] = 1
            weather.at[idx, "label_source"] = "direct"

    # Propagate labels to adjacent cold days
    direct_indices = weather[weather["label_source"] == "direct"].index.tolist()

    for idx in direct_indices:
        date = weather.at[idx, "date"]

        for offset in range(-MAX_PROPAGATION_DAYS, MAX_PROPAGATION_DAYS + 1):
            if offset == 0:
                continue

            target_date = date + pd.Timedelta(days=offset)
            target_rows = weather[weather["date"] == target_date]

            if target_rows.empty:
                continue

            target_idx = target_rows.index[0]
            target = weather.loc[target_idx]

            # Already labeled directly — don't overwrite
            if target["label_source"] == "direct":
                continue

            # Check if conditions are cold enough to propagate
            if (
                pd.notna(target["temp_min"])
                and target["temp_min"] < COLD_TEMP_THRESHOLD
                and pd.notna(target["humidity_mean"])
                and target["humidity_mean"] > HIGH_HUMIDITY_THRESHOLD
            ):
                weather.at[target_idx, "ice_label"] = 1
                weather.at[target_idx, "label_source"] = "propagated"

    return weather


def main(output_path: Path = OUTPUT_PATH) -> pd.DataFrame:
    reddit, weather = load_data()
    labeled = propagate_labels(reddit, weather)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    labeled.to_csv(output_path, index=False)

    direct = (labeled["label_source"] == "direct").sum()
    propagated = (labeled["label_source"] == "propagated").sum()
    total = len(labeled)

    print(f"Labeled dataset: {total} total days")
    print(f"  Direct ice reports: {direct}")
    print(f"  Propagated labels: {propagated}")
    print(f"  Negative days: {total - direct - propagated}")
    print(f"Wrote to {output_path}")

    return labeled


if __name__ == "__main__":
    main()
