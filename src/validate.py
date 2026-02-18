"""Validate the rule-based model against the labeled dataset.

Supports two modes:
  - Default: validate against the propagated labeled dataset
  - --manual: validate against manually labeled Reddit posts (gold standard)
"""

import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix

from src.model.rules import RiskLevel, predict

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
LABELED_PATH = DATA_DIR / "labeled_dataset.csv"
MANUAL_LABELS_PATH = DATA_DIR / "manual_labels.csv"
WEATHER_PATH = DATA_DIR / "weather_features.csv"


def run_validation(labeled_path: Path = LABELED_PATH) -> None:
    """Run rule-based model on propagated labeled data and print metrics."""
    df = pd.read_csv(labeled_path, parse_dates=["date"])

    feature_cols = ["temp_min", "humidity_mean", "dew_point_mean", "wind_mean", "precip_sum"]
    df = df.dropna(subset=feature_cols)

    y_true = []
    y_pred = []

    for _, row in df.iterrows():
        prediction = predict(
            temp=row["temp_min"],
            humidity=row["humidity_mean"],
            dew_point=row["dew_point_mean"],
            wind=row["wind_mean"],
            precip=row["precip_sum"],
        )

        y_true.append(row["ice_label"])
        y_pred.append(1 if prediction.risk_level != RiskLevel.SAFE else 0)

    if not y_true:
        print("No dates with complete weather features to evaluate.")
        print("Re-collect weather data: python3 -m src.weather.env_canada yvr")
        return

    _print_metrics(y_true, y_pred, "Propagated Labels")


def run_manual_validation(
    manual_path: Path = MANUAL_LABELS_PATH,
    weather_path: Path = WEATHER_PATH,
    include_concern: bool = False,
) -> None:
    """Run rule-based model on manually labeled dates and print metrics.

    Joins manual labels (per Reddit post) with weather data (per date).

    Args:
        include_concern: If True, treat 'concern' labels as positive (ice).
            If False (default), only 'ice' labels count as positive.
    """
    if not manual_path.exists():
        print(f"No manual labels file found at {manual_path}")
        print("Run: python3 -m src.labeler.manual")
        return
    manual = pd.read_csv(manual_path)
    if manual.empty:
        print("No labels yet. Run: python3 -m src.labeler.manual")
        return
    ice_reports = pd.read_csv(DATA_DIR / "reddit_ice_reports.csv")
    weather = pd.read_csv(weather_path, parse_dates=["date"])

    # Join manual labels with post dates
    labeled_posts = ice_reports.merge(manual, on="post_id", how="inner")
    labeled_posts["date"] = pd.to_datetime(labeled_posts["date"])

    positive_labels = {"ice", "concern"} if include_concern else {"ice"}
    mode_label = "ice + concern" if include_concern else "ice only"

    # Aggregate to date level
    date_labels = labeled_posts.groupby("date").agg(
        has_ice=("label", lambda x: bool(set(x.values) & positive_labels)),
        has_concern=("label", lambda x: "concern" in x.values and "ice" not in x.values),
        labels=("label", lambda x: ", ".join(sorted(set(x.values)))),
        n_posts=("label", "count"),
    ).reset_index()

    # Join with weather
    weather["date"] = pd.to_datetime(weather["date"]).dt.normalize()
    merged = date_labels.merge(weather, on="date", how="inner")

    feature_cols = ["temp_min", "humidity_mean", "dew_point_mean", "wind_mean", "precip_sum"]
    merged = merged.dropna(subset=feature_cols)

    if merged.empty:
        print("No dates with both manual labels and weather data.")
        return

    y_true = []
    y_pred = []
    details = []

    for _, row in merged.iterrows():
        prediction = predict(
            temp=row["temp_min"],
            humidity=row["humidity_mean"],
            dew_point=row["dew_point_mean"],
            wind=row["wind_mean"],
            precip=row["precip_sum"],
        )

        true_label = 1 if row["has_ice"] else 0
        pred_label = 1 if prediction.risk_level != RiskLevel.SAFE else 0
        y_true.append(true_label)
        y_pred.append(pred_label)

        if true_label != pred_label:
            details.append({
                "date": row["date"].strftime("%Y-%m-%d"),
                "true": row["labels"],
                "pred": prediction.risk_level.value,
                "temp": row["temp_min"],
                "humidity": row["humidity_mean"],
                "wind": row["wind_mean"],
                "reasoning": prediction.reasoning,
            })

    _print_metrics(y_true, y_pred, f"Manual Labels — {mode_label}")

    if details:
        print("\nMisclassified dates:")
        for d in details:
            direction = "FP" if "noise" in d["true"] or "concern" not in d["true"] and "ice" not in d["true"] else "FN"
            print(f"  {direction} {d['date']}: labels=[{d['true']}], pred={d['pred']}, "
                  f"temp={d['temp']:.1f}°C, hum={d['humidity']:.0f}%, wind={d['wind']:.0f}km/h")


def _print_metrics(y_true, y_pred, title):
    print(f"=== Black Ice Model Validation — {title} ===\n")
    print(f"Total dates evaluated: {len(y_true)}")
    print(f"Actual ice days: {sum(y_true)}")
    print(f"Predicted ice days: {sum(y_pred)}\n")

    print("Confusion Matrix:")
    cm = confusion_matrix(y_true, y_pred)
    print(f"  TN={cm[0][0]}  FP={cm[0][1]}")
    print(f"  FN={cm[1][0]}  TP={cm[1][1]}\n")

    print("Classification Report:")
    print(classification_report(
        y_true, y_pred,
        target_names=["No Ice", "Ice"],
        zero_division=0,
    ))


if __name__ == "__main__":
    if "--manual" in sys.argv:
        include_concern = "--with-concern" in sys.argv
        run_manual_validation(include_concern=include_concern)
    else:
        run_validation()
