"""Grid search for optimal rule-based model thresholds.

Sweeps over temperature, humidity, dew point depression, and wind thresholds
to find the combination that maximizes F1 score while maintaining high recall.
"""

import sys
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
MANUAL_LABELS_PATH = DATA_DIR / "manual_labels.csv"
WEATHER_PATH = DATA_DIR / "weather_features.csv"
FILTERED_PATH = DATA_DIR / "reddit_ice_reports.csv"


@dataclass
class Thresholds:
    temp_min_max: float       # overnight low must be <= this
    temp_commute_max: float   # 5-8am temp must be <= this
    humidity_min: float       # humidity must be >= this
    dew_depression_max: float # dew point depression must be <= this
    wind_max: float           # wind must be <= this


def predict_with_thresholds(row: pd.Series, t: Thresholds) -> int:
    """Binary prediction: 1 = ice likely, 0 = safe."""
    # Both temperature checks must pass
    if row["temp_min"] > t.temp_min_max:
        return 0
    if pd.notna(row.get("temp_5am_8am")) and row["temp_5am_8am"] > t.temp_commute_max:
        return 0
    # Require moisture: either high humidity OR small dew point depression
    moisture = (row["humidity_mean"] >= t.humidity_min) or (row["dew_point_depression"] <= t.dew_depression_max)
    if not moisture:
        return 0
    if row["wind_mean"] > t.wind_max:
        return 0
    return 1


def load_manual_dataset(
    include_concern: bool = False,
) -> pd.DataFrame:
    """Load manually labeled dates joined with weather features."""
    manual = pd.read_csv(MANUAL_LABELS_PATH)
    posts = pd.read_csv(FILTERED_PATH)
    weather = pd.read_csv(WEATHER_PATH, parse_dates=["date"])

    labeled = posts.merge(manual, on="post_id")
    labeled["date"] = pd.to_datetime(labeled["date"]).dt.normalize()

    positive_labels = {"ice", "concern"} if include_concern else {"ice"}

    date_labels = labeled.groupby("date").agg(
        has_ice=("label", lambda x: bool(set(x.values) & positive_labels)),
    ).reset_index()

    weather["date"] = pd.to_datetime(weather["date"]).dt.normalize()
    merged = date_labels.merge(weather, on="date", how="inner")

    feature_cols = ["temp_min", "humidity_mean", "dew_point_depression", "wind_mean"]
    merged = merged.dropna(subset=feature_cols)

    return merged


def grid_search(
    include_concern: bool = False,
    min_recall: float = 0.90,
) -> None:
    """Run grid search over threshold combinations."""
    df = load_manual_dataset(include_concern=include_concern)

    if df.empty:
        print("No data available for tuning.")
        return

    y_true = df["has_ice"].astype(int).values
    n_positive = y_true.sum()
    n_total = len(y_true)
    mode = "ice + concern" if include_concern else "ice only"

    print(f"=== Grid Search — {mode} ===")
    print(f"Dataset: {n_total} dates, {n_positive} positive\n")

    # Parameter grid — fine-grained around the sweet spots found in coarse search
    temp_min_values = [-1.0, -0.5, 0.0, 0.2, 0.5, 0.8, 1.0, 1.2, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0]
    temp_commute_values = [0.0, 0.5, 1.0, 1.2, 1.5, 1.8, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 10.0]
    humidity_values = [65.0, 75.0, 85.0]  # coarse — not a strong signal in Vancouver
    dew_depression_values = [3.0, 6.0]    # coarse — same reason
    wind_values = [15.0, 30.0, 50.0]      # coarse — same reason

    total_combos = len(temp_min_values) * len(temp_commute_values) * len(humidity_values) * len(dew_depression_values) * len(wind_values)
    print(f"Searching {total_combos} combinations...\n")

    best_f1 = 0
    best_result = None
    all_results = []

    for temp_min, temp_commute, hum, dew, wind in product(temp_min_values, temp_commute_values, humidity_values, dew_depression_values, wind_values):
        t = Thresholds(temp_min_max=temp_min, temp_commute_max=temp_commute, humidity_min=hum, dew_depression_max=dew, wind_max=wind)
        y_pred = df.apply(lambda row: predict_with_thresholds(row, t), axis=1).values

        if y_pred.sum() == 0:
            continue

        recall = recall_score(y_true, y_pred, zero_division=0)
        if recall < min_recall:
            continue

        precision = precision_score(y_true, y_pred, zero_division=0)
        f1 = f1_score(y_true, y_pred, zero_division=0)

        result = {
            "temp_min_max": temp_min,
            "temp_commute_max": temp_commute,
            "humidity_min": hum,
            "dew_depression_max": dew,
            "wind_max": wind,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "predicted": int(y_pred.sum()),
        }
        all_results.append(result)

        if f1 > best_f1:
            best_f1 = f1
            best_result = result

    if not all_results:
        print(f"No combination achieved recall >= {min_recall:.0%}")
        print("Try lowering --min-recall")
        return

    # Sort by F1 and show top 10
    all_results.sort(key=lambda r: r["f1"], reverse=True)

    print(f"Found {len(all_results)} combinations with recall >= {min_recall:.0%}")
    print(f"\nTop 10 by F1 score:")
    print(f"{'t_min':>5} {'t_com':>5} {'hum':>5} {'dew':>5} {'wind':>5} | {'prec':>5} {'rec':>5} {'f1':>5} {'pred':>5}")
    print("-" * 65)
    for r in all_results[:10]:
        print(f"{r['temp_min_max']:>5.1f} {r['temp_commute_max']:>5.1f} {r['humidity_min']:>5.0f} {r['dew_depression_max']:>5.1f} {r['wind_max']:>5.0f} | "
              f"{r['precision']:>5.2f} {r['recall']:>5.2f} {r['f1']:>5.2f} {r['predicted']:>5}")

    print(f"\n=== Best thresholds (F1={best_f1:.3f}) ===")
    print(f"  temp_min_max:       {best_result['temp_min_max']}°C (overnight low)")
    print(f"  temp_commute_max:   {best_result['temp_commute_max']}°C (5-8am)")
    print(f"  humidity_min:       {best_result['humidity_min']}%")
    print(f"  dew_depression_max: {best_result['dew_depression_max']}°C")
    print(f"  wind_max:           {best_result['wind_max']} km/h")
    print(f"  Precision: {best_result['precision']:.2f}")
    print(f"  Recall:    {best_result['recall']:.2f}")
    print(f"  Predicted: {best_result['predicted']}/{n_total}")

    # Show what the current model does for comparison
    from src.model.rules import RiskLevel, predict as current_predict
    y_current = []
    for _, row in df.iterrows():
        p = current_predict(
            temp=row["temp_min"],
            humidity=row["humidity_mean"],
            dew_point=row["dew_point_mean"],
            wind=row["wind_mean"],
            precip=row["precip_sum"],
        )
        y_current.append(1 if p.risk_level != RiskLevel.SAFE else 0)

    current_f1 = f1_score(y_true, y_current, zero_division=0)
    current_prec = precision_score(y_true, y_current, zero_division=0)
    current_rec = recall_score(y_true, y_current, zero_division=0)
    print(f"\n=== Current model for comparison ===")
    print(f"  Precision: {current_prec:.2f}")
    print(f"  Recall:    {current_rec:.2f}")
    print(f"  F1:        {current_f1:.2f}")
    print(f"  Predicted: {sum(y_current)}/{n_total}")


def main():
    include_concern = "--with-concern" in sys.argv

    min_recall = 0.90
    for arg in sys.argv:
        if arg.startswith("--min-recall="):
            min_recall = float(arg.split("=")[1])

    grid_search(include_concern=include_concern, min_recall=min_recall)


if __name__ == "__main__":
    main()
