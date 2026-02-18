"""Environment Canada historical weather data collector.

Pulls hourly data for a Vancouver weather station for winter months
and computes overnight features relevant to black ice prediction.
"""

import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
from env_canada import ECHistoricalRange

STATIONS = {
    "yvr": {"id": 51442, "name": "VANCOUVER INTL A"},
    "grandview": {"id": 688, "name": "VANCOUVER GRANDVIEW N"},
}

DEFAULT_STATION = "yvr"  # Grandview (688) has no hourly data via env-canada

OUTPUT_PATH = Path(__file__).resolve().parents[2] / "data" / "weather_features.csv"


def fetch_hourly_data(start_year: int, end_year: int, station: str = DEFAULT_STATION) -> pd.DataFrame:
    """Fetch hourly weather data for winter months (Nov-Mar) across multiple years."""
    station_id = STATIONS[station]["id"]
    station_name = STATIONS[station]["name"]
    print(f"Using station: {station_name} (ID {station_id})")

    all_dfs = []

    for year in range(start_year, end_year + 1):
        # Winter spans two calendar years: Nov-Dec of year, Jan-Mar of year+1
        # Fetch Nov-Dec
        print(f"Fetching Nov-Dec {year}...")
        nov_dec = ECHistoricalRange(
            station_id=station_id,
            timeframe="hourly",
            daterange=(datetime(year, 11, 1), datetime(year, 12, 31)),
        )
        nov_dec.get_data()
        if nov_dec.df is not None and not nov_dec.df.empty:
            all_dfs.append(nov_dec.df)

        # Fetch Jan-Mar of the following year
        next_year = year + 1
        if next_year <= end_year + 1:
            print(f"Fetching Jan-Mar {next_year}...")
            jan_mar = ECHistoricalRange(
                station_id=station_id,
                timeframe="hourly",
                daterange=(datetime(next_year, 1, 1), datetime(next_year, 3, 31)),
            )
            jan_mar.get_data()
            if jan_mar.df is not None and not jan_mar.df.empty:
                all_dfs.append(jan_mar.df)

    if not all_dfs:
        return pd.DataFrame()

    df = pd.concat(all_dfs, ignore_index=True)

    # Build a datetime column from separate Year/Month/Day/Time columns
    df["datetime"] = pd.to_datetime(
        df["Year"].astype(str) + "-" + df["Month"].astype(str) + "-" + df["Day"].astype(str)
        + " " + df["Time (LST)"].astype(str)
    )
    df = df.drop_duplicates(subset=["datetime"])
    return df


def compute_overnight_features(hourly_df: pd.DataFrame) -> pd.DataFrame:
    """Compute per-date features for the overnight window (10pm-8am).

    The overnight window for a given date is 10pm the night before through 8am.
    For example, the features for Jan 15 use data from Jan 14 22:00 to Jan 15 08:00.
    """
    df = hourly_df.copy()

    # datetime column already built in fetch_hourly_data
    df["hour"] = df["datetime"].dt.hour

    # Convert numeric columns
    for col in ["Temp (°C)", "Dew Point Temp (°C)", "Rel Hum (%)", "Wind Spd (km/h)", "Precip. Amount (mm)"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Assign each hour to its "overnight date":
    # Hours 0-8 belong to the current date, hours 22-23 belong to the next date
    df["overnight_date"] = df["datetime"].dt.date
    mask_evening = df["hour"] >= 22
    df.loc[mask_evening, "overnight_date"] = (df.loc[mask_evening, "datetime"] + pd.Timedelta(days=1)).dt.date

    # Filter to overnight hours only (22, 23, 0, 1, 2, 3, 4, 5, 6, 7, 8)
    overnight = df[df["hour"].isin([22, 23, 0, 1, 2, 3, 4, 5, 6, 7, 8])].copy()

    features = overnight.groupby("overnight_date").agg(
        temp_min=("Temp (°C)", "min"),
        temp_mean=("Temp (°C)", "mean"),
        humidity_mean=("Rel Hum (%)", "mean"),
        dew_point_mean=("Dew Point Temp (°C)", "mean"),
        wind_mean=("Wind Spd (km/h)", "mean"),
        precip_sum=("Precip. Amount (mm)", "sum"),
        hours_available=("Temp (°C)", "count"),
    ).reset_index()

    # Commute window features (5am-8am) — what conditions are like when people ride
    commute = df[df["hour"].isin([5, 6, 7, 8])].copy()
    commute_features = commute.groupby("overnight_date").agg(
        temp_5am_8am=("Temp (°C)", "mean"),
        humidity_5am_8am=("Rel Hum (%)", "mean"),
        wind_5am_8am=("Wind Spd (km/h)", "mean"),
        dew_point_5am_8am=("Dew Point Temp (°C)", "mean"),
    ).reset_index()

    features = features.merge(commute_features, on="overnight_date", how="left")

    features.rename(columns={"overnight_date": "date"}, inplace=True)
    features["date"] = pd.to_datetime(features["date"])

    # Compute dew point depression (how close temp is to dew point)
    features["dew_point_depression"] = features["temp_mean"] - features["dew_point_mean"]
    features["dew_depression_5am_8am"] = features["temp_5am_8am"] - features["dew_point_5am_8am"]

    return features


def collect(start_year: int = 2017, end_year: int = 2025, station: str = DEFAULT_STATION, output_path: Path = OUTPUT_PATH) -> pd.DataFrame:
    """Main collection pipeline: fetch hourly data and compute features."""
    hourly = fetch_hourly_data(start_year, end_year, station=station)
    if hourly.empty:
        print("No data fetched")
        return pd.DataFrame()

    features = compute_overnight_features(hourly)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    features.to_csv(output_path, index=False)
    print(f"Wrote {len(features)} rows to {output_path}")
    return features


def main():
    station = DEFAULT_STATION
    for arg in sys.argv[1:]:
        if arg in STATIONS:
            station = arg
        elif arg == "--list-stations":
            for key, info in STATIONS.items():
                default = " (default)" if key == DEFAULT_STATION else ""
                print(f"  {key}: {info['name']} (ID {info['id']}){default}")
            return

    print(f"Available stations: {', '.join(STATIONS.keys())} (use --list-stations)")
    collect(station=station)


if __name__ == "__main__":
    main()
