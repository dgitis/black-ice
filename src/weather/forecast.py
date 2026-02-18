"""Current forecast fetcher using Environment Canada.

Pulls tonight's forecast conditions for Vancouver to feed into the
prediction model.
"""

import asyncio

from env_canada import ECWeather

# Vancouver forecast station
VANCOUVER_STATION = "BC/s0000141"


def _parse_condition_value(conditions: dict, key: str) -> float | None:
    """Extract a numeric value from ECWeather conditions dict."""
    entry = conditions.get(key)
    if entry is None:
        return None
    # ECWeather conditions are dicts with 'value' key
    val = entry if not isinstance(entry, dict) else entry.get("value")
    if val is None or val == "":
        return None
    try:
        return float(val)
    except (ValueError, TypeError):
        return None


def fetch_current_conditions() -> dict:
    """Fetch current weather conditions for Vancouver.

    Returns a dict with keys matching the model's expected inputs:
        temp, humidity, dew_point, wind, precip
    """
    ec = ECWeather(station_id=VANCOUVER_STATION)
    asyncio.run(ec.update())

    conditions = ec.conditions

    temp = _parse_condition_value(conditions, "temperature")
    humidity = _parse_condition_value(conditions, "humidity")
    dew_point = _parse_condition_value(conditions, "dewpoint")
    wind = _parse_condition_value(conditions, "wind_speed")

    # Precip not always in current conditions — default to 0
    precip = _parse_condition_value(conditions, "precip_yesterday") or 0.0

    # Calculate dew point from temp and humidity if not directly available
    if dew_point is None and temp is not None and humidity is not None:
        dew_point = temp - ((100 - humidity) / 5)

    return {
        "temp": temp,
        "humidity": humidity,
        "dew_point": dew_point,
        "wind": wind,
        "precip": precip,
        "raw_conditions": {k: v for k, v in conditions.items()},
    }


def fetch_overnight_forecast() -> dict:
    """Fetch overnight forecast — uses current conditions as best available.

    Returns the same dict format as fetch_current_conditions().
    """
    # ECWeather provides current conditions and daily/hourly forecasts.
    # For the overnight prediction, current conditions are the most relevant
    # since we run at 5am when overnight conditions are still in effect.
    return fetch_current_conditions()


if __name__ == "__main__":
    conditions = fetch_current_conditions()
    for key, value in conditions.items():
        if key != "raw_conditions":
            print(f"{key}: {value}")
