"""Rule-based black ice prediction engine.

Thresholds tuned via grid search against manually labeled Reddit ice reports
from r/vancouvercycling and r/vancouver (2015-2026), validated against
Environment Canada hourly weather data from YVR.

Key finding: in Vancouver's maritime climate, temperature is the dominant
predictor. If the overnight low drops below ~1°C and stays cold through
the morning commute, black ice is likely. Humidity and wind have minimal
discriminating power because Vancouver is almost always humid enough in
winter for ice to form when temperatures allow it.

Two threshold tiers derived from grid search:
  DANGEROUS: overnight low ≤ 1.0°C AND commute temp ≤ 1.5°C
             (79% precision, 94% recall against confirmed ice reports)
  CAUTION:   overnight low ≤ 2.5°C
             (92% precision, 92% recall when including "conditions concern" posts)
"""

from dataclasses import dataclass
from enum import Enum


class RiskLevel(Enum):
    SAFE = "SAFE"
    CAUTION = "CAUTION"
    DANGEROUS = "DANGEROUS"


@dataclass
class Prediction:
    risk_level: RiskLevel
    probability: float
    reasoning: str


def predict(
    temp: float,
    humidity: float,
    dew_point: float,
    wind: float,
    precip: float,
    temp_commute: float | None = None,
) -> Prediction:
    """Predict black ice risk from atmospheric conditions.

    Args:
        temp: Overnight low temperature in °C
        humidity: Relative humidity in %
        dew_point: Dew point temperature in °C
        wind: Wind speed in km/h
        precip: Precipitation amount in mm (last 6-12h)
        temp_commute: Morning commute temperature (5-8am) in °C, if available
    """
    reasons = []

    # Use commute temp if available, otherwise fall back to overnight low
    commute = temp_commute if temp_commute is not None else temp

    # Primary gate: temperature
    if temp > 2.5:
        return Prediction(
            risk_level=RiskLevel.SAFE,
            probability=0.05,
            reasoning=f"Overnight low is {temp:.1f}°C — too warm for black ice.",
        )

    # DANGEROUS: overnight ≤ 1.0°C and still cold at commute time
    if temp <= 1.0 and commute <= 1.5:
        reasons.append(f"Overnight low {temp:.1f}°C")
        if temp_commute is not None:
            reasons.append(f"still {commute:.1f}°C at commute time")
        else:
            reasons.append("likely still below freezing at commute time")

        # Modifiers that increase/decrease confidence
        if precip > 5:
            reasons.append(f"but {precip:.1f} mm precipitation — roads may be wet/snowy rather than icy")
            return Prediction(
                risk_level=RiskLevel.CAUTION,
                probability=0.4,
                reasoning=". ".join(reasons) + ".",
            )

        if wind > 25:
            reasons.append(f"wind at {wind:.0f} km/h may disrupt frost formation")

        dew_depression = temp - dew_point
        if humidity > 80 or dew_depression < 2:
            reasons.append(f"humidity {humidity:.0f}% (moisture available for ice)")
        elif humidity < 60:
            reasons.append(f"humidity only {humidity:.0f}% (drier than typical ice conditions)")
            return Prediction(
                risk_level=RiskLevel.CAUTION,
                probability=0.4,
                reasoning=". ".join(reasons) + ".",
            )

        return Prediction(
            risk_level=RiskLevel.DANGEROUS,
            probability=0.8,
            reasoning=". ".join(reasons) + ".",
        )

    # CAUTION: overnight ≤ 2.5°C but doesn't meet DANGEROUS criteria
    reasons.append(f"Overnight low {temp:.1f}°C")
    if temp_commute is not None:
        reasons.append(f"{commute:.1f}°C at commute time")

    if precip > 5:
        reasons.append(f"{precip:.1f} mm precipitation — roads likely wet, not icy")
        return Prediction(
            risk_level=RiskLevel.SAFE,
            probability=0.1,
            reasoning=". ".join(reasons) + ".",
        )

    if commute > 2.5:
        reasons.append("warming up by morning — ice less likely to persist")
        return Prediction(
            risk_level=RiskLevel.CAUTION,
            probability=0.2,
            reasoning=". ".join(reasons) + ".",
        )

    reasons.append("conditions could produce ice on bridges and shaded areas")
    return Prediction(
        risk_level=RiskLevel.CAUTION,
        probability=0.4,
        reasoning=". ".join(reasons) + ".",
    )
