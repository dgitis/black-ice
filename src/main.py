"""Main entry point — fetch forecast, run prediction, send notification."""

import json
import logging
from datetime import datetime
from pathlib import Path

from src.model.rules import RiskLevel, predict
from src.notify.email import send_email
from src.weather.forecast import fetch_overnight_forecast

LOG_PATH = Path(__file__).resolve().parents[1] / "data" / "predictions.log"

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)


def run() -> None:
    """Fetch forecast, predict, notify, and log."""
    log.info("Fetching overnight forecast...")
    conditions = fetch_overnight_forecast()

    if conditions["temp"] is None:
        log.error("Could not fetch temperature — aborting")
        return

    log.info(
        "Conditions: temp=%.1f humidity=%s dew_point=%s wind=%s precip=%s",
        conditions["temp"],
        conditions.get("humidity"),
        conditions.get("dew_point"),
        conditions.get("wind"),
        conditions.get("precip"),
    )

    prediction = predict(
        temp=conditions["temp"],
        humidity=conditions.get("humidity") or 50.0,
        dew_point=conditions.get("dew_point") or conditions["temp"] - 10,
        wind=conditions.get("wind") or 10.0,
        precip=conditions.get("precip") or 0.0,
    )

    log.info("Prediction: %s (p=%.2f)", prediction.risk_level.value, prediction.probability)
    log.info("Reasoning: %s", prediction.reasoning)

    # Log prediction for future analysis
    log_entry = {
        "timestamp": datetime.now().isoformat(),
        "conditions": {k: v for k, v in conditions.items() if k != "raw_conditions"},
        "risk_level": prediction.risk_level.value,
        "probability": prediction.probability,
        "reasoning": prediction.reasoning,
    }
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG_PATH, "a") as f:
        f.write(json.dumps(log_entry) + "\n")

    # Send email only if risk >= CAUTION
    if prediction.risk_level != RiskLevel.SAFE:
        try:
            send_email(prediction, conditions)
            log.info("Notification sent")
        except Exception:
            log.exception("Failed to send email")
    else:
        log.info("Risk is SAFE — no notification sent")


# Cloud Function entry point
def predict_ice(request=None):
    """GCP Cloud Function entry point."""
    run()
    return "OK"


if __name__ == "__main__":
    run()
