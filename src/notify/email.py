"""Email notification sender for black ice predictions."""

import os
import smtplib
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from datetime import datetime

from src.model.rules import Prediction, RiskLevel

RISK_EMOJI = {
    RiskLevel.SAFE: "✅",
    RiskLevel.CAUTION: "⚠️",
    RiskLevel.DANGEROUS: "🧊",
}


def format_message(prediction: Prediction, conditions: dict) -> str:
    """Format the prediction into a human-readable email body."""
    emoji = RISK_EMOJI[prediction.risk_level]
    date_str = datetime.now().strftime("%a %b %d, %Y")

    lines = [
        f"BLACK ICE FORECAST — {date_str}",
        "",
        f"Risk Level: {emoji} {prediction.risk_level.value}",
        "",
    ]

    if conditions.get("temp") is not None:
        lines.append(f"Temperature: {conditions['temp']:.1f}°C")
    if conditions.get("humidity") is not None:
        lines.append(f"Humidity: {conditions['humidity']:.0f}%")
    if conditions.get("dew_point") is not None:
        lines.append(f"Dew point: {conditions['dew_point']:.1f}°C")
    if conditions.get("wind") is not None:
        lines.append(f"Wind: {conditions['wind']:.0f} km/h")

    lines.extend([
        "",
        prediction.reasoning,
        "",
        "—",
        "This is a prediction, not a guarantee. Ride at your own discretion.",
    ])

    return "\n".join(lines)


def send_email(prediction: Prediction, conditions: dict) -> None:
    """Send prediction email using SMTP credentials from environment variables."""
    smtp_host = os.environ["SMTP_HOST"]
    smtp_port = int(os.environ.get("SMTP_PORT", "587"))
    smtp_user = os.environ["SMTP_USER"]
    smtp_pass = os.environ["SMTP_PASS"]
    notify_email = os.environ["NOTIFY_EMAIL"]

    body = format_message(prediction, conditions)

    msg = MIMEMultipart()
    msg["From"] = smtp_user
    msg["To"] = notify_email
    msg["Subject"] = f"Black Ice Forecast: {prediction.risk_level.value}"
    msg.attach(MIMEText(body, "plain"))

    with smtplib.SMTP(smtp_host, smtp_port) as server:
        server.starttls()
        server.login(smtp_user, smtp_pass)
        server.sendmail(smtp_user, notify_email, msg.as_string())

    print(f"Email sent to {notify_email}")
