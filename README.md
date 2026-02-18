# Black Ice Predictor

A "should I ride today?" black ice prediction tool for Vancouver cyclists. Takes weather forecast data, runs it through a rule-based risk model, and emails a morning risk assessment (Safe / Caution / Dangerous).

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

### 1. Collect training data

Scrape Reddit for historical ice reports (do once — hits the API):
```bash
python3 -m src.scraper.reddit scrape
```

To re-run just the relevance filter on already-scraped data (fast, no network):
```bash
python3 -m src.scraper.reddit filter
```

Collect historical weather data from Environment Canada (takes a while):
```bash
python3 -m src.weather.env_canada
```

Build labeled dataset by propagating ice labels across cold spells:
```bash
python3 -m src.labeler.propagate
```

### 2. Validate model

Run the rule-based model against the labeled dataset:
```bash
python3 -m src.validate
```

### 3. Run prediction

Get today's prediction (requires SMTP env vars for email):
```bash
python3 -m src.main
```

### 4. Run tests

```bash
pytest
```

## Environment Variables (for email notifications)

| Variable | Description |
|----------|-------------|
| `SMTP_HOST` | SMTP server hostname |
| `SMTP_PORT` | SMTP port (default: 587) |
| `SMTP_USER` | SMTP username/email |
| `SMTP_PASS` | SMTP password or app password |
| `NOTIFY_EMAIL` | Email address to send predictions to |

## GCP Cloud Function Deployment

1. Install the gcloud CLI and authenticate
2. Deploy:
```bash
gcloud functions deploy predict-ice \
  --runtime python311 \
  --trigger-http \
  --entry-point predict_ice \
  --source . \
  --set-secrets 'SMTP_HOST=smtp-host:latest,SMTP_PORT=smtp-port:latest,SMTP_USER=smtp-user:latest,SMTP_PASS=smtp-pass:latest,NOTIFY_EMAIL=notify-email:latest'
```
3. Set up Cloud Scheduler to trigger at 5:00 AM PST daily:
```bash
gcloud scheduler jobs create http black-ice-daily \
  --schedule "0 5 * * *" \
  --time-zone "America/Vancouver" \
  --uri "FUNCTION_URL" \
  --http-method POST
```

## Findings

See [findings.md](findings.md) for detailed methodology, results, and limitations.

## Architecture

```
src/
├── scraper/reddit.py      # Arctic Shift API — historical Reddit ice reports
├── weather/
│   ├── env_canada.py      # Environment Canada historical hourly data
│   └── forecast.py        # Current conditions fetcher
├── labeler/propagate.py   # Label propagation across cold spells
├── model/rules.py         # Rule-based prediction (temp, humidity, dew point, wind, precip)
├── notify/email.py        # SMTP email notifications
├── validate.py            # Model validation against labeled data
└── main.py                # Entry point + Cloud Function handler
```
