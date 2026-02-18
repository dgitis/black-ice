# Black Ice Predictor - Revised Plan

## Core Shift: "Should I Ride Today?" over "Where Is the Ice?"

The initial plan focused heavily on micro-location prediction (shadows, bridges, specific GPS danger zones). This revision prioritizes a **binary/ternary go/no-go decision** for the morning commute. Locating specific danger zones is a future enhancement, not the MVP.

**Why:** Predicting *where* ice forms requires road surface temperature models, GIS shadow analysis, and knowledge of the user's route. Predicting *whether* ice is likely anywhere in the city requires only atmospheric data and a trained model. The first question a cyclist asks isn't "which corner is icy" — it's "is today a black ice day?"

---

## Phase 1: Data Collection & Labeling

### 1a. Scrape Social Media for Ground Truth Labels

Black ice is rare enough that we can't rely on personal experience for training data. Instead, scrape historical reports from cycling communities.

**Primary source: r/vancouvercycling**

This is the highest-value source. Vancouver cyclists post warnings here, especially:
- On the **first risky days** of a cold spell — "heads up, black ice on the seawall this morning"
- When there's an **unexpectedly slippery location** — conditions people didn't anticipate

Search for posts mentioning: ice, black ice, slippery, wipeout, crash + ice, frost, icy, glazed.

**Secondary sources (lower value):**
- **r/vancouver** — general subreddit, occasional ice mentions but less cycling-specific
- **X/Twitter:** #vancouvercycling, #yvrbike — may have reports but harder to search historically
- **Local news** (CTV, Daily Hive, Vancouver Sun) — only useful for confirming **Dangerous** days. News covers driver safety and major ice events. It will miss Caution-level days that matter to cyclists. Treat news reports as high-confidence positive labels for severe days only.

**Sources evaluated and excluded:**
- **BikeMaps.org** — focused on collisions and near-misses, not weather conditions
- **HUB Cycling** — advocacy organization, not a conditions reporting service

**Critical insight: First-day reporting bias.**

Cyclists tend to warn each other on the *first day* conditions become risky. If a cold spell lasts 5 days, day 1 gets the Reddit post but days 2-5 (which may be equally or more dangerous) often don't. This means:

- A Reddit post on day 1 is a positive label for that day
- **Days 2-N of the same cold spell should also be labeled as positive** if weather conditions remain similar or worsen
- Use weather data to identify the extent of the cold spell window around each reported day
- This "label propagation" step is essential — without it, we'd treat most dangerous days as negatives

**Goal:** Build a dataset of dates where black ice was reported or inferred in Metro Vancouver.

**Output:** A CSV of `(date, source, text_snippet, confidence, propagated)` where:
- `confidence` reflects how clearly the post describes black ice vs. general winter complaining
- `propagated` indicates whether this label was directly reported or inferred from an adjacent reported day with similar weather

### 1b. Collect Historical Weather Data for Those Dates

For each labeled date (and surrounding dates for negatives), pull historical weather from:

- **Environment Canada (MSC GeoMet):** Free, no API key. Temperature, relative humidity, precipitation, wind speed. Dew point derivable from temp + RH.
- **OpenWeatherMap History API:** Dew point directly available. Hourly granularity going back 47+ years.

**Key features to collect per date (hourly, focusing on overnight 10pm-8am window):**
- Air temperature (min, mean, at specific hours)
- Dew point temperature
- Relative humidity
- Precipitation (amount and type)
- Cloud cover (clouds act as insulation — clear skies = more radiative cooling)
- Wind speed (wind prevents frost formation)
- Temperature trend (dropping vs. rising overnight)
- Previous day's high temperature (warm day followed by cold night = condensation)

**Output:** Weather feature vectors joined to the social media labels.

### 1c. Garmin Data (Supplementary, Not Primary)

The Garmin Venu's internal temperature sensor mixes body heat with ambient — it's unreliable for air temperature without an external tempe sensor. However:

- GPS tracks from Garmin Connect can validate that the user actually rode on specific days (confirming exposure to conditions)
- If a tempe sensor is acquired later (~$30), it can provide ground-truth ambient temperature during rides
- FIT file data can be exported via the unofficial `python-garminconnect` library or the official Activity API

**Decision: Garmin is a nice-to-have validation source, not a training data source.**

---

## Phase 2: Model Development

### 2a. Start Simple: Rule-Based Baseline

Before ML, implement the known physics as a rule-based model:

```
BLACK_ICE_LIKELY if:
  - Air temperature < 4°C (road surface can be below air temp)
  - AND relative humidity > 75% OR (air temp < dew point + 2°C)
  - AND wind speed < 15 km/h (wind disrupts frost formation)
  - AND cloud cover < 50% (clear skies = radiative cooling)
  - AND no significant precipitation in last 6h (fresh snow/rain is different from black ice)
```

This baseline comes from the 2024 paper "Predicting nighttime black ice using atmospheric data" which achieved ~95% accuracy with atmospheric-only inputs.

### 2b. Train a Statistical Model

Using the labeled dataset from Phase 1:

- **Models to try:** Random Forest, Gradient Boosting (XGBoost), simple neural network
- **Features:** The weather vectors from Phase 1b
- **Labels:** Binary (ice reported / no ice reported)
- **Validation:** Leave-one-season-out cross-validation (train on all winters except one, test on the held-out winter)

**Key challenge:** Class imbalance. Black ice days are rare. Use:
- SMOTE or similar oversampling
- Cost-sensitive learning (false negatives are much worse than false positives — better to warn unnecessarily than miss a dangerous day)
- Precision-recall tradeoff tuned for high recall

### 2c. Calibrate to Three Levels

Map model output probability to user-facing risk levels:

| Probability | Level | Message |
|-------------|-------|---------|
| > 60% | **Dangerous** | "High risk of black ice. Consider alternatives." |
| 20-60% | **Caution** | "Conditions could produce ice on bridges and shaded areas. Ride carefully." |
| < 20% | **Safe** | "Low risk. Roads likely clear." |

Thresholds to be tuned based on model performance and user tolerance.

---

## Phase 3: App / Notification System (MVP)

### 3a. Backend Service

- Python service that runs nightly (e.g., 5:00 AM)
- Pulls forecast data from weather API for next 12 hours
- Runs model, produces risk level
- Stores prediction + reasoning

### 3b. Notification Delivery (Pick One for MVP)

| Option | Effort | Notes |
|--------|--------|-------|
| **Email** | Low | Simple, works everywhere |
| **Telegram bot** | Low | Free, push notifications, easy API |
| **SMS (Twilio)** | Medium | ~$0.01/msg, most reliable delivery |
| **Push notification (mobile app)** | High | Requires building an app — defer |

**Recommendation for MVP: Telegram bot or email.** Either can be built in a day.

### 3c. What the User Sees

```
🧊 BLACK ICE FORECAST — Tue Feb 17, 2026

Risk Level: ⚠️ CAUTION

Overnight low: -1°C at 5am
Dew point: -3°C
Wind: 5 km/h (light)
Cloud cover: 20% (clear skies overnight)

Bridges and shaded areas may have frost.
Consider winter tires or an alternate route.

—
This is a prediction, not a guarantee. Ride at your own discretion.
```

---

## Phase 4: Future Enhancements (Post-MVP)

These are explicitly deferred but documented:

1. **Route-specific danger zones** — overlay risk on the user's commute GPX. Requires GIS shadow/bridge analysis.
2. **Community reporting** — let users confirm or deny ice after their ride, creating a feedback loop for the model.
3. **Multi-city expansion** — the atmospheric model should generalize to any city with weather data.
4. **Garmin widget** — Connect IQ app showing today's risk level on the watch face.
5. **Integration with Strava/Komoot** — pre-ride risk check.

---

## Open Questions

1. **How far back can we get Reddit data?** Pushshift (Reddit archive) access has been restricted. May need to use Reddit's official API or find archived data. The depth of r/vancouvercycling history directly determines how many winters of training data we have.
2. **Is the social media signal strong enough after label propagation?** Direct posts may be sparse, but if each reported day implies a multi-day cold spell window, we could multiply our labeled days by 3-5x. Need to validate this assumption against weather data.
3. **How many positive examples do we need?** With a simple model and strong atmospheric features, even 30-50 confirmed ice days across multiple winters could work. A rule-based model needs zero training examples — the social media data becomes a validation set rather than a training set.
4. **Xweather Road Weather API** covers Southern Canada with road surface temperature data. At EUR 300/month it's expensive, but could provide ground truth for validation if we can get a trial period.

---

## Immediate Next Steps

1. **Set up the project** — Python repo, virtual environment, basic structure
2. **Build the Reddit/social media scraper** — collect historical ice reports for Vancouver
3. **Build the weather data collector** — pull Environment Canada + OpenWeatherMap historical data
4. **Join the datasets** — create labeled training set
5. **Implement the rule-based baseline** — get a working predictor with zero ML
6. **Evaluate** — how does the rule-based model perform against the scraped ground truth?
7. **Iterate** — if rules aren't enough, train an ML model

---

## Key Research References

- "Predicting nighttime black ice using atmospheric data for efficient winter road maintenance patrols" (2024) — DNN/RF model using only atmospheric inputs, ~95% accuracy
- "Frost-Induced Black Ice Prediction Using Atmospheric Data" (SIRWEC 2024)
- RoadSurf 1.1 (Finnish Meteorological Institute) — open-source road surface temperature model, MIT license, github.com/fmidev/RoadSurf
- "Development of black ice prediction model using GIS-based multi-sensor model validation" (NHESS, 2022)

## Data Source Summary

| Source | Cost | What It Provides | Limitation |
|--------|------|-------------------|------------|
| Environment Canada MSC | Free | Temp, RH, precip, wind for Vancouver | No dew point directly (derivable) |
| OpenWeatherMap One Call | Free tier (1000 calls/day) | Temp, dew point, cloud cover, wind, hourly | Historical requires paid plan |
| OpenWeatherMap History | Paid | 47+ years of hourly data | Cost TBD |
| Apple WeatherKit | Free (500k calls/mo) | Dew point, cloud cover by altitude | No historical beyond 10 days |
| Xweather Road Weather | EUR 300/mo | Road surface temp, ice state | Expensive, 30-day trial available |
| Reddit API | Free (rate limited) | Community ice reports (primary ground truth) | First-day bias — needs label propagation |
| Garmin Connect | Free | GPS tracks, optional temp | Internal sensor unreliable for ambient |
