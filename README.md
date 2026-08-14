# Workout Analytics

A personal workout data pipeline and analytics dashboard, built to demonstrate
end-to-end data analyst skills: ETL from a real-world messy data source,
relational database design, exploratory data analysis, an interactive
dashboard, and an applied machine learning feature grounded in sports
science.

## Why this project

Built as a portfolio piece to demonstrate practical data analyst skills:
data extraction, database design, exploratory analysis, visualisation, and
applied AI — using my own workout data (running and cycling) as a real,
non-trivial dataset with genuine messiness (missing sensors, activity gaps,
an actual injury) rather than a clean textbook example.

## Data source

Workout data is captured on a Huawei Band 8, synced to Apple Health, and
extracted via Apple's official "Export All Health Data" feature
(Health app → profile icon → Export All Health Data). The export is a large
XML file (`export.xml`) containing every Apple Health record, not just
workouts.

**Note:** raw exports and the generated database are excluded from this repo
via `.gitignore`, since they contain personal health data. To run this
project yourself, provide your own Apple Health export.

## Project structure

```
running-analytics/
├── data/
│   ├── raw/                 # place your export.xml here (gitignored)
│   └── processed/           # runs.db / workouts.csv are generated here (gitignored)
├── src/
│   ├── extract_workouts.py  # ETL: parses export.xml into a clean SQLite database
│   ├── explore_runs.py      # EDA: loads runs.db, prints stats, generates static charts
│   ├── training_load.py     # Feature engineering: daily training load, ACWR
│   └── suggest_workout.py   # AI suggestion: ACWR rule engine + ML pace model
├── outputs/
│   └── charts/               # generated PNG charts
├── app.py                    # Streamlit dashboard (main entry point)
├── requirements.txt
└── README.md
```

## Setup

```bash
# 1. Clone the repo
git clone https://github.com/<your-username>/RunningAnalytics.git
cd RunningAnalytics

# 2. Create a virtual environment (recommended)
python -m venv .venv
.venv\Scripts\activate      # Windows
# source .venv/bin/activate  # macOS/Linux

# 3. Install dependencies
python -m pip install -r requirements.txt

# 4. Add your data
# Export from the iOS Health app (profile icon -> Export All Health Data),
# unzip, and place export.xml in data/raw/

# 5. Build the database
python src/extract_workouts.py

# 6. Launch the dashboard
python -m streamlit run app.py
```

(`python -m pip` / `python -m streamlit` are used throughout rather than bare
`pip`/`streamlit`, since those commands aren't always on PATH depending on
how Python was installed — running them as Python modules sidesteps that.)

## Database schema

Two tables in `data/processed/runs.db`:

- **workouts** — one row per workout (running or cycling), with duration,
  distance, pace (running) / speed (cycling), calories, and summary heart
  rate stats. A `workout_type` column distinguishes activities, so adding a
  new activity type in future is a one-line change in the ETL script rather
  than a schema redesign.
- **heart_rate_samples** — one row per individual heart rate reading during
  a workout, linked to `workouts` via a `workout_id` foreign key, enabling
  analysis of heart rate curves within individual workouts, not just
  averages.

## AI-suggested workouts

The dashboard includes a "Suggested Next Workout" feature combining two
distinct techniques — deliberately kept distinct rather than blurred
together, since they're doing different jobs:

**1. A rule-based training load model.** Computes a daily training load
score (duration × average heart rate, a proxy for the sports-science
standard "session-RPE load") and rolls it into the **Acute:Chronic Workload
Ratio (ACWR)** — a real metric used in strength & conditioning to flag
injury risk (Gabbett, *"The training-injury prevention paradox"*, Br J
Sports Med, 2016). I validated this against my own data: the ACWR crossed
into the published "high risk" band (>1.5) on the two days immediately
before an actual running injury in June 2026 — a genuine, if small-sample,
validation.

The ACWR calculation uses an **exponentially weighted moving average**
rather than a flat rolling average, after testing revealed the flat version
got badly distorted by an atypical multi-day cycling trip sitting in the
28-day window. EWMA lets that kind of spike fade out of the baseline
gradually instead of skewing it at full weight for a full 4 weeks.

**2. A machine learning pace prediction model.** A scikit-learn linear
regression, trained on my own historical runs, predicting personal pace at
a given target heart rate — turning the rule engine's "train easy today"
into a concrete, personalized number rather than generic advice.

**Honest limitations (documented, not hidden):**
- The pace model's cross-validated R² is a modest ~0.10 — heart rate alone
  explains some but not most of the variation in pace, which makes sense
  given weather, terrain, and fatigue aren't captured in the data.
- In the first 1–6 days after a training gap, the model can't yet
  distinguish "resting due to injury" from "a deliberately light week" —
  a 7-day+ gap triggers an explicit override to recommend easing back in,
  but shorter gaps are a known blind spot.
- The EWMA fix reduces but doesn't eliminate distortion from atypical
  training blocks (e.g. a multi-day cycling tour) — the baseline still
  takes time to fully normalize afterward.

## Tech stack

| Purpose | Tool |
|---|---|
| Data extraction | Python (`xml.etree.ElementTree`, streaming `iterparse`) |
| Database | SQLite |
| Analysis | pandas |
| Static visualisation | matplotlib |
| Dashboard | Streamlit |
| Interactive visualisation | Plotly |
| Training load model | ACWR (sports science), pandas EWMA |
| Workout suggestion ML | scikit-learn (linear regression, cross-validation) |

## Roadmap

- [x] Data extraction (ETL from Apple Health XML export)
- [x] Relational database design (workouts + heart_rate_samples)
- [x] Exploratory data analysis (pace, distance, and heart rate trends)
- [x] Interactive dashboard (Streamlit + Plotly, with activity/date/HR/day filters)
- [x] Cycling support (generalized workout schema)
- [x] AI-assisted workout suggestions (ACWR rule engine + scikit-learn pace model)
- [ ] Deployment (Streamlit Community Cloud)

## Sample output

![Pace over time](outputs/charts/pace_over_time.png)
