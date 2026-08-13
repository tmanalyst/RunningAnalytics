# Running Analytics

A personal running data pipeline and analytics project, built to demonstrate
end-to-end data analyst skills: ETL from a real-world messy data source,
relational database design, exploratory data analysis, and (in progress)
an interactive dashboard with AI-assisted workout suggestions.

## Why this project

Built as a portfolio piece to demonstrate practical data analyst skills:
data extraction, database design, exploratory analysis, visualisation, and
applied AI — using my own running data as a real, non-trivial dataset.

## Data source

Running data is captured on a Huawei Band 8, synced to Apple Health, and
extracted via Apple's official "Export All Health Data" feature
(Health app → profile icon → Export All Health Data). The export is a large
XML file (`export.xml`) containing every Apple Health record, not just runs.

**Note:** raw exports and the generated database are excluded from this repo
via `.gitignore`, since they contain personal health data. To run this
project yourself, provide your own Apple Health export.

## Project structure

```
running-analytics/
├── data/
│   ├── raw/            # place your export.xml here (gitignored)
│   └── processed/      # runs.db / runs.csv are generated here (gitignored)
├── src/
│   ├── extract_runs.py # ETL: parses export.xml into a clean SQLite database
│   └── explore_runs.py # EDA: loads runs.db, prints stats, generates charts
├── outputs/
│   └── charts/         # generated PNG charts
├── requirements.txt
└── README.md
```

## Setup

```bash
# 1. Clone the repo
git clone https://github.com/<your-username>/running-analytics.git
cd running-analytics

# 2. Create a virtual environment (recommended)
python -m venv .venv
.venv\Scripts\activate      # Windows
# source .venv/bin/activate  # macOS/Linux

# 3. Install dependencies
pip install -r requirements.txt

# 4. Add your data
# Export from the iOS Health app (profile icon -> Export All Health Data),
# unzip, and place export.xml in data/raw/

# 5. Run the pipeline
python src/extract_runs.py
python src/explore_runs.py
```

## Database schema

Two tables in `data/processed/runs.db`:

- **runs** — one row per run, with duration, distance, pace, calories, and
  summary heart rate stats
- **heart_rate_samples** — one row per individual heart rate reading during
  a run, linked to `runs` via a `run_id` foreign key, enabling analysis of
  heart rate curves within individual runs, not just averages

## Tech stack

| Purpose | Tool |
|---|---|
| Data extraction | Python (`xml.etree.ElementTree`, streaming `iterparse`) |
| Database | SQLite |
| Analysis | pandas |
| Visualisation | matplotlib |
| Dashboard *(planned)* | Streamlit |
| Workout suggestions *(planned)* | scikit-learn |

## Roadmap

- [x] Data extraction (ETL from Apple Health XML export)
- [x] Relational database design (runs + heart_rate_samples)
- [x] Exploratory data analysis (pace, distance, and heart rate trends)
- [ ] Interactive dashboard (Streamlit)
- [ ] AI-assisted workout suggestions (scikit-learn)
- [ ] Deployment

## Sample output

![Pace over time](outputs/charts/pace_over_time.png)
