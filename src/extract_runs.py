"""
extract_runs.py
----------------
Parses an Apple Health `export.xml` file and produces a clean, analysis-ready
table of running workouts, enriched with heart rate stats.

Why streaming (iterparse) instead of ET.parse()?
Apple Health exports can be 500MB+. Loading the whole thing into memory with
ET.parse() would be slow and memory-hungry. iterparse() reads the file
incrementally, and we call elem.clear() after we're done with each element
to free memory as we go.

Output: runs.db (SQLite) with a single 'runs' table, plus runs.csv for a
quick look in Excel.
"""

import sqlite3
import xml.etree.ElementTree as ET
from bisect import bisect_left, bisect_right
from datetime import datetime

SOURCE_XML = "data/raw/export.xml"
OUT_DB = "data/processed/runs.db"
OUT_CSV = "data/processed/runs.csv"

DATE_FMT = "%Y-%m-%d %H:%M:%S %z"


def parse_date(s):
    return datetime.strptime(s, DATE_FMT)


def extract_running_workouts(path):
    """First pass: pull out every running Workout element."""
    workouts = []
    for event, elem in ET.iterparse(path, events=("end",)):
        if elem.tag == "Workout" and elem.get("workoutActivityType") == "HKWorkoutActivityTypeRunning":
            distance_km = None
            calories_kcal = None
            for stat in elem.findall("WorkoutStatistics"):
                if stat.get("type") == "HKQuantityTypeIdentifierDistanceWalkingRunning":
                    distance_km = float(stat.get("sum"))
                elif stat.get("type") == "HKQuantityTypeIdentifierActiveEnergyBurned":
                    calories_kcal = float(stat.get("sum"))

            workouts.append({
                "start_date": parse_date(elem.get("startDate")),
                "end_date": parse_date(elem.get("endDate")),
                "duration_min": float(elem.get("duration")),
                "distance_km": distance_km,
                "calories_kcal": calories_kcal,
                "source_name": elem.get("sourceName"),
            })
        # Only clear Workout/Record-level elements to keep memory low;
        # clearing the root too early breaks iterparse.
        if elem.tag in ("Workout", "Record"):
            elem.clear()
    return workouts


def extract_heart_rate_series(path):
    """Second pass: pull out every HeartRate record as (timestamp, bpm)."""
    hr_points = []
    for event, elem in ET.iterparse(path, events=("end",)):
        if elem.tag == "Record" and elem.get("type") == "HKQuantityTypeIdentifierHeartRate":
            hr_points.append((parse_date(elem.get("startDate")), float(elem.get("value"))))
        if elem.tag == "Record":
            elem.clear()
    hr_points.sort(key=lambda p: p[0])
    return hr_points


def attach_heart_rate(workouts, hr_points):
    """For each workout, find HR readings that fall inside [start, end],
    compute avg/max for the summary row, AND keep the raw matched readings
    (timestamp + bpm) so they can be loaded into a separate samples table.
    Uses binary search (bisect) since hr_points is sorted, so this stays
    fast even with 150k+ readings."""
    hr_times = [p[0] for p in hr_points]
    for w in workouts:
        lo = bisect_left(hr_times, w["start_date"])
        hi = bisect_right(hr_times, w["end_date"])
        matched = hr_points[lo:hi]  # list of (timestamp, bpm) tuples
        values = [v for _, v in matched]
        w["avg_heart_rate"] = round(sum(values) / len(values), 1) if values else None
        w["max_heart_rate"] = max(values) if values else None
        w["hr_sample_count"] = len(values)
        w["hr_samples"] = matched  # kept for the heart_rate_samples table
    return workouts


def compute_pace(workouts):
    for w in workouts:
        if w["distance_km"] and w["distance_km"] > 0:
            w["pace_min_per_km"] = round(w["duration_min"] / w["distance_km"], 2)
        else:
            w["pace_min_per_km"] = None
    return workouts


def save_to_sqlite(workouts, db_path):
    """
    Two-table design:

    runs                 <- one row per completed run, with pre-computed
                             summary stats (avg/max HR, pace). Fast to query
                             for trend analysis ("show me pace over time").

    heart_rate_samples    <- one row per individual HR reading during a run,
                             linked back to runs via run_id (a foreign key).
                             Lets us reconstruct the actual HR curve for any
                             run later, not just its average.

    This is a classic one-to-many relationship: one run has many HR samples.
    Normalizing it this way avoids duplicating run-level data 150,000+ times
    (which is what would happen if every HR reading also carried the run's
    distance, pace, calories, etc. alongside it).
    """
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.execute("PRAGMA foreign_keys = ON")

    cur.execute("DROP TABLE IF EXISTS heart_rate_samples")
    cur.execute("DROP TABLE IF EXISTS runs")

    cur.execute("""
        CREATE TABLE runs (
            run_id INTEGER PRIMARY KEY AUTOINCREMENT,
            start_date TEXT,
            end_date TEXT,
            duration_min REAL,
            distance_km REAL,
            pace_min_per_km REAL,
            calories_kcal REAL,
            avg_heart_rate REAL,
            max_heart_rate REAL,
            hr_sample_count INTEGER,
            source_name TEXT
        )
    """)

    cur.execute("""
        CREATE TABLE heart_rate_samples (
            sample_id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id INTEGER NOT NULL,
            timestamp TEXT NOT NULL,
            bpm REAL NOT NULL,
            FOREIGN KEY (run_id) REFERENCES runs (run_id)
        )
    """)
    # Index on run_id: heart_rate_samples will have 100k+ rows, and every
    # "get me the HR curve for run X" query filters by run_id. Without this
    # index SQLite would scan the whole table every time.
    cur.execute("CREATE INDEX idx_hr_run_id ON heart_rate_samples (run_id)")

    for w in workouts:
        cur.execute("""
            INSERT INTO runs (start_date, end_date, duration_min, distance_km,
                               pace_min_per_km, calories_kcal, avg_heart_rate,
                               max_heart_rate, hr_sample_count, source_name)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            w["start_date"].isoformat(),
            w["end_date"].isoformat(),
            w["duration_min"],
            w["distance_km"],
            w["pace_min_per_km"],
            w["calories_kcal"],
            w["avg_heart_rate"],
            w["max_heart_rate"],
            w["hr_sample_count"],
            w["source_name"],
        ))
        run_id = cur.lastrowid

        cur.executemany("""
            INSERT INTO heart_rate_samples (run_id, timestamp, bpm)
            VALUES (?, ?, ?)
        """, [(run_id, ts.isoformat(), bpm) for ts, bpm in w["hr_samples"]])

    conn.commit()
    conn.close()


def save_to_csv(workouts, csv_path):
    import csv
    fieldnames = ["start_date", "end_date", "duration_min", "distance_km",
                  "pace_min_per_km", "calories_kcal", "avg_heart_rate",
                  "max_heart_rate", "hr_sample_count", "source_name"]
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for w in workouts:
            row = {k: w[k] for k in fieldnames}
            row["start_date"] = w["start_date"].isoformat()
            row["end_date"] = w["end_date"].isoformat()
            writer.writerow(row)


if __name__ == "__main__":
    print("Pass 1: extracting running workouts...")
    workouts = extract_running_workouts(SOURCE_XML)
    print(f"  found {len(workouts)} running workouts")

    print("Pass 2: extracting heart rate readings...")
    hr_points = extract_heart_rate_series(SOURCE_XML)
    print(f"  found {len(hr_points)} heart rate readings")

    print("Joining heart rate data to workouts...")
    workouts = attach_heart_rate(workouts, hr_points)

    print("Computing pace...")
    workouts = compute_pace(workouts)

    print(f"Saving to {OUT_DB} and {OUT_CSV}...")
    save_to_sqlite(workouts, OUT_DB)
    save_to_csv(workouts, OUT_CSV)

    print("Done.")
