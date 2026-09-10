"""
extract_workouts.py
---------------------
Parses an Apple Health `export.xml` file and produces a clean, analysis-ready
table of workouts (running AND cycling), enriched with heart rate stats.

This replaces extract_runs.py. The schema is now generalised: a single
'workouts' table holds any activity type, distinguished by 'workout_type'.

Why generalise now? The original schema only handled running. Once cycling
data appeared in the export, duplicating the whole pipeline for a second
activity would have meant maintaining two near-identical schemas. Adding a
workout_type column and widening the extraction filter keeps one pipeline
that scales to any future activity type (swimming, walking, etc.) with a
one-line change.
"""

import sqlite3
import xml.etree.ElementTree as ET
from bisect import bisect_left, bisect_right
from datetime import datetime

SOURCE_XML = "data/raw/export.xml"
OUT_DB = "data/processed/runs.db"
OUT_CSV = "data/processed/workouts.csv"

DATE_FMT = "%Y-%m-%d %H:%M:%S %z"

# Which Apple Health activity types to pull out, and the friendly label
# we'll store for each. Add more entries here (e.g. swimming) to extend.
ACTIVITY_TYPES = {
    "HKWorkoutActivityTypeRunning": "Running",
    "HKWorkoutActivityTypeCycling": "Cycling",
}


def parse_date(s):
    return datetime.strptime(s, DATE_FMT)


def extract_workouts(path):
    """First pass: pull out every Workout element matching ACTIVITY_TYPES."""
    workouts = []
    for event, elem in ET.iterparse(path, events=("end",)):
        if elem.tag == "Workout" and elem.get("workoutActivityType") in ACTIVITY_TYPES:
            distance_km = None
            calories_kcal = None
            for stat in elem.findall("WorkoutStatistics"):
                if stat.get("type") in (
                    "HKQuantityTypeIdentifierDistanceWalkingRunning",
                    "HKQuantityTypeIdentifierDistanceCycling",
                ):
                    distance_km = float(stat.get("sum"))
                elif stat.get("type") == "HKQuantityTypeIdentifierActiveEnergyBurned":
                    calories_kcal = float(stat.get("sum"))

            workouts.append({
                "workout_type": ACTIVITY_TYPES[elem.get("workoutActivityType")],
                "start_date": parse_date(elem.get("startDate")),
                "end_date": parse_date(elem.get("endDate")),
                "duration_min": float(elem.get("duration")),
                "distance_km": distance_km,
                "calories_kcal": calories_kcal,
                "source_name": elem.get("sourceName"),
            })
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
    """Binary-search join: attach HR readings that fall inside each workout's
    [start, end] window, and keep the raw matched readings for the
    heart_rate_samples table."""
    hr_times = [p[0] for p in hr_points]
    for w in workouts:
        lo = bisect_left(hr_times, w["start_date"])
        hi = bisect_right(hr_times, w["end_date"])
        matched = hr_points[lo:hi]
        values = [v for _, v in matched]
        w["avg_heart_rate"] = round(sum(values) / len(values), 1) if values else None
        w["max_heart_rate"] = max(values) if values else None
        w["hr_sample_count"] = len(values)
        w["hr_samples"] = matched
    return workouts


def compute_pace_and_speed(workouts):
    """Compute both pace (min/km, the running convention) and speed (km/h,
    the cycling convention) for every workout, regardless of type. Storing
    both means the dashboard can just pick whichever is relevant to display
    rather than the ETL step needing to know about display concerns."""
    for w in workouts:
        if w["distance_km"] and w["distance_km"] > 0:
            w["pace_min_per_km"] = round(w["duration_min"] / w["distance_km"], 2)
            w["speed_kmh"] = round(w["distance_km"] / (w["duration_min"] / 60), 2)
        else:
            w["pace_min_per_km"] = None
            w["speed_kmh"] = None
    return workouts


def save_to_sqlite(workouts, db_path):
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.execute("PRAGMA foreign_keys = ON")

    cur.execute("DROP TABLE IF EXISTS heart_rate_samples")
    cur.execute("DROP TABLE IF EXISTS workouts")
    cur.execute("DROP TABLE IF EXISTS runs")  # old table name, cleaned up if present

    cur.execute("""
        CREATE TABLE workouts (
            workout_id INTEGER PRIMARY KEY AUTOINCREMENT,
            workout_type TEXT,
            start_date TEXT,
            end_date TEXT,
            duration_min REAL,
            distance_km REAL,
            pace_min_per_km REAL,
            speed_kmh REAL,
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
            workout_id INTEGER NOT NULL,
            timestamp TEXT NOT NULL,
            bpm REAL NOT NULL,
            FOREIGN KEY (workout_id) REFERENCES workouts (workout_id)
        )
    """)
    cur.execute("CREATE INDEX idx_hr_workout_id ON heart_rate_samples (workout_id)")

    for w in workouts:
        cur.execute("""
            INSERT INTO workouts (workout_type, start_date, end_date, duration_min,
                                   distance_km, pace_min_per_km, speed_kmh, calories_kcal,
                                   avg_heart_rate, max_heart_rate, hr_sample_count, source_name)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            w["workout_type"],
            w["start_date"].isoformat(),
            w["end_date"].isoformat(),
            w["duration_min"],
            w["distance_km"],
            w["pace_min_per_km"],
            w["speed_kmh"],
            w["calories_kcal"],
            w["avg_heart_rate"],
            w["max_heart_rate"],
            w["hr_sample_count"],
            w["source_name"],
        ))
        workout_id = cur.lastrowid

        cur.executemany("""
            INSERT INTO heart_rate_samples (workout_id, timestamp, bpm)
            VALUES (?, ?, ?)
        """, [(workout_id, ts.isoformat(), bpm) for ts, bpm in w["hr_samples"]])

    conn.commit()
    conn.close()


def save_to_csv(workouts, csv_path):
    import csv
    fieldnames = ["workout_type", "start_date", "end_date", "duration_min", "distance_km",
                  "pace_min_per_km", "speed_kmh", "calories_kcal", "avg_heart_rate",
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
    print("Pass 1: extracting workouts (running + cycling)...")
    workouts = extract_workouts(SOURCE_XML)
    by_type = {}
    for w in workouts:
        by_type[w["workout_type"]] = by_type.get(w["workout_type"], 0) + 1
    print(f"  found {len(workouts)} workouts: {by_type}")

    print("Pass 2: extracting heart rate readings...")
    hr_points = extract_heart_rate_series(SOURCE_XML)
    print(f"  found {len(hr_points)} heart rate readings")

    print("Joining heart rate data to workouts...")
    workouts = attach_heart_rate(workouts, hr_points)

    print("Computing pace and speed...")
    workouts = compute_pace_and_speed(workouts)

    print(f"Saving to {OUT_DB} and {OUT_CSV}...")
    save_to_sqlite(workouts, OUT_DB)
    save_to_csv(workouts, OUT_CSV)

    print("Done.")
