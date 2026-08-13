"""
explore_runs.py
-----------------
First-pass exploratory data analysis (EDA) on runs.db.

Loads the `runs` table into a pandas DataFrame, adds a few derived columns
useful for trend analysis (month, week, day-of-week), prints summary
statistics, and saves a set of charts as PNGs.
"""

import sqlite3
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

DB_PATH = "data/processed/runs.db"
OUT_DIR = "outputs/charts"

plt.rcParams["figure.autolayout"] = True


def load_data():
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql("SELECT * FROM runs", conn, parse_dates=["start_date", "end_date"])
    conn.close()

    # Derived columns for grouping/trend analysis
    df["month"] = df["start_date"].dt.to_period("M")
    df["week"] = df["start_date"].dt.to_period("W")
    df["day_of_week"] = df["start_date"].dt.day_name()

    df = df.sort_values("start_date").reset_index(drop=True)
    return df


def print_summary(df):
    print("=== Summary ===")
    print(f"Total runs: {len(df)}")
    print(f"Date range: {df['start_date'].min().date()} to {df['start_date'].max().date()}")
    print(f"Total distance: {df['distance_km'].sum():.1f} km")
    print(f"Average distance per run: {df['distance_km'].mean():.2f} km")
    print(f"Average pace: {df['pace_min_per_km'].mean():.2f} min/km")
    print(f"Best (fastest) pace: {df['pace_min_per_km'].min():.2f} min/km")
    print(f"Longest run: {df['distance_km'].max():.2f} km")
    print(f"Average heart rate across runs: {df['avg_heart_rate'].mean():.0f} bpm")
    print()


def plot_pace_over_time(df):
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.scatter(df["start_date"], df["pace_min_per_km"], alpha=0.6, s=25, color="#2563eb")

    # Rolling average trend line (window of 5 runs) to cut through noise
    trend = df.set_index("start_date")["pace_min_per_km"].rolling(5, min_periods=1).mean()
    ax.plot(trend.index, trend.values, color="#dc2626", linewidth=2, label="5-run rolling avg")

    ax.set_title("Pace Over Time")
    ax.set_ylabel("Pace (min/km)")
    ax.invert_yaxis()  # lower pace = faster, so invert so "up" visually means "faster"
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.legend()
    fig.savefig(f"{OUT_DIR}/pace_over_time.png", dpi=150)
    plt.close(fig)


def plot_weekly_distance(df):
    weekly = df.groupby("week")["distance_km"].sum()
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(weekly.index.astype(str), weekly.values, color="#16a34a")
    ax.set_title("Weekly Distance")
    ax.set_ylabel("Distance (km)")
    ax.set_xticks(range(0, len(weekly), max(1, len(weekly) // 15)))
    ax.set_xticklabels(
        [weekly.index.astype(str)[i] for i in range(0, len(weekly), max(1, len(weekly) // 15))],
        rotation=45, ha="right"
    )
    fig.savefig(f"{OUT_DIR}/weekly_distance.png", dpi=150)
    plt.close(fig)


def plot_distance_distribution(df):
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(df["distance_km"], bins=20, color="#7c3aed", edgecolor="white")
    ax.set_title("Distribution of Run Distances")
    ax.set_xlabel("Distance (km)")
    ax.set_ylabel("Number of runs")
    fig.savefig(f"{OUT_DIR}/distance_distribution.png", dpi=150)
    plt.close(fig)


def plot_hr_vs_pace(df):
    fig, ax = plt.subplots(figsize=(8, 6))
    sc = ax.scatter(df["pace_min_per_km"], df["avg_heart_rate"],
                     c=df["distance_km"], cmap="viridis", s=40, alpha=0.8)
    ax.set_title("Heart Rate vs Pace (colour = distance)")
    ax.set_xlabel("Pace (min/km)")
    ax.set_ylabel("Average heart rate (bpm)")
    cbar = fig.colorbar(sc)
    cbar.set_label("Distance (km)")
    fig.savefig(f"{OUT_DIR}/hr_vs_pace.png", dpi=150)
    plt.close(fig)


def plot_monthly_summary(df):
    monthly = df.groupby("month").agg(
        total_distance=("distance_km", "sum"),
        run_count=("run_id", "count"),
        avg_pace=("pace_min_per_km", "mean"),
    )
    fig, ax1 = plt.subplots(figsize=(10, 5))
    ax1.bar(monthly.index.astype(str), monthly["total_distance"], color="#0891b2", label="Distance (km)")
    ax1.set_ylabel("Total distance (km)")
    ax1.set_xticklabels(monthly.index.astype(str), rotation=45, ha="right")

    ax2 = ax1.twinx()
    ax2.plot(monthly.index.astype(str), monthly["avg_pace"], color="#dc2626", marker="o", label="Avg pace")
    ax2.set_ylabel("Avg pace (min/km)")
    ax2.invert_yaxis()

    ax1.set_title("Monthly Distance & Pace")
    fig.legend(loc="upper left", bbox_to_anchor=(0.1, 0.9))
    fig.savefig(f"{OUT_DIR}/monthly_summary.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    df = load_data()
    print_summary(df)

    plot_pace_over_time(df)
    plot_weekly_distance(df)
    plot_distance_distribution(df)
    plot_hr_vs_pace(df)
    plot_monthly_summary(df)

    print("Saved 5 charts to", OUT_DIR)
