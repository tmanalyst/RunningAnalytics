"""
training_load.py
------------------
Feature engineering for the workout suggestion engine.

Computes training load using the session load method: duration x average
heart rate. This is a simplified proxy for the sports-science standard
"session-RPE load" (duration x perceived exertion) — we substitute average
heart rate for RPE since we have objective HR data but no self-reported
exertion ratings. It's a proxy, not a validated clinical metric, and that
limitation is worth stating plainly rather than overselling it.

From daily load, we compute the Acute:Chronic Workload Ratio (ACWR):
    acute load  = mean daily load over the trailing 7 days
    chronic load = mean daily load over the trailing 28 days
    ACWR = acute / chronic

This is a real metric used in sports science / strength & conditioning to
flag injury risk (see Gabbett, "The training-injury prevention paradox",
Br J Sports Med, 2016). Commonly cited risk bands:
    ACWR < 0.8   : undertraining — room to safely build load
    0.8 - 1.3    : the "sweet spot" — sustainable training zone
    1.3 - 1.5    : caution — elevated injury risk
    > 1.5        : high risk — load has spiked relative to recent baseline
"""

import sqlite3
import pandas as pd

DB_PATH = "data/processed/runs.db"


def load_workouts():
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql("SELECT * FROM workouts", conn, parse_dates=["start_date"])
    conn.close()
    df["start_date"] = df["start_date"].dt.tz_localize(None)
    return df.sort_values("start_date").reset_index(drop=True)


def compute_session_load(df):
    """Session load = duration (min) x average heart rate. Missing HR is
    filled with the person's own mean HR rather than a generic default,
    so the proxy stays personalized."""
    df = df.copy()
    mean_hr = df["avg_heart_rate"].mean()
    df["avg_heart_rate_filled"] = df["avg_heart_rate"].fillna(mean_hr)
    df["session_load"] = df["duration_min"] * df["avg_heart_rate_filled"]
    return df


def build_daily_load_series(df, as_of_date=None):
    """Builds a continuous daily calendar (including rest days as 0 load)
    from the first workout up to as_of_date (defaults to the most recent
    workout date), then computes rolling 7-day (acute) and 28-day (chronic)
    average daily load, and the ACWR."""
    df = compute_session_load(df)
    df["date"] = pd.to_datetime(df["start_date"].dt.date)

    daily = df.groupby("date")["session_load"].sum()

    if as_of_date is None:
        as_of_date = daily.index.max()
    else:
        as_of_date = pd.to_datetime(as_of_date)

    full_range = pd.date_range(daily.index.min(), as_of_date, freq="D")
    daily = daily.reindex(full_range, fill_value=0.0)
    daily.index.name = "date"

    acute = daily.rolling(window=7, min_periods=1).mean()
    chronic = daily.rolling(window=28, min_periods=1).mean()
    acwr = (acute / chronic.replace(0, pd.NA)).fillna(0)

    # EWMA version: gives more weight to recent days, so an atypical block
    # (e.g. a multi-day cycling tour with 5-10x normal daily load) fades out
    # of the baseline smoothly instead of distorting the flat 28-day average
    # at full weight for a full 4 weeks. This is a documented refinement over
    # the simple rolling-average ACWR (Williams et al., 2016) — found to
    # matter in practice here after testing against real cross-training data.
    acute_ewm = daily.ewm(span=7, adjust=False).mean()
    chronic_ewm = daily.ewm(span=28, adjust=False).mean()
    acwr_ewm = (acute_ewm / chronic_ewm.replace(0, pd.NA)).fillna(0)

    result = pd.DataFrame({
        "daily_load": daily,
        "acute_load_7d": acute,
        "chronic_load_28d": chronic,
        "acwr": acwr,
        "acute_load_7d_ewm": acute_ewm,
        "chronic_load_28d_ewm": chronic_ewm,
        "acwr_ewm": acwr_ewm,
    })
    return result


def classify_acwr(acwr_value):
    if acwr_value == 0:
        return "no_recent_data"
    elif acwr_value < 0.8:
        return "undertraining"
    elif acwr_value <= 1.3:
        return "sweet_spot"
    elif acwr_value <= 1.5:
        return "caution"
    else:
        return "high_risk"


if __name__ == "__main__":
    df = load_workouts()
    daily = build_daily_load_series(df)

    print(daily.tail(15).round(1))
    print()
    latest = daily.iloc[-1]
    print(f"Most recent day: {daily.index[-1].date()}")
    print(f"  Acute (7d) load:   {latest['acute_load_7d']:.1f}")
    print(f"  Chronic (28d) load: {latest['chronic_load_28d']:.1f}")
    print(f"  ACWR: {latest['acwr']:.2f} -> {classify_acwr(latest['acwr'])}")

    # Show the ACWR trend across the injury period specifically
    print()
    print("ACWR around the injury/recovery period (late June - late July):")
    print(daily.loc["2026-06-15":"2026-07-28", ["daily_load", "acwr"]].round(2))
