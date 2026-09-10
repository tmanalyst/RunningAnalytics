"""
training_load.py
------------------
Feature engineering for the workout suggestion engine.

Computes training load using the session load method: duration x average
heart rate. This is a simplified proxy for the sports-science standard
"session-RPE load" (duration x perceived exertion), we substitute average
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
    ACWR < 0.8   : undertraining, room to safely build load
    0.8 - 1.3    : the "sweet spot", sustainable training zone
    1.3 - 1.5    : caution, elevated injury risk
    > 1.5        : high risk, load has spiked relative to recent baseline
"""

import json
import os
import sqlite3
import pandas as pd

DB_PATH = "data/processed/runs.db"
INJURY_LOG_PATH = "data/injury_log.json"


def load_workouts():
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql("SELECT * FROM workouts", conn, parse_dates=["start_date"])
    conn.close()
    df["start_date"] = df["start_date"].dt.tz_localize(None)
    return df.sort_values("start_date").reset_index(drop=True)


def compute_session_load(df):
    """Session load = duration (min) x average heart rate. Missing HR is
    filled with the person's own mean HR rather than a generic default,
    so the proxy stays personalised."""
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
    # the simple rolling-average ACWR (Williams et al., 2016), found to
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


def build_daily_hours_series(df, as_of_date=None):
    """Parallel to build_daily_load_series, but tracks TIME rather than
    HR-weighted load. Same EWMA acute/chronic approach, but expressed as
    'week-equivalent hours' (daily EWMA average x 7) rather than an
    abstract load number, so it can be read directly and turned into a
    concrete, actionable target ('aim for about N hours next week')
    rather than a risk score alone."""
    df = df.copy()
    df["duration_hours"] = df["duration_min"] / 60
    df["date"] = pd.to_datetime(df["start_date"].dt.date)

    daily = df.groupby("date")["duration_hours"].sum()

    if as_of_date is None:
        as_of_date = daily.index.max()
    else:
        as_of_date = pd.to_datetime(as_of_date)

    full_range = pd.date_range(daily.index.min(), as_of_date, freq="D")
    daily = daily.reindex(full_range, fill_value=0.0)
    daily.index.name = "date"

    acute_ewm_daily = daily.ewm(span=7, adjust=False).mean()
    chronic_ewm_daily = daily.ewm(span=28, adjust=False).mean()

    # x7 converts "average hours per day" into "week-equivalent hours",
    # a number that reads naturally against a weekly training plan.
    acute_weekly_hours = acute_ewm_daily * 7
    chronic_weekly_hours = chronic_ewm_daily * 7
    hours_acwr = (acute_weekly_hours / chronic_weekly_hours.replace(0, pd.NA)).fillna(0)

    result = pd.DataFrame({
        "daily_hours": daily,
        "acute_weekly_hours": acute_weekly_hours,
        "chronic_weekly_hours": chronic_weekly_hours,
        "hours_acwr": hours_acwr,
    })
    return result


def load_injury_status(as_of_date=None, path=INJURY_LOG_PATH):
    """Reads data/injury_log.json (if present) and checks whether any logged
    injury is active as of the given date. This turns 'currently rehabbing'
    into real data the suggestion engine can act on, rather than something
    that only exists in chat conversation history and has to be re-typed
    every session.

    Returns a dict: {"active": bool, "injury": dict or None, "days_since_start": int or None}
    """
    if as_of_date is None:
        as_of_date = pd.Timestamp.now().normalize()
    else:
        as_of_date = pd.to_datetime(as_of_date)

    if not os.path.exists(path):
        return {"active": False, "injury": None, "days_since_start": None}

    with open(path) as f:
        log = json.load(f)

    for injury in log.get("injuries", []):
        start = pd.to_datetime(injury["start_date"])
        end = pd.to_datetime(injury["end_date"]) if injury.get("end_date") else None
        is_active = start <= as_of_date and (end is None or as_of_date <= end)
        if is_active:
            return {
                "active": True,
                "injury": injury,
                "days_since_start": (as_of_date - start).days,
            }

    return {"active": False, "injury": None, "days_since_start": None}


def classify_acwr(acwr_value, conservative=False):
    """conservative=True tightens the risk bands, used when an active
    injury is logged, since the same ACWR number should be treated as
    riskier during rehab than during normal training."""
    if acwr_value == 0:
        return "no_recent_data"
    if conservative:
        if acwr_value < 0.8:
            return "undertraining"
        elif acwr_value <= 1.1:
            return "sweet_spot"
        elif acwr_value <= 1.3:
            return "caution"
        else:
            return "high_risk"
    else:
        if acwr_value < 0.8:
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
