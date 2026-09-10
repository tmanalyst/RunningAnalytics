"""
suggest_workout.py
--------------------
Combines two things into one recommendation:

1. A RULE ENGINE based on Acute:Chronic Workload Ratio (ACWR), which decides
   what INTENSITY of session is appropriate right now (rest / easy / normal /
   build). This part is deliberately rule-based, not ML, it's grounded in
   published sports-science thresholds (see training_load.py), and honestly
   representing it as a rules engine rather than dressing it up as a "model"
   is more accurate and more defensible.

2. A scikit-learn LINEAR REGRESSION MODEL trained on the person's own
   historical runs, which predicts what pace THEY actually run at a given
   target heart rate and distance. This personalises the intensity band
   from step 1 into a concrete, achievable target pace, rather than
   guessing generically.

Together: "what should I do today" (rules) -> "what does that look like for
me specifically" (ML).

KNOWN LIMITATION (found during testing, documented rather than hidden):
in the first few days after a training gap, ACWR alone can read a rest
period as "load is low, room to build", which would be actively bad advice
if the gap was due to injury rather than a light week. The 7-day override
below catches longer gaps, but a 3-6 day gap sits in a blind spot where the
model doesn't know *why* training stopped. A real next step would be letting
the user flag "returning from injury" explicitly rather than inferring it
purely from load numbers.
"""

import sqlite3
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, cross_val_score

from training_load import (
    load_workouts, build_daily_load_series, build_daily_hours_series,
    load_injury_status, classify_acwr,
)

DB_PATH = "data/processed/runs.db"

# Recommended session intensity per ACWR zone.
ZONE_GUIDANCE = {
    "high_risk": {
        "intensity": "rest_or_very_easy",
        "message": "Training load has spiked sharply relative to your recent baseline. "
                    "Take a rest day, or keep it very short and easy if you do go out.",
    },
    "caution": {
        "intensity": "easy",
        "message": "Load is trending up faster than your body's had time to adapt to. "
                    "Keep today's session easy and shorter than usual.",
    },
    "sweet_spot": {
        "intensity": "normal",
        "message": "Your training load is in a sustainable range. Safe to proceed with "
                    "your planned session, including quality/interval work if you want it.",
    },
    "undertraining": {
        "intensity": "build",
        "message": "Recent load is low relative to your usual baseline. There's room to "
                    "push a bit harder or longer today if you're feeling good.",
    },
    "no_recent_data": {
        "intensity": "easy",
        "message": "Not enough recent training history to assess load safely. "
                    "Ease back in gently.",
    },
}


def train_pace_model(running_df):
    """Trains a simple linear regression: pace_min_per_km ~ avg_heart_rate.

    Why HR only, not HR + distance? Distance and duration are correlated at
    0.96 in this data (longer runs take longer, obviously) but distance
    itself has almost no correlation with pace (-0.13), while heart rate
    does (-0.39). Adding distance as a feature added noise rather than
    signal in testing, so it's dropped, a case of a simpler model
    genuinely performing better, not just being easier to explain.

    Why cross-validation instead of one train/test split? With only ~150
    runs, a single 80/20 split can land on an unlucky test fold purely by
    chance (this happened during development: one split gave R^2 close to
    zero, but 5-fold cross-validation showed the real range is roughly
    -0.28 to +0.30 depending on the fold, averaging ~0.10). Reporting the
    cross-validated average is a more honest picture of how well this
    model actually generalises than any single split would be.
    """
    data = running_df.dropna(subset=["pace_min_per_km", "avg_heart_rate"])
    X = data[["avg_heart_rate"]]
    y = data["pace_min_per_km"]

    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    r2_scores = cross_val_score(LinearRegression(), X, y, cv=kf, scoring="r2")
    mae_scores = -cross_val_score(LinearRegression(), X, y, cv=kf, scoring="neg_mean_absolute_error")

    # Fit the final model on ALL available data for actual predictions,
    # now that cross-validation has already given an honest performance estimate
    model = LinearRegression()
    model.fit(X, y)

    metrics = {
        "r2_mean": round(r2_scores.mean(), 3),
        "r2_range": (round(r2_scores.min(), 2), round(r2_scores.max(), 2)),
        "mae_mean_min_per_km": round(mae_scores.mean(), 2),
        "n_runs": len(data),
    }
    return model, metrics


def get_hr_zones(running_df):
    """Personal HR zones from the runner's own data, not a generic age formula
    (which would be meaningless without a known max HR)."""
    q = running_df["avg_heart_rate"].quantile([0.33, 0.66])
    return {
        "easy": running_df["avg_heart_rate"][running_df["avg_heart_rate"] <= q[0.33]].mean(),
        "moderate": running_df["avg_heart_rate"][
            (running_df["avg_heart_rate"] > q[0.33]) & (running_df["avg_heart_rate"] <= q[0.66])
        ].mean(),
        "hard": running_df["avg_heart_rate"][running_df["avg_heart_rate"] > q[0.66]].mean(),
    }


def compute_hours_recommendation(hours_daily, injury_status):
    """Turns the hours-based ACWR into a concrete, actionable weekly target,
    e.g. 'you're at 9.2h this week vs a 6.5h baseline, aim for around 7.8h
    next week (a 15% reduction)' rather than just a risk score.

    Target ratio logic: a healthy sustainable ACWR sits around 1.0-1.2. When
    an injury is actively logged, the target is pulled down further by that
    injury's conservative_factor (e.g. 0.85), reflecting that the same load
    ratio should be treated as riskier during rehab than in normal training.
    """
    latest = hours_daily.iloc[-1]
    hours_acwr = latest["hours_acwr"]
    chronic_weekly = latest["chronic_weekly_hours"]
    actual_week_hours = hours_daily["daily_hours"].tail(7).sum()

    zone = classify_acwr(hours_acwr, conservative=injury_status["active"])

    base_target_ratio = 1.1 if injury_status["active"] else 1.2
    if injury_status["active"]:
        conservative_factor = injury_status["injury"].get("conservative_factor", 0.85)
        base_target_ratio *= conservative_factor

    target_weekly_hours = chronic_weekly * base_target_ratio
    pct_change = (
        ((target_weekly_hours - actual_week_hours) / actual_week_hours * 100)
        if actual_week_hours > 0 else 0
    )

    if zone in ("high_risk", "caution"):
        direction = "reduce" if pct_change < 0 else "hold roughly steady"
        message = (
            f"You've done about {actual_week_hours:.1f}h of cardio in the last 7 days, "
            f"against a recent baseline of around {chronic_weekly:.1f}h/week. "
            f"That's pushing your training load ratio into the '{zone.replace('_', ' ')}' zone"
            f"{' (extra cautious threshold, since an injury is currently logged)' if injury_status['active'] else ''}. "
            f"Recommend aiming to {direction} next week, to around {target_weekly_hours:.1f}h "
            f"({pct_change:+.0f}%)."
        )
    elif zone == "undertraining":
        message = (
            f"You've done about {actual_week_hours:.1f}h this week against a baseline of "
            f"{chronic_weekly:.1f}h/week. There's room to build, a modest increase toward "
            f"{target_weekly_hours:.1f}h would be a reasonable next step."
        )
    else:
        message = (
            f"You've done about {actual_week_hours:.1f}h this week, in line with your recent "
            f"baseline of {chronic_weekly:.1f}h/week. This is a sustainable volume, current "
            f"approach looks on track."
        )

    return {
        "actual_week_hours": round(actual_week_hours, 1),
        "chronic_baseline_weekly_hours": round(chronic_weekly, 1),
        "hours_acwr": round(hours_acwr, 2),
        "hours_zone": zone,
        "target_weekly_hours": round(target_weekly_hours, 1),
        "pct_change_recommended": round(pct_change, 0),
        "hours_message": message,
    }


def suggest_today(as_of_date=None):
    df = load_workouts()
    daily = build_daily_load_series(df, as_of_date=as_of_date)
    hours_daily = build_daily_hours_series(df, as_of_date=as_of_date)
    injury_status = load_injury_status(as_of_date=as_of_date)

    latest = daily.iloc[-1]
    acwr = latest["acwr_ewm"]
    zone = classify_acwr(acwr, conservative=injury_status["active"])

    # Override: coming back from a real gap in training should always mean
    # easing in, regardless of what the ACWR math says (early-window ACWR
    # values right after a long break aren't reliable, too little data).
    last_gap = (pd.to_datetime(daily.index[-1]) - df[df["start_date"] <= daily.index[-1]]["start_date"].max()).days

    guidance = ZONE_GUIDANCE[zone].copy()
    if last_gap >= 7:
        zone = "caution"
        guidance = ZONE_GUIDANCE["caution"].copy()
        guidance["message"] = (f"It's been {last_gap} days since your last logged workout. "
                                "Ease back in with an easy, shorter session before building back up.")

    running_df = df[df["workout_type"] == "Running"]
    model, metrics = train_pace_model(running_df)
    hr_zones = get_hr_zones(running_df)

    target_hr = hr_zones.get(
        {"rest_or_very_easy": "easy", "easy": "easy", "normal": "moderate", "build": "hard"}.get(
            guidance["intensity"], "easy"
        )
    )
    recent_distance = running_df.sort_values("start_date").tail(5)["distance_km"].mean()

    suggestion = {
        "date": str(daily.index[-1].date()),
        "acwr": round(acwr, 2),
        "zone": zone,
        "intensity": guidance["intensity"],
        "message": guidance["message"],
        "days_since_last_workout": int(last_gap),
        "model_performance": metrics,
        "injury_active": injury_status["active"],
        "injury_details": injury_status["injury"],
    }
    suggestion.update(compute_hours_recommendation(hours_daily, injury_status))

    if guidance["intensity"] != "rest_or_very_easy" and target_hr and not pd.isna(target_hr):
        predicted_pace = model.predict([[target_hr]])[0]
        suggestion["suggested_target_hr"] = round(target_hr, 0)
        suggestion["suggested_distance_km"] = round(recent_distance, 1)
        suggestion["predicted_pace_min_per_km"] = round(predicted_pace, 2)

    return suggestion


if __name__ == "__main__":
    result = suggest_today()
    print("=== Workout Suggestion ===")
    for k, v in result.items():
        print(f"{k}: {v}")
