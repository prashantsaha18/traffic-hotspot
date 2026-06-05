"""
features.py — New v4 analytical features:
  1. Safety Scorecard  (state-level A–F grading)
  2. Corridor Analysis (NH/SH corridor danger ranking)
  3. Survivor Profile  (who survives vs dies — conditional stats)
  4. Night Safety      (night vs day risk deep-dive)
  5. Policy Simulator  (what-if: reduce speeding / DUI by X%)
  6. Alert Engine      (rule-based anomaly alerts)
"""
import pandas as pd
import numpy as np

# ── 1. Safety Scorecard ──────────────────────────────────────────────────────
def state_scorecard(df):
    """
    Grade every state on 5 KPIs → composite score → letter grade A-F.
    KPIs: fatality_rate, accidents_per_lakh, yoy_trend, nh_share, night_share
    """
    if df.empty:
        return pd.DataFrame()

    grp = df.groupby("state").agg(
        accidents   = ("fatalities", "count"),
        fatalities  = ("fatalities", "sum"),
        injuries    = ("injuries",   "sum"),
    ).reset_index()

    grp["fatality_rate"] = (grp["fatalities"] / grp["accidents"] * 100).round(2)

    # YoY trend: slope of accidents per year
    def yoy_slope(sub):
        yg = sub.groupby("year").size()
        if len(yg) < 2:
            return 0.0
        x = np.array(yg.index, float)
        y = np.array(yg.values, float)
        if x.std() == 0:
            return 0.0
        return float(np.polyfit(x, y, 1)[0])

    slopes = df.groupby("state").apply(yoy_slope).reset_index()
    slopes.columns = ["state", "yoy_slope"]
    grp = grp.merge(slopes, on="state", how="left")

    # Night share
    if "hour" in df.columns:
        night = df.copy()
        night["is_night"] = ((night["hour"] >= 20) | (night["hour"] <= 5)).astype(int)
        ns = night.groupby("state")["is_night"].mean().reset_index()
        ns.columns = ["state", "night_share"]
        grp = grp.merge(ns, on="state", how="left")
    else:
        grp["night_share"] = 0.3

    # Normalize each KPI 0-100 (lower is better for risk KPIs)
    def norm_inv(s):          # lower raw → higher score
        mn, mx = s.min(), s.max()
        if mx == mn:
            return pd.Series([50.0] * len(s), index=s.index)
        return 100 - (s - mn) / (mx - mn) * 100

    grp["s_fatality"]  = norm_inv(grp["fatality_rate"])
    grp["s_volume"]    = norm_inv(grp["accidents"])
    grp["s_trend"]     = norm_inv(grp["yoy_slope"])
    grp["s_night"]     = norm_inv(grp["night_share"])

    grp["composite"] = (
        grp["s_fatality"] * 0.35 +
        grp["s_volume"]   * 0.25 +
        grp["s_trend"]    * 0.25 +
        grp["s_night"]    * 0.15
    ).round(1)

    def letter_grade(s):
        if s >= 80: return "A"
        if s >= 65: return "B"
        if s >= 50: return "C"
        if s >= 35: return "D"
        return "F"

    grp["grade"] = grp["composite"].apply(letter_grade)
    grade_color  = {"A":"#00e676","B":"#69f0ae","C":"#ffd600","D":"#ff6d00","F":"#e53935"}
    grp["grade_color"] = grp["grade"].map(grade_color)

    return grp.sort_values("composite", ascending=False).reset_index(drop=True)


# ── 2. Corridor Analysis ─────────────────────────────────────────────────────
def corridor_analysis(df, top_n=15):
    """
    Group accidents by road_type × state and rank by danger index.
    danger_index = fatalities*3 + injuries*1 + accidents*0.5
    """
    if df.empty:
        return pd.DataFrame()

    grp = df.groupby(["road_type", "state"]).agg(
        accidents  = ("fatalities", "count"),
        fatalities = ("fatalities", "sum"),
        injuries   = ("injuries",   "sum"),
    ).reset_index()

    grp["danger_index"]  = (
        grp["fatalities"] * 3 +
        grp["injuries"]   * 1 +
        grp["accidents"]  * 0.5
    ).round(1)
    grp["fatality_rate"] = (grp["fatalities"] / grp["accidents"] * 100).round(1)

    return grp.sort_values("danger_index", ascending=False).head(top_n).reset_index(drop=True)


# ── 3. Survivor Profile ──────────────────────────────────────────────────────
def survivor_profile(df):
    """
    Compare fatal vs non-fatal accidents across vehicle, weather, junction,
    road condition, time-of-day, age group.
    Returns dict of DataFrames for each dimension.
    """
    if df.empty:
        return {}

    df = df.copy()
    df["outcome"] = (df["severity"] == "Fatal").map({True: "Fatal", False: "Survived"})

    dims = {
        "vehicle_type":   "vehicle_type",
        "weather":        "weather",
        "junction_type":  "junction_type",
        "road_condition": "road_condition",
        "light_condition":"light_condition",
        "age_group":      "age_group",
    }
    results = {}
    for key, col in dims.items():
        if col in df.columns:
            ct = df.groupby([col, "outcome"]).size().reset_index(name="count")
            tot = ct.groupby(col)["count"].sum().reset_index(name="total")
            ct  = ct.merge(tot, on=col)
            ct["pct"] = (ct["count"] / ct["total"] * 100).round(1)
            results[key] = ct

    # Time-of-day buckets
    if "hour" in df.columns:
        bins   = [0, 6, 12, 18, 20, 24]
        labels = ["00–06 (Night)", "06–12 (Morning)", "12–18 (Afternoon)",
                  "18–20 (Evening)", "20–24 (Night)"]
        df["time_slot"] = pd.cut(df["hour"], bins=bins, labels=labels,
                                  right=False, include_lowest=True)
        ts = df.groupby(["time_slot", "outcome"]).size().reset_index(name="count")
        results["time_slot"] = ts

    return results


# ── 4. Night Safety ──────────────────────────────────────────────────────────
def night_safety_analysis(df):
    """Deep-dive: night (20:00–05:59) vs day accidents."""
    if "hour" not in df.columns or df.empty:
        return {}

    df = df.copy()
    df["period"] = df["hour"].apply(
        lambda h: "Night (20:00–06:00)" if (h >= 20 or h < 6) else "Day (06:00–20:00)"
    )

    summary = df.groupby("period").agg(
        accidents  = ("fatalities", "count"),
        fatalities = ("fatalities", "sum"),
        injuries   = ("injuries",   "sum"),
    ).reset_index()
    summary["fatality_rate"] = (summary["fatalities"] / summary["accidents"] * 100).round(1)

    # By road type × period
    road_period = df.groupby(["road_type", "period"]).agg(
        accidents = ("fatalities", "count"),
        fatalities= ("fatalities", "sum"),
    ).reset_index()

    # By cause × period
    cause_period = {}
    if "cause" in df.columns:
        cause_period = df.groupby(["cause", "period"]).size().reset_index(name="count")

    # Hourly fatality rate
    hr = df.groupby("hour").agg(
        accidents  = ("fatalities", "count"),
        fatalities = ("fatalities", "sum"),
    ).reset_index()
    hr["fatality_rate"] = (hr["fatalities"] / hr["accidents"] * 100).round(1)

    return {
        "summary":      summary,
        "road_period":  road_period,
        "cause_period": cause_period,
        "hourly":       hr,
    }


# ── 5. Policy Simulator ──────────────────────────────────────────────────────
CAUSE_INTERVENTIONS = {
    "Over-speeding":        "Speed cameras / enforcement",
    "Drunk Driving":        "Sobriety checkpoints / BAC limits",
    "Jumping Red Light":    "Red-light cameras",
    "Wrong Lane":           "Road signage & lane markings",
    "Overloading":          "Weigh-bridges & permits",
    "Pothole / Poor Road":  "Road maintenance budget",
    "Pedestrian Fault":     "Pedestrian awareness campaigns",
    "Distracted Driving":   "Mobile-phone ban enforcement",
    "Vehicle Defect":       "Mandatory vehicle inspections",
    "Adverse Weather":      "Weather warning systems",
}

def policy_simulator(df, interventions: dict) -> dict:
    """
    interventions: {cause: reduction_pct}  e.g. {"Over-speeding": 30}
    Returns baseline vs projected accidents, fatalities, injuries, economic saving.
    """
    if df.empty or not interventions:
        return {}

    baseline_acc = len(df)
    baseline_fat = int(df["fatalities"].sum())
    baseline_inj = int(df["injuries"].sum())
    baseline_eco = round(df["econ_cost_lakh"].sum() / 100, 2) if "econ_cost_lakh" in df.columns else 0

    removed_acc = 0
    removed_fat = 0
    removed_inj = 0
    removed_eco = 0.0
    breakdown   = []

    for cause, pct in interventions.items():
        if pct <= 0:
            continue
        sub = df[df["cause"] == cause] if "cause" in df.columns else pd.DataFrame()
        n   = len(sub)
        f   = int(sub["fatalities"].sum())
        i   = int(sub["injuries"].sum())
        e   = sub["econ_cost_lakh"].sum() / 100 if "econ_cost_lakh" in sub.columns else 0
        red = pct / 100
        breakdown.append({
            "cause":             cause,
            "intervention":      CAUSE_INTERVENTIONS.get(cause, "Policy intervention"),
            "reduction_pct":     pct,
            "accidents_saved":   int(n * red),
            "fatalities_saved":  int(f * red),
            "injuries_saved":    int(i * red),
            "cost_saving_cr":    round(e * red, 2),
        })
        removed_acc += int(n * red)
        removed_fat += int(f * red)
        removed_inj += int(i * red)
        removed_eco += e * red

    proj_acc = baseline_acc - removed_acc
    proj_fat = baseline_fat - removed_fat
    proj_inj = baseline_inj - removed_inj
    proj_eco = round(baseline_eco - removed_eco, 2)

    return {
        "baseline":  {"accidents": baseline_acc, "fatalities": baseline_fat,
                      "injuries": baseline_inj,  "eco_cr": baseline_eco},
        "projected": {"accidents": proj_acc,      "fatalities": proj_fat,
                      "injuries": proj_inj,       "eco_cr": proj_eco},
        "saved":     {"accidents": removed_acc,   "fatalities": removed_fat,
                      "injuries": removed_inj,    "eco_cr": round(removed_eco, 2)},
        "breakdown": pd.DataFrame(breakdown),
        "pct_reduction": round(removed_acc / baseline_acc * 100, 1) if baseline_acc else 0,
    }


# ── 6. Alert Engine ──────────────────────────────────────────────────────────
def generate_alerts(df, fdf_prev=None):
    """
    Rule-based anomaly detection. Returns list of alert dicts.
    Rules:
      - States with fatality rate > 20%
      - Road types with > 500 accidents in filtered window
      - Monsoon spike (June–Sep > 1.5× non-monsoon monthly avg)
      - States with YoY increase > 15%
      - Night accident share > 40%
    """
    alerts = []
    if df.empty:
        return alerts

    # R1: High fatality-rate states
    sg = df.groupby("state").agg(acc=("fatalities","count"), fat=("fatalities","sum")).reset_index()
    sg["fr"] = sg["fat"] / sg["acc"] * 100
    high_fr = sg[sg["fr"] > 20]
    for _, r in high_fr.iterrows():
        alerts.append({
            "level": "critical",
            "title": f"Critical Fatality Rate — {r['state']}",
            "body":  f"{r['state']} has a fatality rate of {r['fr']:.1f}% "
                     f"({int(r['fat'])} deaths in {int(r['acc'])} accidents). "
                     f"Immediate intervention recommended.",
        })

    # R2: Road type overload
    rg = df.groupby("road_type").size().reset_index(name="count")
    for _, r in rg[rg["count"] > 500].iterrows():
        alerts.append({
            "level": "warning",
            "title": f"High Volume — {r['road_type']}",
            "body":  f"{r['road_type']} accounts for {int(r['count']):,} accidents "
                     f"in the selected window ({round(r['count']/len(df)*100,1)}% of total).",
        })

    # R3: Monsoon spike
    if "month" in df.columns:
        mon_avg = df[df["month"].between(6,9)].groupby("month").size().mean()
        non_avg = df[~df["month"].between(6,9)].groupby("month").size().mean()
        if non_avg and mon_avg / non_avg > 1.5:
            alerts.append({
                "level": "warning",
                "title": "Monsoon Spike Detected",
                "body":  f"Monthly accidents during monsoon (Jun–Sep) are "
                         f"{round(mon_avg/non_avg,1)}× higher than non-monsoon months. "
                         f"Consider seasonal road safety campaigns.",
            })

    # R4: YoY surge
    yg = df.groupby(["state","year"]).size().reset_index(name="c")
    years_sorted = sorted(yg["year"].unique())
    if len(years_sorted) >= 2:
        y1, y2 = years_sorted[-2], years_sorted[-1]
        for state in yg["state"].unique():
            sub = yg[yg["state"]==state]
            v1 = sub[sub["year"]==y1]["c"].sum()
            v2 = sub[sub["year"]==y2]["c"].sum()
            if v1 > 5 and v2 / v1 - 1 > 0.15:
                alerts.append({
                    "level": "warning",
                    "title": f"YoY Surge — {state}",
                    "body":  f"Accidents in {state} rose {round((v2/v1-1)*100,1)}% "
                             f"from {y1} ({int(v1)}) to {y2} ({int(v2)}).",
                })

    # R5: Night overrepresentation
    if "hour" in df.columns:
        night_pct = ((df["hour"]>=20)|(df["hour"]<6)).mean() * 100
        if night_pct > 40:
            alerts.append({
                "level": "info",
                "title": "High Night Accident Share",
                "body":  f"{night_pct:.1f}% of accidents occur at night (20:00–06:00). "
                         f"Consider enhanced street lighting and night patrols.",
            })

    # R6: Top cause dominance
    if "cause" in df.columns:
        top_c = df["cause"].value_counts()
        if len(top_c) and top_c.iloc[0] / len(df) > 0.30:
            alerts.append({
                "level": "info",
                "title": f"Dominant Cause: {top_c.index[0]}",
                "body":  f"{top_c.index[0]} accounts for {round(top_c.iloc[0]/len(df)*100,1)}% "
                         f"of all accidents. Targeted enforcement could yield significant impact.",
            })

    # Deduplicate (keep first 10)
    return alerts[:10]
