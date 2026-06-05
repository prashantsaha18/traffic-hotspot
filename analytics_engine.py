"""
analytics_engine.py — Deep analytics: forecasting, comparative, economic, demographics
"""
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures

def forecast_accidents(df, years_ahead=3):
    """Polynomial regression forecast on accident counts per year."""
    yg = df.groupby("year").size().reset_index(name="count")
    if len(yg) < 3:
        return pd.DataFrame()
    X = yg["year"].values.reshape(-1,1)
    y = yg["count"].values
    poly = PolynomialFeatures(degree=2)
    Xp   = poly.fit_transform(X)
    reg  = LinearRegression().fit(Xp, y)
    last_year = int(yg["year"].max())
    future    = np.arange(last_year+1, last_year+years_ahead+1).reshape(-1,1)
    fp        = poly.transform(future)
    preds     = np.maximum(reg.predict(fp), 0)
    hist_pred = np.maximum(reg.predict(Xp), 0)
    return pd.DataFrame({
        "year":  list(yg["year"]) + list(future.flatten()),
        "count": list(y)          + list(preds.round().astype(int)),
        "fitted":list(hist_pred.round().astype(int)) + list(preds.round().astype(int)),
        "type":  ["Actual"]*len(yg) + ["Forecast"]*years_ahead,
    })

def fatality_forecast(df, years_ahead=3):
    """Forecast fatalities per year."""
    yg = df.groupby("year")["fatalities"].sum().reset_index()
    if len(yg) < 3:
        return pd.DataFrame()
    X    = yg["year"].values.reshape(-1,1)
    y    = yg["fatalities"].values
    poly = PolynomialFeatures(degree=2)
    Xp   = poly.fit_transform(X)
    reg  = LinearRegression().fit(Xp, y)
    last = int(yg["year"].max())
    fut  = np.arange(last+1, last+years_ahead+1).reshape(-1,1)
    fp   = poly.transform(fut)
    pf   = np.maximum(reg.predict(fp),0)
    return pd.DataFrame({
        "year":    list(yg["year"])       + list(fut.flatten()),
        "fatalities": list(y)             + list(pf.round().astype(int)),
        "type":    ["Actual"]*len(yg)     + ["Forecast"]*years_ahead,
    })

def economic_impact(df):
    """Summarise economic cost by state, year, severity."""
    if "econ_cost_lakh" not in df.columns:
        df["econ_cost_lakh"] = df["severity"].map(
            {"Fatal":25.0,"Grievous":5.0,"Simple":0.5,"Non-injury":0.1}).fillna(1.0)
    total_cr  = round(df["econ_cost_lakh"].sum() / 100, 2)
    by_state  = (df.groupby("state")["econ_cost_lakh"].sum()
                   .reset_index().rename(columns={"econ_cost_lakh":"cost_lakh"})
                   .sort_values("cost_lakh",ascending=False))
    by_sev    = (df.groupby("severity")["econ_cost_lakh"].sum()
                   .reset_index().rename(columns={"econ_cost_lakh":"cost_lakh"}))
    by_year   = (df.groupby("year")["econ_cost_lakh"].sum()
                   .reset_index().rename(columns={"econ_cost_lakh":"cost_lakh"}))
    return {"total_crores":total_cr,"by_state":by_state,"by_severity":by_sev,"by_year":by_year}

def demographic_analysis(df):
    """Age group and gender breakdown with cross-severity."""
    results = {}
    if "age_group" in df.columns:
        ag = df.groupby(["age_group","severity"]).size().reset_index(name="count")
        results["age_severity"] = ag
        results["age_total"]    = df.groupby("age_group").size().reset_index(name="count")
    if "gender" in df.columns:
        gd = df.groupby(["gender","severity"]).size().reset_index(name="count")
        results["gender_severity"] = gd
    return results

def junction_road_analysis(df):
    """Junction type and road condition cross-analysis."""
    results = {}
    if "junction_type" in df.columns:
        jt = df.groupby("junction_type").agg(
            accidents=("fatalities","count"), fatalities=("fatalities","sum")).reset_index()
        jt["fatality_rate"] = (jt["fatalities"]/jt["accidents"]*100).round(1)
        results["junction"] = jt.sort_values("accidents",ascending=False)
    if "road_condition" in df.columns:
        rc = df.groupby("road_condition").agg(
            accidents=("fatalities","count"), fatalities=("fatalities","sum")).reset_index()
        rc["fatality_rate"] = (rc["fatalities"]/rc["accidents"]*100).round(1)
        results["road_condition"] = rc.sort_values("accidents",ascending=False)
    if "light_condition" in df.columns:
        lc = df.groupby("light_condition").agg(
            accidents=("fatalities","count"), fatalities=("fatalities","sum")).reset_index()
        results["light_condition"] = lc.sort_values("accidents",ascending=False)
    if "speed_limit" in df.columns:
        sl = df.groupby("speed_limit").agg(
            accidents=("fatalities","count"), fatalities=("fatalities","sum")).reset_index()
        sl["fatality_rate"] = (sl["fatalities"]/sl["accidents"]*100).round(1)
        results["speed_limit"] = sl
    return results

def state_comparison(df, state_a, state_b):
    """Head-to-head comparison of two states."""
    def stats(s):
        sub = df[df["state"]==s]
        if sub.empty:
            return {}
        return {
            "accidents":    len(sub),
            "fatalities":   int(sub["fatalities"].sum()),
            "injuries":     int(sub["injuries"].sum()),
            "fatality_rate":round(sub["fatalities"].sum()/len(sub)*100,1),
            "top_cause":    sub["cause"].mode()[0] if "cause" in sub else "—",
            "top_road":     sub["road_type"].mode()[0],
            "top_vehicle":  sub["vehicle_type"].mode()[0] if "vehicle_type" in sub else "—",
            "worst_month":  int(sub["month"].mode()[0]) if "month" in sub else 0,
            "worst_hour":   int(sub["hour"].mode()[0])  if "hour" in sub else 0,
            "yoy":          sub.groupby("year").size().to_dict(),
            "sev_dist":     sub.groupby("severity").size().to_dict(),
        }
    return {"a":stats(state_a),"b":stats(state_b),"state_a":state_a,"state_b":state_b}

def generate_insights(df):
    """Auto-generate bullet-point insights from data."""
    insights = []
    if len(df) == 0: return insights
    # Trend
    yg = df.groupby("year").size()
    if len(yg) >= 2:
        delta = int(yg.iloc[-1] - yg.iloc[-2])
        pct   = round(delta/yg.iloc[-2]*100,1) if yg.iloc[-2] else 0
        arrow = "📈" if delta > 0 else "📉"
        insights.append(f"{arrow} Accidents changed by **{delta:+,}** ({pct:+.1f}%) from {int(yg.index[-2])} to {int(yg.index[-1])}.")
    # Deadliest state
    top_s = df.groupby("state")["fatalities"].sum().idxmax()
    top_v = int(df.groupby("state")["fatalities"].sum().max())
    insights.append(f"💀 Deadliest state: **{top_s}** with {top_v:,} fatalities.")
    # Peak hour
    if "hour" in df.columns:
        ph = int(df["hour"].mode()[0])
        insights.append(f"⏰ Peak accident hour: **{ph:02d}:00–{ph+1:02d}:00**.")
    # Top cause
    if "cause" in df.columns:
        tc = df["cause"].mode()[0]
        tc_pct = round((df["cause"]==tc).mean()*100,1)
        insights.append(f"🚗 Top cause: **{tc}** ({tc_pct}% of all accidents).")
    # Night accidents
    if "hour" in df.columns:
        night_pct = round(((df["hour"]>=20)|(df["hour"]<=5)).mean()*100,1)
        insights.append(f"🌙 **{night_pct}%** of accidents occur at night (20:00–05:00).")
    # NH dominance
    nh_pct = round((df["road_type"]=="National Highway").mean()*100,1)
    insights.append(f"🛣️ National Highways account for **{nh_pct}%** of accidents.")
    # Two-wheeler
    if "vehicle_type" in df.columns:
        tw_pct = round((df["vehicle_type"]=="Two-Wheeler").mean()*100,1)
        insights.append(f"🏍️ Two-wheelers involved in **{tw_pct}%** of crashes.")
    # Economic cost
    if "econ_cost_lakh" in df.columns:
        cr = round(df["econ_cost_lakh"].sum()/100,1)
        insights.append(f"💰 Estimated economic loss: **₹{cr} crore**.")
    return insights
