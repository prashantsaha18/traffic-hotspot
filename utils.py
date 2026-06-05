"""utils.py — colours, formatting, blackspot helpers"""
import pandas as pd
import numpy as np

SEVERITY_COLORS = {
    "Fatal":"#ff4545","Grievous":"#f97316",
    "Simple":"#facc15","Non-injury":"#22d3ee",
}

def severity_color(s):  return SEVERITY_COLORS.get(s,"#94a3b8")
def severity_icon(s):
    return {"Fatal":"❌","Grievous":"🔴","Simple":"🟡","Non-injury":"🔵"}.get(s,"⚪")

def get_heatmap_gradient():
    return {0.0:"#0d0f14",0.25:"#1a237e",0.50:"#f97316",0.75:"#ff4545",1.0:"#ffffff"}

def format_number(n):
    n = int(n)
    if n < 1_000:       return str(n)
    if n < 1_00_000:    return f"{n:,.0f}"
    if n < 1_00_00_000: return f"{n/1_00_000:.1f}L"
    return f"{n/1_00_00_000:.2f}Cr"

def get_top_blackspots(df, top_n=25, grid_deg=0.2):
    if df.empty: return pd.DataFrame()
    tmp = df.copy()
    tmp["grid_lat"] = (tmp["latitude"]  / grid_deg).round() * grid_deg
    tmp["grid_lon"] = (tmp["longitude"] / grid_deg).round() * grid_deg
    agg_dict = dict(
        cluster_count=("fatalities","count"),
        fatalities=("fatalities","sum"),
        injuries=("injuries","sum"),
        latitude=("latitude","mean"),
        longitude=("longitude","mean"),
        state=("state", lambda x: x.mode()[0]),
        road_type=("road_type", lambda x: x.mode()[0]),
        severity=("severity", lambda x: x.mode()[0]),
        year=("year","max"),
    )
    grid = (tmp.groupby(["grid_lat","grid_lon"])
              .agg(**agg_dict)
              .reset_index(drop=True)
              .sort_values("cluster_count",ascending=False)
              .head(top_n))
    from clustering import get_risk_level
    grid["risk"] = grid.apply(lambda r: get_risk_level(r["severity"],r["fatalities"]),axis=1)
    return grid.reset_index(drop=True)

def cluster_stats_table(df):
    filtered = df[df["cluster"]!=-1]
    if filtered.empty: return pd.DataFrame()
    return (filtered.groupby("cluster")
            .agg(Accidents=("fatalities","count"),Fatalities=("fatalities","sum"),
                 Injuries=("injuries","sum"),Top_State=("state",lambda x:x.mode()[0]),
                 Dominant_Severity=("severity",lambda x:x.mode()[0]),
                 Centroid_Lat=("latitude","mean"),Centroid_Lon=("longitude","mean"))
            .sort_values("Accidents",ascending=False).reset_index(drop=True))
