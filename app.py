"""
India Road Safety Intelligence Platform  v4
─────────────────────────────────────────────
Premium dark-mode Streamlit dashboard
14 analytical tabs · AI risk engine · Policy simulator · Alert system
"""
import streamlit as st
import pandas as pd
import numpy as np
import folium
from folium.plugins import HeatMap, MarkerCluster
from streamlit_folium import st_folium
import plotly.express as px
import plotly.graph_objects as go
import json, warnings
warnings.filterwarnings("ignore")

from data_loader       import load_morth_data, STATE_COORDS
from clustering        import run_dbscan, run_kmeans, get_risk_level
from utils             import severity_color, get_heatmap_gradient, format_number, get_top_blackspots
from ml_model          import AccidentRiskModel
from route_safety      import score_route, INDIA_CITIES
from analytics_engine  import (forecast_accidents, fatality_forecast, economic_impact,
                                demographic_analysis, junction_road_analysis,
                                state_comparison, generate_insights)
from features          import (state_scorecard, corridor_analysis, survivor_profile,
                                night_safety_analysis, policy_simulator,
                                generate_alerts, CAUSE_INTERVENTIONS)
from components        import (kpi_card, section_title, badge, risk_pill,
                                alert_card, stat_row, progress_bar, info_grid, divider, tag_row)

# ══════════════════════════════════════════════════════════════════════════════
# PAGE CONFIG
# ══════════════════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="Road Safety Intelligence · India",
    page_icon="🚨", layout="wide",
    initial_sidebar_state="expanded",
)

# ══════════════════════════════════════════════════════════════════════════════
# PREMIUM CSS  (Inter + JetBrains Mono)
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800;900&family=JetBrains+Mono:wght@400;500;600&display=swap');

/* ── tokens ── */
:root{
  --bg:#07090e; --bg2:#0c0f18; --s1:#111520; --s2:#161c2c; --s3:#1c2338;
  --b1:#1e2640; --b2:#28335a; --b3:#3d4f80;
  --red:#e53935; --red2:#ff5252; --orange:#ff6d00; --yellow:#ffd600;
  --cyan:#00e5ff; --green:#00e676; --purple:#7c4dff; --pink:#f06292;
  --t1:#eceff4; --t2:#b0bec5; --t3:#78909c; --t4:#546e7a;
  --glow-r: 0 0 30px rgba(229,57,53,.18);
  --glow-o: 0 0 24px rgba(255,109,0,.15);
}

/* ── reset ── */
html,body,[class*="css"]{
  font-family:'Inter',sans-serif!important;
  background:var(--bg)!important; color:var(--t1)!important;
}
.main .block-container{padding:1.2rem 1.8rem 2rem!important; max-width:100%!important;}

/* ── sidebar ── */
[data-testid="stSidebar"]{
  background:linear-gradient(180deg,var(--s1) 0%,var(--bg2) 100%)!important;
  border-right:1px solid var(--b1)!important; width:260px!important;
}
[data-testid="stSidebar"] *{color:var(--t1)!important;}
[data-testid="stSidebar"] .block-container{padding:1.2rem .9rem!important;}
[data-testid="stSidebar"] hr{border-color:var(--b1)!important;}

/* ── metric cards ── */
[data-testid="metric-container"]{
  background:var(--s1)!important; border:1px solid var(--b1)!important;
  border-radius:12px!important; padding:16px 18px!important;
}
[data-testid="metric-container"]:hover{border-color:var(--b2)!important; box-shadow:var(--glow-r)!important;}
[data-testid="stMetricValue"]{
  font-family:'JetBrains Mono',monospace!important;
  font-size:1.75rem!important; font-weight:600!important; color:var(--t1)!important;
}
[data-testid="stMetricLabel"]{
  color:var(--t4)!important; font-size:.68rem!important;
  font-weight:700!important; letter-spacing:.1em!important; text-transform:uppercase!important;
}
[data-testid="stMetricDelta"]{font-family:'JetBrains Mono',monospace!important; font-size:.78rem!important;}

/* ── tabs ── */
[data-baseweb="tab-list"]{
  background:var(--s1)!important; border-radius:10px!important;
  padding:3px!important; border:1px solid var(--b1)!important;
  gap:2px!important; flex-wrap:wrap!important;
}
[data-baseweb="tab"]{
  background:transparent!important; border-radius:7px!important;
  font-family:'Inter',sans-serif!important; font-size:.78rem!important;
  font-weight:600!important; color:var(--t4)!important;
  padding:7px 12px!important; transition:all .15s!important;
}
[data-baseweb="tab"]:hover{color:var(--t2)!important; background:var(--s2)!important;}
[aria-selected="true"][data-baseweb="tab"]{
  background:linear-gradient(135deg,var(--red),var(--orange))!important;
  color:#fff!important; box-shadow:0 2px 10px rgba(229,57,53,.35)!important;
}

/* ── buttons ── */
[data-testid="stButton"]>button{
  background:linear-gradient(135deg,var(--red),var(--orange))!important;
  color:#fff!important; border:none!important; border-radius:8px!important;
  font-family:'Inter',sans-serif!important; font-weight:700!important;
  font-size:.84rem!important; padding:9px 18px!important;
  box-shadow:0 2px 14px rgba(229,57,53,.28)!important;
  transition:all .15s!important; letter-spacing:.01em!important;
}
[data-testid="stButton"]>button:hover{
  opacity:.88!important; transform:translateY(-1px)!important;
  box-shadow:0 4px 18px rgba(229,57,53,.38)!important;
}

/* ── inputs ── */
[data-testid="stSelectbox"]>div>div,
[data-testid="stMultiSelect"]>div>div{
  background:var(--s2)!important; border:1px solid var(--b1)!important;
  border-radius:8px!important; color:var(--t1)!important;
}
[data-testid="stSlider"] [data-baseweb="slider"]>div>div>div{
  background:linear-gradient(90deg,var(--red),var(--orange))!important;
}
[data-baseweb="radio"]>div>label{
  background:var(--s2)!important; border:1px solid var(--b1)!important;
  border-radius:8px!important; transition:all .15s!important;
}
[data-baseweb="radio"]>div>label[data-checked="true"]{
  background:var(--s3)!important; border-color:var(--red)!important;
}

/* ── expander ── */
[data-testid="stExpander"]{
  background:var(--s1)!important; border:1px solid var(--b1)!important;
  border-radius:10px!important;
}

/* ── dataframe ── */
[data-testid="stDataFrame"]{border-radius:10px!important; overflow:hidden!important;}

/* ── alerts ── */
[data-testid="stAlert"]{border-radius:10px!important;}

/* ── divider ── */
hr{border-color:var(--b1)!important; margin:1rem 0!important;}

/* ── scrollbar ── */
::-webkit-scrollbar{width:5px; height:5px;}
::-webkit-scrollbar-track{background:var(--bg);}
::-webkit-scrollbar-thumb{background:var(--b2); border-radius:3px;}
::-webkit-scrollbar-thumb:hover{background:var(--b3);}

/* ── plotly tooltip bg ── */
.plotly .hoverlayer .hovertext{
  background:var(--s2)!important; border:1px solid var(--b2)!important;
}
</style>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# DATA LOAD & MODEL TRAIN
# ══════════════════════════════════════════════════════════════════════════════
@st.cache_data(show_spinner=False)
def load_data():
    return load_morth_data()

@st.cache_resource(show_spinner=False)
def get_model(n):
    m = AccidentRiskModel()
    return m

with st.spinner("Initialising …"):
    df = load_data()

model = get_model(len(df))
if not model.trained:
    with st.spinner("Training AI risk model …"):
        model.train(df)

# ══════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("""
    <div style="padding:6px 0 14px">
      <div style="font-size:1rem;font-weight:900;letter-spacing:-.025em;
           background:linear-gradient(135deg,#ff5252,#ff6d00,#ffd600);
           -webkit-background-clip:text;-webkit-text-fill-color:transparent;line-height:1.2;">
        🚨 Road Safety Intel
      </div>
      <div style="font-size:.66rem;color:#546e7a;margin-top:3px;
           font-family:'JetBrains Mono',monospace;letter-spacing:.04em;">
        v4.0 · MORTH · India
      </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div style="font-size:.62rem;font-weight:700;letter-spacing:.14em;text-transform:uppercase;color:#546e7a;padding:8px 0 5px;border-top:1px solid #1e2640;font-family:\'JetBrains Mono\',monospace;">Data Filters</div>', unsafe_allow_html=True)

    all_states = sorted(df["state"].unique())
    sel_states = st.multiselect("States", all_states, default=all_states[:6],
                                label_visibility="collapsed", placeholder="Select states …")
    years      = sorted(df["year"].unique())
    yr_range   = st.select_slider("Years", options=years, value=(min(years), max(years)),
                                  label_visibility="collapsed")
    sev_opts   = df["severity"].unique().tolist()
    sel_sev    = st.multiselect("Severity", sev_opts, default=sev_opts,
                                label_visibility="collapsed", placeholder="Severity …")
    road_opts  = df["road_type"].unique().tolist()
    sel_road   = st.multiselect("Road types", road_opts, default=road_opts,
                                label_visibility="collapsed", placeholder="Road types …")

    st.markdown('<div style="font-size:.62rem;font-weight:700;letter-spacing:.14em;text-transform:uppercase;color:#546e7a;padding:8px 0 5px;border-top:1px solid #1e2640;font-family:\'JetBrains Mono\',monospace;">Clustering</div>', unsafe_allow_html=True)
    algo = st.radio("Algo", ["DBSCAN","K-Means"], horizontal=True, label_visibility="collapsed")
    if algo == "DBSCAN":
        eps      = st.slider("ε (km)",       5, 100, 30, 5)
        min_samp = st.slider("Min samples",  2,  20,  5)
    else:
        n_clust  = st.slider("K clusters",   2,  30, 10)

    st.markdown('<div style="font-size:.62rem;font-weight:700;letter-spacing:.14em;text-transform:uppercase;color:#546e7a;padding:8px 0 5px;border-top:1px solid #1e2640;font-family:\'JetBrains Mono\',monospace;">Map Layers</div>', unsafe_allow_html=True)
    map_style     = st.selectbox("Tile", ["Dark","Light","Satellite","Terrain"],
                                 label_visibility="collapsed")
    show_heat     = st.checkbox("Heat layer",      value=True)
    show_clusters = st.checkbox("Cluster markers", value=True)
    show_black    = st.checkbox("Blackspot pins",  value=True)
    show_risk_ov  = st.checkbox("AI risk overlay", value=False)

    st.markdown("---")
    st.markdown(f"""
    <div style="font-size:.7rem;color:#546e7a;font-family:'JetBrains Mono',monospace;line-height:1.9;">
      <span style="display:inline-block;width:7px;height:7px;border-radius:50%;
            background:#00e676;box-shadow:0 0 6px #00e676;margin-right:6px;"></span>
      Model acc: {model.accuracy}%<br>
      <span style="display:inline-block;width:7px;height:7px;border-radius:50%;
            background:#ff6d00;box-shadow:0 0 6px #ff6d00;margin-right:6px;"></span>
      Records: {len(df):,}<br>
      <span style="display:inline-block;width:7px;height:7px;border-radius:50%;
            background:#00e5ff;box-shadow:0 0 6px #00e5ff;margin-right:6px;"></span>
      Features: 18+
    </div>
    """, unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# FILTER + CLUSTER
# ══════════════════════════════════════════════════════════════════════════════
if not sel_states: sel_states = all_states
if not sel_sev:    sel_sev    = sev_opts
if not sel_road:   sel_road   = road_opts

mask = (df["state"].isin(sel_states) & df["year"].between(*yr_range)
        & df["severity"].isin(sel_sev) & df["road_type"].isin(sel_road))
fdf  = df[mask].copy()
if fdf.empty:
    st.warning("No data for current filters. Adjust the sidebar selections."); st.stop()

if algo == "DBSCAN":
    labels = run_dbscan(fdf[["latitude","longitude"]].values, eps, min_samp)
else:
    labels = run_kmeans(fdf[["latitude","longitude"]].values, n_clust)
fdf["cluster"]    = labels
fdf["risk"]       = fdf.apply(lambda r: get_risk_level(r["severity"],r["fatalities"]),axis=1)
fdf["risk_score"] = model.predict_risk_score(fdf)

# ══════════════════════════════════════════════════════════════════════════════
# KPI STRIP
# ══════════════════════════════════════════════════════════════════════════════
total_acc  = len(fdf)
total_fat  = int(fdf["fatalities"].sum())
total_inj  = int(fdf["injuries"].sum())
fat_rate   = round(total_fat/total_acc*100,1) if total_acc else 0
avg_risk   = round(fdf["risk_score"].mean(),1)
econ_cr    = round(fdf["econ_cost_lakh"].sum()/100,1) if "econ_cost_lakh" in fdf.columns else 0
n_clusters = fdf[fdf["cluster"]!=-1]["cluster"].nunique() if algo=="DBSCAN" else n_clust

col_kpis = st.columns(7)
kpis = [
    ("Accidents",        format_number(total_acc),   "#ff6d00"),
    ("Fatalities",       format_number(total_fat),   "#e53935"),
    ("Injuries",         format_number(total_inj),   "#ffd600"),
    ("Fatality Rate",    f"{fat_rate}%",              "#f06292"),
    ("Avg Risk Score",   f"{avg_risk}/100",           "#7c4dff"),
    ("Est. Loss (₹)",    f"{econ_cr} Cr",             "#00e5ff"),
    ("Hotspot Clusters", str(n_clusters),             "#00e676"),
]
for col, (label, val, col_accent) in zip(col_kpis, kpis):
    col.markdown(kpi_card(label, val, color=col_accent), unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ── Alerts banner (always visible) ───────────────────────────────────────────
alerts = generate_alerts(fdf)
if alerts:
    with st.expander(f"🔔  {len(alerts)} Active Alert{'s' if len(alerts)>1 else ''}  — click to review",
                     expanded=False):
        for a in alerts:
            st.markdown(alert_card(a["title"], a["body"], a["level"]), unsafe_allow_html=True)

# ── AI Insights ───────────────────────────────────────────────────────────────
with st.expander("🧠  AI-Generated Insights", expanded=False):
    ins = generate_insights(fdf)
    c1, c2 = st.columns(2)
    for i, txt in enumerate(ins):
        (c1 if i%2==0 else c2).markdown(
            f'<div style="background:#111520;border-left:3px solid #ff6d00;'
            f'border-radius:0 8px 8px 0;padding:10px 14px;margin:4px 0;'
            f'font-size:.83rem;color:#b0bec5;line-height:1.5;">{txt}</div>',
            unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# TABS
# ══════════════════════════════════════════════════════════════════════════════
TABS = [
    "🗺️ Map",        "🤖 AI Predictor",    "⏰ Time & Weather",
    "🧭 Route",       "📈 Forecast",        "💰 Economic",
    "👥 Demographics","🔬 Infrastructure",   "🏆 Scorecard",
    "🚦 Corridors",   "🌙 Night Safety",     "🎯 Policy Sim",
    "📊 Compare",     "📄 Causes",           "🔴 Blackspots",
    "📥 Export",
]
tabs = st.tabs(TABS)

# helper: shared plotly layout
def ply(fig, h=320, t=36, legend=False):
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=0,r=0,t=t,b=0), height=h,
        font_family="Inter", font_color="#b0bec5", font_size=11,
        xaxis=dict(gridcolor="#1e2640", linecolor="#1e2640", zerolinecolor="#1e2640"),
        yaxis=dict(gridcolor="#1e2640", linecolor="#1e2640", zerolinecolor="#1e2640"),
        legend=dict(font_size=10, orientation="h", y=1.12) if legend else dict(font_size=10),
    )
    return fig

DISC = {"Fatal":"#e53935","Grievous":"#ff6d00","Simple":"#ffd600","Non-injury":"#00e5ff"}
SEQ  = ["#07090e","#161c2c","#ff6d00","#e53935"]

# ────────────────────────────────────────────────────────────────────────────
# TAB 0 — MAP
# ────────────────────────────────────────────────────────────────────────────
with tabs[0]:
    tile_urls = {
        "Dark":      "CartoDB dark_matter",
        "Light":     "CartoDB positron",
        "Satellite": "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        "Terrain":   "OpenTopoMap",
    }
    m = folium.Map(
        location=[fdf["latitude"].mean(), fdf["longitude"].mean()],
        zoom_start=5, tiles=tile_urls[map_style],
        attr="© Esri" if map_style=="Satellite" else "© OpenStreetMap",
        prefer_canvas=True,
    )
    if show_heat:
        HeatMap(fdf[["latitude","longitude","fatalities"]].values.tolist(),
                name="Heat", radius=18, blur=22,
                gradient=get_heatmap_gradient()).add_to(m)
    if show_risk_ov:
        samp = fdf.sample(min(1500, len(fdf)), random_state=1)
        for _, row in samp.iterrows():
            sc = row["risk_score"]
            c  = "#e53935" if sc>75 else "#ff6d00" if sc>50 else "#ffd600" if sc>25 else "#00e5ff"
            folium.CircleMarker([row["latitude"],row["longitude"]], radius=4,
                color=c, fill=True, fill_color=c, fill_opacity=.8,
                tooltip=f"Risk: {sc:.0f}/100 · {row['state']}").add_to(m)
    if show_clusters and not show_risk_ov:
        mc = MarkerCluster(name="Clusters")
        for _, row in fdf.sample(min(2000,len(fdf)), random_state=42).iterrows():
            c = severity_color(row["severity"])
            folium.CircleMarker([row["latitude"],row["longitude"]], radius=5,
                color=c, fill=True, fill_color=c, fill_opacity=.8,
                popup=folium.Popup(
                    f"<b>{row['state']}</b><br>"
                    f"Year: {row['year']}<br>Severity: {row['severity']}<br>"
                    f"Cause: {row.get('cause','—')}<br>Vehicle: {row.get('vehicle_type','—')}<br>"
                    f"Weather: {row.get('weather','—')}<br>"
                    f"Risk Score: <b>{row['risk_score']:.0f}/100</b>",
                    max_width=240),
                tooltip=f"{row['severity']} · {row['state']} · {row['risk_score']:.0f}",
            ).add_to(mc)
        mc.add_to(m)
    if show_black:
        bs_map = get_top_blackspots(fdf, 25)
        fg = folium.FeatureGroup(name="Blackspots")
        for _, r in bs_map.iterrows():
            folium.Marker([r["latitude"],r["longitude"]],
                icon=folium.Icon(color="red", icon="exclamation-sign", prefix="glyphicon"),
                popup=folium.Popup(
                    f"<b>⚠ BLACKSPOT</b><br>{r['state']}<br>"
                    f"Accidents: {int(r.get('cluster_count',1))}<br>"
                    f"Fatalities: {int(r['fatalities'])}<br>Risk: {r['risk']}",
                    max_width=200),
                tooltip=f"🔴 {r['state']}").add_to(fg)
        fg.add_to(m)
    folium.LayerControl(collapsed=False).add_to(m)
    folium.plugins.Fullscreen().add_to(m)
    folium.plugins.MeasureControl(position="bottomleft").add_to(m)
    st_folium(m, height=560, use_container_width=True)
    nc = fdf[fdf["cluster"]!=-1]["cluster"].nunique() if algo=="DBSCAN" else n_clust
    cap = (f"DBSCAN — {nc} clusters · {(fdf['cluster']==-1).sum()} noise pts · ε={eps}km · min_samples={min_samp}"
           if algo=="DBSCAN" else f"K-Means — {nc} clusters · {total_acc:,} points")
    st.caption(cap)

# ────────────────────────────────────────────────────────────────────────────
# TAB 1 — AI PREDICTOR
# ────────────────────────────────────────────────────────────────────────────
with tabs[1]:
    st.markdown(section_title("AI Risk Prediction Engine","🤖",
        "RandomForest · 120 trees · 18+ features · trained on all MORTH records"),
        unsafe_allow_html=True)
    col_l, col_r = st.columns([1.1, 1], gap="large")

    with col_l:
        fi = model.feature_importance()
        if not fi.empty:
            fig_fi = px.bar(fi.head(14), x="Importance", y="Feature", orientation="h",
                color="Importance", color_continuous_scale=SEQ, template="plotly_dark",
                title="Feature Importances")
            ply(fig_fi, h=360, t=36)
            fig_fi.update_layout(coloraxis_showscale=False,
                yaxis=dict(autorange="reversed", gridcolor="#1e2640"))
            st.plotly_chart(fig_fi, use_container_width=True)

        fig_dist = px.histogram(fdf, x="risk_score", color="severity", nbins=40,
            color_discrete_map=DISC, template="plotly_dark", barmode="stack",
            title="Risk Score Distribution", labels={"risk_score":"Score (0–100)"})
        ply(fig_dist, h=230, t=36, legend=True)
        st.plotly_chart(fig_dist, use_container_width=True)

    with col_r:
        st.markdown(f"""
        <div style="background:var(--s1);border:1px solid var(--b1);border-radius:12px;
             padding:18px 20px;margin-bottom:16px;">
          <div style="display:flex;gap:24px;flex-wrap:wrap;">
            <div>
              <div style="font-size:.62rem;color:var(--t4);letter-spacing:.1em;
                   text-transform:uppercase;font-family:'JetBrains Mono',monospace;">Accuracy</div>
              <div style="font-family:'JetBrains Mono',monospace;font-size:1.7rem;
                   font-weight:600;color:#00e676;">{model.accuracy}%</div>
            </div>
            <div>
              <div style="font-size:.62rem;color:var(--t4);letter-spacing:.1em;
                   text-transform:uppercase;font-family:'JetBrains Mono',monospace;">Train Size</div>
              <div style="font-family:'JetBrains Mono',monospace;font-size:1.7rem;
                   font-weight:600;color:#00e5ff;">{int(len(df)*.8):,}</div>
            </div>
            <div>
              <div style="font-size:.62rem;color:var(--t4);letter-spacing:.1em;
                   text-transform:uppercase;font-family:'JetBrains Mono',monospace;">Classes</div>
              <div style="font-family:'JetBrains Mono',monospace;font-size:1.7rem;
                   font-weight:600;color:#ffd600;">4</div>
            </div>
          </div>
          <div style="margin-top:12px;height:4px;border-radius:2px;overflow:hidden;
               background:var(--b1);">
            <div style="width:{model.accuracy}%;height:100%;
                 background:linear-gradient(90deg,#e53935,#ff6d00,#00e676);"></div>
          </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("**Scenario Risk Predictor**")
        p_state   = st.selectbox("State", sorted(df["state"].unique()), key="ps")
        p1,p2     = st.columns(2)
        p_road    = p1.selectbox("Road Type", df["road_type"].unique().tolist(), key="pr")
        p_weather = p2.selectbox("Weather",   df["weather"].unique().tolist(),   key="pw")
        p3,p4     = st.columns(2)
        p_cause   = p3.selectbox("Cause",   df["cause"].unique().tolist(),       key="pc")
        p_vehicle = p4.selectbox("Vehicle", df["vehicle_type"].unique().tolist(),key="pv")
        p5,p6,p7,p8 = st.columns(4)
        p_dow   = p5.selectbox("Day",["Mon","Tue","Wed","Thu","Fri","Sat","Sun"],key="pd")
        p_month = p6.number_input("Month",1,12,6,    key="pmo")
        p_hour  = p7.number_input("Hour", 0,23,18,   key="ph")
        p_year  = p8.number_input("Year",2018,2030,2024,key="py")
        plat,plon = STATE_COORDS.get(p_state,(20.0,78.0))

        if st.button("🔮  Predict Risk Score", use_container_width=True):
            res   = model.predict_single(p_state,p_road,p_weather,p_cause,
                                          p_vehicle,p_dow,p_year,p_month,p_hour,plat,plon)
            score = res["score"]; sev = res["severity"]; conf = res["confidence"]
            if score>=75:   rc,rl="var(--red)","CRITICAL RISK"
            elif score>=50: rc,rl="var(--orange)","HIGH RISK"
            elif score>=25: rc,rl="var(--yellow)","MEDIUM RISK"
            else:           rc,rl="var(--green)","LOW RISK"
            st.markdown(f"""
            <div style="background:var(--s1);border:2px solid {rc}44;border-radius:14px;
                 padding:22px;text-align:center;margin-top:8px;">
              <div style="font-family:'JetBrains Mono',monospace;font-size:4rem;
                   font-weight:700;color:{rc};line-height:1;">{score:.0f}</div>
              <div style="font-size:.9rem;font-weight:800;color:{rc};
                   letter-spacing:.08em;margin:6px 0;">{rl}</div>
              <div style="background:var(--b1);border-radius:6px;height:6px;
                   margin:12px auto;width:80%;overflow:hidden;">
                <div style="width:{score}%;height:100%;border-radius:6px;
                     background:linear-gradient(90deg,{rc},{rc}88);"></div>
              </div>
              <div style="color:var(--t3);font-size:.82rem;">
                Predicted: <b style="color:var(--t1);">{sev}</b>
                &nbsp;·&nbsp; Confidence: <b style="color:var(--t1);">{conf}%</b>
              </div>
            </div>
            """, unsafe_allow_html=True)

# ────────────────────────────────────────────────────────────────────────────
# TAB 2 — TIME & WEATHER
# ────────────────────────────────────────────────────────────────────────────
with tabs[2]:
    st.markdown(section_title("Temporal & Meteorological Analysis","⏰"), unsafe_allow_html=True)
    tc1,tc2 = st.columns(2)
    with tc1:
        hg = fdf.groupby("hour").agg(acc=("fatalities","count"),fat=("fatalities","sum")).reset_index()
        fig_pol = go.Figure(go.Barpolar(
            r=hg["acc"], theta=hg["hour"]*15, width=15,
            marker_color=hg["acc"],
            marker_colorscale=["#111520","#ff6d00","#e53935"],
            marker_line_width=0, customdata=hg["hour"],
            hovertemplate="<b>%{customdata}:00</b><br>Accidents: %{r}<extra></extra>",
        ))
        fig_pol.update_layout(title="Accidents by Hour",
            polar=dict(bgcolor="rgba(0,0,0,0)",
                angularaxis=dict(tickmode="array",tickvals=list(range(0,360,30)),
                    ticktext=[f"{h:02d}:00" for h in range(0,24,2)],
                    direction="clockwise",rotation=90,
                    gridcolor="#1e2640",linecolor="#1e2640",
                    tickfont=dict(color="#546e7a",size=8)),
                radialaxis=dict(showticklabels=False,gridcolor="#1e2640")),
            paper_bgcolor="rgba(0,0,0,0)", font_family="Inter",
            font_color="#b0bec5", margin=dict(l=0,r=0,t=42,b=0), height=340)
        st.plotly_chart(fig_pol, use_container_width=True)
    with tc2:
        DOW = ["Mon","Tue","Wed","Thu","Fri","Sat","Sun"]
        dh  = fdf.groupby(["day_of_week","hour"]).size().reset_index(name="c")
        dh["day_of_week"] = pd.Categorical(dh["day_of_week"],DOW,ordered=True)
        dhp = dh.pivot(index="day_of_week",columns="hour",values="c").fillna(0).reindex(DOW)
        fig_dh = px.imshow(dhp, color_continuous_scale=["#07090e","#ff6d00","#e53935"],
            template="plotly_dark", aspect="auto",
            labels=dict(x="Hour",y="",color="Accidents"), title="Day × Hour Heatmap")
        ply(fig_dh, h=340, t=42)
        fig_dh.update_layout(font_family="JetBrains Mono", font_size=9)
        st.plotly_chart(fig_dh, use_container_width=True)

    wc1,wc2 = st.columns(2)
    with wc1:
        wg = fdf.groupby("weather").agg(acc=("fatalities","count"),fat=("fatalities","sum")).reset_index()
        fig_wx = px.bar(wg.sort_values("acc",ascending=True), x="acc", y="weather",
            orientation="h", color="fat", color_continuous_scale=SEQ,
            template="plotly_dark", title="By Weather Condition",
            labels={"acc":"Accidents","weather":""})
        ply(fig_wx, h=290, t=42)
        fig_wx.update_layout(coloraxis_showscale=False)
        st.plotly_chart(fig_wx, use_container_width=True)
    with wc2:
        MN = {1:"Jan",2:"Feb",3:"Mar",4:"Apr",5:"May",6:"Jun",
              7:"Jul",8:"Aug",9:"Sep",10:"Oct",11:"Nov",12:"Dec"}
        mg = fdf.groupby("month").agg(acc=("fatalities","count"),fat=("fatalities","sum")).reset_index()
        mg["mn"] = mg["month"].map(MN)
        fig_mo = go.Figure()
        fig_mo.add_trace(go.Bar(x=mg["mn"],y=mg["acc"],name="Accidents",
            marker_color="#ff6d00",opacity=.85,marker_line_width=0))
        fig_mo.add_trace(go.Scatter(x=mg["mn"],y=mg["fat"],name="Fatalities",
            mode="lines+markers",line=dict(color="#e53935",width=2.5),marker_size=7))
        fig_mo.update_layout(title="Monthly Pattern")
        ply(fig_mo, h=290, t=42, legend=True)
        st.plotly_chart(fig_mo, use_container_width=True)

    ph  = int(hg.loc[hg["acc"].idxmax(),"hour"])
    spd = int(hg.loc[hg["acc"].idxmin(),"hour"])
    mpd = fdf["day_of_week"].value_counts().index[0]
    mn_pct = round(fdf[fdf["month"].between(6,9)].shape[0]/len(fdf)*100,1)
    nt_pct = round(((fdf["hour"]>=20)|(fdf["hour"]<=5)).mean()*100,1)
    st.info(f"⏰ Peak: **{ph:02d}:00** · Safest: **{spd:02d}:00** · Worst day: **{mpd}** · Monsoon: **{mn_pct}%** · Night: **{nt_pct}%**")

# ────────────────────────────────────────────────────────────────────────────
# TAB 3 — ROUTE SAFETY
# ────────────────────────────────────────────────────────────────────────────
with tabs[3]:
    st.markdown(section_title("Route Safety Scorer","🧭","A → B across 25 major Indian cities"), unsafe_allow_html=True)
    city_list = sorted(INDIA_CITIES.keys())
    rc1,rc2,rc3 = st.columns([2,2,1])
    origin = rc1.selectbox("Origin",      city_list, index=city_list.index("Delhi"),  key="rto")
    dest   = rc2.selectbox("Destination", city_list, index=city_list.index("Mumbai"), key="rtd")
    radius = rc3.slider("Radius (km)", 10, 80, 35, key="rtr")

    if st.button("🔍  Analyse Route", use_container_width=True, key="rt_btn"):
        if origin == dest:
            st.warning("Choose different cities.")
        else:
            with st.spinner("Scoring route …"):
                rr = score_route(fdf, origin, dest, radius_km=radius)
            if not rr:
                st.error("Route could not be scored.")
            else:
                gc = rr["grade_color"]
                st.markdown(f"""
                <div style="background:{gc}10;border:2px solid {gc}33;border-radius:14px;
                     padding:20px 26px;display:flex;align-items:center;gap:22px;margin-bottom:14px;">
                  <div style="font-family:'JetBrains Mono',monospace;font-size:3.5rem;
                       font-weight:700;color:{gc};line-height:1;min-width:80px;text-align:center;">
                    {rr['safety_score']:.0f}
                  </div>
                  <div style="flex:1;">
                    <div style="font-size:1.1rem;font-weight:800;color:{gc};">{rr['grade']}</div>
                    <div style="color:var(--t4);font-size:.82rem;margin-top:3px;">
                      {rr['origin']} → {rr['destination']} &nbsp;·&nbsp; {rr['total_km']} km
                    </div>
                    <div style="margin-top:10px;height:4px;border-radius:2px;
                         background:var(--b1);width:200px;overflow:hidden;">
                      <div style="width:{rr['safety_score']}%;height:100%;
                           background:{gc};border-radius:2px;"></div>
                    </div>
                  </div>
                  <div style="display:flex;gap:20px;margin-left:auto;">
                    <div style="text-align:center;">
                      <div style="font-size:.6rem;color:var(--t4);letter-spacing:.1em;text-transform:uppercase;font-family:'JetBrains Mono',monospace;">Accidents</div>
                      <div style="font-family:'JetBrains Mono',monospace;font-size:1.4rem;font-weight:600;color:#ff6d00;">{rr['total_accidents']:,}</div>
                    </div>
                    <div style="text-align:center;">
                      <div style="font-size:.6rem;color:var(--t4);letter-spacing:.1em;text-transform:uppercase;font-family:'JetBrains Mono',monospace;">Fatalities</div>
                      <div style="font-family:'JetBrains Mono',monospace;font-size:1.4rem;font-weight:600;color:#e53935;">{rr['total_fatalities']:,}</div>
                    </div>
                    <div style="text-align:center;">
                      <div style="font-size:.6rem;color:var(--t4);letter-spacing:.1em;text-transform:uppercase;font-family:'JetBrains Mono',monospace;">Injuries</div>
                      <div style="font-family:'JetBrains Mono',monospace;font-size:1.4rem;font-weight:600;color:#ffd600;">{rr['total_injuries']:,}</div>
                    </div>
                  </div>
                </div>
                """, unsafe_allow_html=True)

                lat1,lon1 = INDIA_CITIES[origin]; lat2,lon2 = INDIA_CITIES[dest]
                rm = folium.Map(location=[(lat1+lat2)/2,(lon1+lon2)/2], zoom_start=5,
                    tiles="CartoDB dark_matter", attr="© OSM", prefer_canvas=True)
                folium.PolyLine(rr["waypoints"], color="#00e5ff", weight=3.5, opacity=.9,
                    tooltip=f"{origin} → {dest}").add_to(rm)
                folium.Marker([lat1,lon1], icon=folium.Icon(color="green",icon="play",prefix="fa"),
                    tooltip=f"🟢 {origin}").add_to(rm)
                folium.Marker([lat2,lon2], icon=folium.Icon(color="red",icon="flag",prefix="fa"),
                    tooltip=f"🔴 {dest}").add_to(rm)
                seg_df = rr["segments"]
                for _, seg in seg_df.iterrows():
                    if seg["accidents"] > 0:
                        rn  = min(seg["accidents"]/max(seg_df["accidents"].max(),1),1)
                        col = f"rgb({int(229+rn*26)},{int(57*(1-rn))},{int(53*(1-rn))})"
                        folium.CircleMarker([seg["lat"],seg["lon"]], radius=5+rn*9,
                            color=col,fill=True,fill_color=col,fill_opacity=.8,
                            tooltip=f"{int(seg['accidents'])} acc · {int(seg['fatalities'])} fatal").add_to(rm)
                st_folium(rm, height=360, use_container_width=True)
                rmc1,rmc2 = st.columns(2)
                with rmc1:
                    fig_seg = px.area(seg_df.reset_index(), x="index", y="accidents",
                        template="plotly_dark", title="Accidents per Segment",
                        color_discrete_sequence=["#ff6d00"],
                        labels={"index":"Segment","accidents":"Accidents"})
                    fig_seg.add_scatter(x=seg_df.index, y=seg_df["fatalities"],
                        mode="lines", name="Fatalities", line=dict(color="#e53935",width=2,dash="dot"))
                    ply(fig_seg, h=260, t=36, legend=True)
                    st.plotly_chart(fig_seg, use_container_width=True)
                with rmc2:
                    if rr["cause_breakdown"]:
                        fig_rc = px.pie(
                            names=list(rr["cause_breakdown"].keys()),
                            values=list(rr["cause_breakdown"].values()),
                            hole=.52, template="plotly_dark", title="Causes on Route",
                            color_discrete_sequence=["#e53935","#ff6d00","#ffd600","#00e5ff","#7c4dff","#00e676"])
                        ply(fig_rc, h=260, t=36)
                        st.plotly_chart(fig_rc, use_container_width=True)
    else:
        st.info("Choose origin & destination, then click **Analyse Route**.")

# ────────────────────────────────────────────────────────────────────────────
# TAB 4 — FORECAST
# ────────────────────────────────────────────────────────────────────────────
with tabs[4]:
    st.markdown(section_title("Predictive Forecasting","📈","Polynomial regression · accident & fatality projections"), unsafe_allow_html=True)
    fc1,fc2 = st.columns([4,1])
    with fc2:
        yrs = st.slider("Forecast years", 1, 5, 3, key="fcy")
    with fc1:
        fcd = forecast_accidents(fdf, yrs)
        if not fcd.empty:
            fig_fc = go.Figure()
            h = fcd[fcd["type"]=="Actual"]; p = fcd[fcd["type"]=="Forecast"]
            fig_fc.add_trace(go.Scatter(x=h["year"],y=h["count"],name="Historical",
                mode="markers+lines",line=dict(color="#00e5ff",width=2.5),marker_size=8))
            fig_fc.add_trace(go.Scatter(x=fcd["year"],y=fcd["fitted"],name="Fitted trend",
                mode="lines",line=dict(color="#ff6d00",width=2,dash="dot")))
            fig_fc.add_trace(go.Scatter(x=p["year"],y=p["fitted"],name="Forecast",
                mode="markers+lines",line=dict(color="#e53935",width=2.5,dash="dash"),
                marker=dict(size=10,symbol="diamond"),
                error_y=dict(type="percent",value=12,color="#e5393540")))
            fig_fc.update_layout(title="Accident Count Forecast")
            ply(fig_fc, h=300, t=36, legend=True)
            st.plotly_chart(fig_fc, use_container_width=True)

    ffd = fatality_forecast(fdf, yrs)
    if not ffd.empty:
        fh = ffd[ffd["type"]=="Actual"]; fp = ffd[ffd["type"]=="Forecast"]
        fig_ff = go.Figure()
        fig_ff.add_trace(go.Bar(x=fh["year"],y=fh["fatalities"],name="Historical",
            marker_color="#e53935",opacity=.85,marker_line_width=0))
        fig_ff.add_trace(go.Bar(x=fp["year"],y=fp["fatalities"],name="Forecast",
            marker_color="#ff6d00",opacity=.75,marker_line_width=0))
        fig_ff.update_layout(title="Fatality Forecast", barmode="group")
        ply(fig_ff, h=280, t=36, legend=True)
        st.plotly_chart(fig_ff, use_container_width=True)

    if not fcd.empty:
        last_h = fcd[fcd["type"]=="Actual"]["count"].iloc[-1]
        last_p = fcd[fcd["type"]=="Forecast"]["fitted"].iloc[-1]
        delta  = round((last_p-last_h)/last_h*100,1) if last_h else 0
        st.info(f"{'📈' if delta>0 else '📉'} Accidents projected to change **{delta:+.1f}%** over {yrs} year(s). (±12% confidence band)")

# ────────────────────────────────────────────────────────────────────────────
# TAB 5 — ECONOMIC IMPACT
# ────────────────────────────────────────────────────────────────────────────
with tabs[5]:
    st.markdown(section_title("Economic Cost Analysis","💰","Estimated losses based on MORTH cost-per-crash benchmarks"), unsafe_allow_html=True)
    eco = economic_impact(fdf)
    e1,e2,e3 = st.columns(3)
    e1.markdown(kpi_card("Total Estimated Loss",f"₹{eco['total_crores']} Cr",color="#e53935"), unsafe_allow_html=True)
    e2.markdown(kpi_card("Avg Cost / Accident",f"₹{round(eco['total_crores']*100/total_acc,1)}L",color="#ff6d00"), unsafe_allow_html=True)
    e3.markdown(kpi_card("Fatal Accident Cost","₹25L / incident","MORTH benchmark",color="#ffd600"), unsafe_allow_html=True)
    st.markdown("<br>",unsafe_allow_html=True)
    ec1,ec2 = st.columns(2)
    with ec1:
        fig_es = px.bar(eco["by_state"].head(15).sort_values("cost_lakh"),
            x="cost_lakh",y="state",orientation="h",color="cost_lakh",
            color_continuous_scale=SEQ,template="plotly_dark",
            title="Economic Loss by State (₹ Lakh)",labels={"cost_lakh":"₹ Lakh","state":""})
        ply(fig_es,h=400,t=36)
        fig_es.update_layout(coloraxis_showscale=False)
        st.plotly_chart(fig_es,use_container_width=True)
    with ec2:
        fig_esev = px.pie(eco["by_severity"],names="severity",values="cost_lakh",hole=.52,
            color="severity",template="plotly_dark",title="Cost Share by Severity",
            color_discrete_map=DISC)
        ply(fig_esev,h=260,t=36)
        st.plotly_chart(fig_esev,use_container_width=True)
        fig_ey = px.area(eco["by_year"],x="year",y="cost_lakh",
            template="plotly_dark",title="Economic Loss Over Years",
            color_discrete_sequence=["#e53935"],labels={"cost_lakh":"₹ Lakh"})
        fig_ey.update_traces(fill="tozeroy",line_width=2.5)
        ply(fig_ey,h=230,t=36)
        st.plotly_chart(fig_ey,use_container_width=True)

# ────────────────────────────────────────────────────────────────────────────
# TAB 6 — DEMOGRAPHICS
# ────────────────────────────────────────────────────────────────────────────
with tabs[6]:
    st.markdown(section_title("Demographic Risk Profiling","👥"), unsafe_allow_html=True)
    dem = demographic_analysis(fdf)
    dc1,dc2 = st.columns(2)
    with dc1:
        if "age_severity" in dem:
            AGE_ORDER = ["18-25","26-35","36-45","46-55","56-65","65+","Unknown"]
            ag = dem["age_severity"].copy()
            ag["age_group"] = pd.Categorical(ag["age_group"],AGE_ORDER,ordered=True)
            fig_ag = px.bar(ag.sort_values("age_group"),x="age_group",y="count",color="severity",
                color_discrete_map=DISC,template="plotly_dark",barmode="stack",
                title="Accidents by Age Group",labels={"age_group":"Age Group","count":"Accidents"})
            ply(fig_ag,h=320,t=36,legend=True)
            st.plotly_chart(fig_ag,use_container_width=True)
    with dc2:
        if "gender_severity" in dem:
            fig_gd = px.bar(dem["gender_severity"],x="gender",y="count",color="severity",
                color_discrete_map=DISC,template="plotly_dark",barmode="group",
                title="Accidents by Gender",labels={"gender":"Gender","count":"Accidents"})
            ply(fig_gd,h=320,t=36,legend=True)
            st.plotly_chart(fig_gd,use_container_width=True)

    if "age_total" in dem:
        ag_tot = dem["age_total"]
        ag_fat = dem["age_severity"][dem["age_severity"]["severity"]=="Fatal"].groupby("age_group")["count"].sum().reset_index(name="fatal")
        merged = ag_tot.merge(ag_fat,on="age_group",how="left").fillna(0)
        merged["fr"] = (merged["fatal"]/merged["count"]*100).round(1)
        merged["age_group"] = pd.Categorical(merged["age_group"],["18-25","26-35","36-45","46-55","56-65","65+","Unknown"],ordered=True)
        fig_afr = px.bar(merged.sort_values("age_group"),x="age_group",y="fr",
            color="fr",color_continuous_scale=SEQ,template="plotly_dark",
            title="Fatality Rate by Age Group (%)",labels={"fr":"Rate (%)","age_group":"Age"})
        ply(fig_afr,h=260,t=36)
        fig_afr.update_layout(coloraxis_showscale=False)
        st.plotly_chart(fig_afr,use_container_width=True)

# ────────────────────────────────────────────────────────────────────────────
# TAB 7 — INFRASTRUCTURE
# ────────────────────────────────────────────────────────────────────────────
with tabs[7]:
    st.markdown(section_title("Infrastructure & Environment Risk","🔬"), unsafe_allow_html=True)
    jra = junction_road_analysis(fdf)
    da1,da2 = st.columns(2)
    with da1:
        if "junction" in jra:
            fig_jt = px.bar(jra["junction"],x="fatality_rate",y="junction_type",orientation="h",
                color="accidents",color_continuous_scale=SEQ,template="plotly_dark",
                title="Fatality Rate by Junction Type (%)",labels={"fatality_rate":"Rate (%)","junction_type":""})
            ply(fig_jt,h=300,t=36)
            fig_jt.update_layout(coloraxis_showscale=False)
            st.plotly_chart(fig_jt,use_container_width=True)
    with da2:
        if "road_condition" in jra:
            fig_rc2 = px.bar(jra["road_condition"],x="road_condition",y="fatality_rate",
                color="accidents",color_continuous_scale=SEQ,template="plotly_dark",
                title="Fatality Rate by Road Condition",labels={"road_condition":"Condition","fatality_rate":"Rate (%)"})
            ply(fig_rc2,h=300,t=36)
            fig_rc2.update_layout(coloraxis_showscale=False)
            st.plotly_chart(fig_rc2,use_container_width=True)
    da3,da4 = st.columns(2)
    with da3:
        if "speed_limit" in jra:
            sl = jra["speed_limit"]
            fig_sl = go.Figure()
            fig_sl.add_trace(go.Bar(x=sl["speed_limit"].astype(str),y=sl["accidents"],
                name="Accidents",marker_color="#ff6d00",opacity=.85,marker_line_width=0))
            fig_sl.add_trace(go.Scatter(x=sl["speed_limit"].astype(str),y=sl["fatality_rate"],
                name="Fatality Rate %",mode="lines+markers",yaxis="y2",
                line=dict(color="#e53935",width=2.5),marker_size=8))
            fig_sl.update_layout(title="Speed Limit Analysis",
                yaxis2=dict(overlaying="y",side="right",showgrid=False,title="Rate %"))
            ply(fig_sl,h=300,t=36,legend=True)
            st.plotly_chart(fig_sl,use_container_width=True)
    with da4:
        if "light_condition" in jra:
            fig_lc = px.pie(jra["light_condition"],names="light_condition",values="accidents",
                hole=.5,template="plotly_dark",title="Accidents by Light Condition",
                color_discrete_sequence=["#ffd600","#7c4dff","#e53935","#00e5ff"])
            ply(fig_lc,h=300,t=36)
            st.plotly_chart(fig_lc,use_container_width=True)

# ────────────────────────────────────────────────────────────────────────────
# TAB 8 — STATE SCORECARD  (NEW)
# ────────────────────────────────────────────────────────────────────────────
with tabs[8]:
    st.markdown(section_title("State Safety Scorecard","🏆",
        "Composite A–F grade: fatality rate (35%) + volume (25%) + YoY trend (25%) + night share (15%)"),
        unsafe_allow_html=True)
    sc_df = state_scorecard(fdf)
    if not sc_df.empty:
        # Grade distribution
        gd_counts = sc_df["grade"].value_counts().reset_index()
        gd_counts.columns = ["grade","count"]
        gc1,gc2,gc3 = st.columns([1.4,1,1])
        with gc1:
            fig_sc = px.bar(sc_df.head(20),x="composite",y="state",orientation="h",
                color="grade",template="plotly_dark",
                color_discrete_map={"A":"#00e676","B":"#69f0ae","C":"#ffd600","D":"#ff6d00","F":"#e53935"},
                title="State Safety Scores",labels={"composite":"Score (0–100)","state":""})
            ply(fig_sc,h=480,t=36)
            fig_sc.update_layout(yaxis=dict(autorange="reversed"))
            st.plotly_chart(fig_sc,use_container_width=True)
        with gc2:
            fig_gd = px.pie(gd_counts,names="grade",values="count",hole=.55,
                template="plotly_dark",title="Grade Distribution",
                color="grade",
                color_discrete_map={"A":"#00e676","B":"#69f0ae","C":"#ffd600","D":"#ff6d00","F":"#e53935"})
            ply(fig_gd,h=280,t=36)
            st.plotly_chart(fig_gd,use_container_width=True)

            # Top 5 and Bottom 5
            st.markdown("**Top 5 Safest**")
            for _, r in sc_df.head(5).iterrows():
                st.markdown(
                    f'<div style="display:flex;justify-content:space-between;padding:5px 0;'
                    f'border-bottom:1px solid #1e2640;font-size:.82rem;">'
                    f'<span style="color:#b0bec5;">{r["state"]}</span>'
                    f'<span style="font-family:\'JetBrains Mono\',monospace;color:{r["grade_color"]};">'
                    f'{r["grade"]} · {r["composite"]}</span></div>',
                    unsafe_allow_html=True)

        with gc3:
            st.markdown("**Bottom 5 (Need Attention)**")
            for _, r in sc_df.tail(5).iterrows():
                st.markdown(
                    f'<div style="display:flex;justify-content:space-between;padding:5px 0;'
                    f'border-bottom:1px solid #1e2640;font-size:.82rem;">'
                    f'<span style="color:#b0bec5;">{r["state"]}</span>'
                    f'<span style="font-family:\'JetBrains Mono\',monospace;color:{r["grade_color"]};">'
                    f'{r["grade"]} · {r["composite"]}</span></div>',
                    unsafe_allow_html=True)

            st.markdown("<br>",unsafe_allow_html=True)
            fig_sc2 = px.scatter(sc_df,x="fatality_rate",y="composite",color="grade",
                template="plotly_dark",title="Score vs Fatality Rate",
                color_discrete_map={"A":"#00e676","B":"#69f0ae","C":"#ffd600","D":"#ff6d00","F":"#e53935"},
                hover_data={"state":True,"accidents":True},
                labels={"fatality_rate":"Fatality Rate (%)","composite":"Score"})
            ply(fig_sc2,h=280,t=36)
            st.plotly_chart(fig_sc2,use_container_width=True)

        st.dataframe(sc_df[["state","grade","composite","fatality_rate","accidents","fatalities","yoy_slope"]].rename(
            columns={"composite":"Score","fatality_rate":"Fatal Rate (%)","yoy_slope":"YoY Slope"}),
            use_container_width=True, hide_index=True,
            column_config={
                "grade":   st.column_config.TextColumn("Grade"),
                "Score":   st.column_config.ProgressColumn("Score",min_value=0,max_value=100,format="%.1f"),
                "Fatal Rate (%)": st.column_config.NumberColumn(format="%.1f%%"),
            })

# ────────────────────────────────────────────────────────────────────────────
# TAB 9 — CORRIDORS  (NEW)
# ────────────────────────────────────────────────────────────────────────────
with tabs[9]:
    st.markdown(section_title("Corridor Danger Analysis","🚦",
        "Road type × state danger index = fatalities×3 + injuries×1 + accidents×0.5"),
        unsafe_allow_html=True)
    top_n_corr = st.slider("Top corridors", 5, 30, 15, key="corr_n")
    cor_df = corridor_analysis(fdf, top_n=top_n_corr)
    if not cor_df.empty:
        cc1,cc2 = st.columns(2)
        with cc1:
            fig_cor = px.bar(cor_df,x="danger_index",
                y=cor_df["road_type"]+" · "+cor_df["state"],
                orientation="h",color="fatality_rate",
                color_continuous_scale=SEQ,template="plotly_dark",
                title="Top Danger Corridors (Danger Index)",
                labels={"y":"Corridor","danger_index":"Danger Index"})
            ply(fig_cor,h=480,t=36)
            fig_cor.update_layout(coloraxis_showscale=True,
                coloraxis_colorbar=dict(title="Fatal Rate%",thickness=10))
            st.plotly_chart(fig_cor,use_container_width=True)
        with cc2:
            fig_cor2 = px.scatter(cor_df,x="accidents",y="fatalities",
                size="danger_index",color="road_type",
                template="plotly_dark",title="Accidents vs Fatalities (bubble=danger)",
                hover_data={"state":True,"road_type":True,"danger_index":True},
                color_discrete_sequence=["#e53935","#ff6d00","#ffd600","#00e5ff","#7c4dff"])
            ply(fig_cor2,h=340,t=36)
            st.plotly_chart(fig_cor2,use_container_width=True)

            fig_cor3 = px.bar(cor_df.groupby("road_type")["danger_index"].sum().reset_index().sort_values("danger_index"),
                x="danger_index",y="road_type",orientation="h",
                color="danger_index",color_continuous_scale=SEQ,template="plotly_dark",
                title="Total Danger by Road Type",labels={"danger_index":"Danger Index","road_type":""})
            ply(fig_cor3,h=260,t=36)
            fig_cor3.update_layout(coloraxis_showscale=False)
            st.plotly_chart(fig_cor3,use_container_width=True)

        st.dataframe(cor_df.reset_index(drop=True), use_container_width=True, hide_index=True,
            column_config={
                "danger_index":  st.column_config.ProgressColumn("Danger Index",min_value=0,
                    max_value=float(cor_df["danger_index"].max()+1),format="%.0f"),
                "fatality_rate": st.column_config.NumberColumn("Fatality Rate %",format="%.1f%%"),
            })

# ────────────────────────────────────────────────────────────────────────────
# TAB 10 — NIGHT SAFETY  (NEW)
# ────────────────────────────────────────────────────────────────────────────
with tabs[10]:
    st.markdown(section_title("Night Safety Deep-Dive","🌙",
        "Night (20:00–06:00) vs Day — fatality rates, causes, road types"),
        unsafe_allow_html=True)
    ns = night_safety_analysis(fdf)
    if ns:
        summary = ns["summary"]
        nc1,nc2 = st.columns(2)
        with nc1:
            for _, r in summary.iterrows():
                col = "#e53935" if "Night" in r["period"] else "#00e5ff"
                st.markdown(kpi_card(r["period"],
                    f"{int(r['accidents']):,} accidents",
                    f"Fatality rate: {r['fatality_rate']}% · Deaths: {int(r['fatalities']):,}",
                    color=col), unsafe_allow_html=True)

        with nc2:
            fig_ns = px.bar(summary,x="period",y=["accidents","fatalities"],
                template="plotly_dark",barmode="group",title="Day vs Night — Accidents & Fatalities",
                color_discrete_sequence=["#ff6d00","#e53935"])
            ply(fig_ns,h=220,t=36,legend=True)
            st.plotly_chart(fig_ns,use_container_width=True)

        # Hourly fatality rate
        hr = ns["hourly"]
        fig_hr = go.Figure()
        fig_hr.add_trace(go.Bar(x=hr["hour"],y=hr["accidents"],name="Accidents",
            marker_color="#ff6d00",opacity=.7,marker_line_width=0))
        fig_hr.add_trace(go.Scatter(x=hr["hour"],y=hr["fatality_rate"],name="Fatality Rate %",
            mode="lines+markers",yaxis="y2",line=dict(color="#e53935",width=2.5),marker_size=7))
        fig_hr.add_vrect(x0=20,x1=24,fillcolor="#e5393515",line_width=0,annotation_text="Night")
        fig_hr.add_vrect(x0=0,x1=6, fillcolor="#e5393515",line_width=0)
        fig_hr.update_layout(title="Hourly Accidents & Fatality Rate",
            yaxis2=dict(overlaying="y",side="right",showgrid=False,title="Fatal Rate %"))
        ply(fig_hr,h=300,t=36,legend=True)
        st.plotly_chart(fig_hr,use_container_width=True)

        # Road type × period
        rp = ns["road_period"]
        fig_rp = px.bar(rp,x="road_type",y="accidents",color="period",barmode="group",
            template="plotly_dark",title="Road Type Accidents: Day vs Night",
            color_discrete_sequence=["#00e5ff","#e53935"],
            labels={"road_type":"Road Type","accidents":"Accidents"})
        ply(fig_rp,h=280,t=36,legend=True)
        st.plotly_chart(fig_rp,use_container_width=True)

        if isinstance(ns["cause_period"],pd.DataFrame) and not ns["cause_period"].empty:
            fig_cp = px.bar(ns["cause_period"],x="cause",y="count",color="period",
                barmode="group",template="plotly_dark",title="Causes: Day vs Night",
                color_discrete_sequence=["#00e5ff","#e53935"],
                labels={"cause":"Cause","count":"Accidents"})
            ply(fig_cp,h=280,t=36,legend=True)
            st.plotly_chart(fig_cp,use_container_width=True)

# ────────────────────────────────────────────────────────────────────────────
# TAB 11 — POLICY SIMULATOR  (NEW)
# ────────────────────────────────────────────────────────────────────────────
with tabs[11]:
    st.markdown(section_title("Policy Impact Simulator","🎯",
        "Simulate the effect of targeted road-safety interventions"),
        unsafe_allow_html=True)

    causes = df["cause"].unique().tolist() if "cause" in df.columns else []
    st.markdown("**Set intervention effectiveness for each cause (% accident reduction if fully enforced):**")

    interventions = {}
    cols_pol = st.columns(2)
    for i, cause in enumerate(causes):
        default_pct = {"Over-speeding":25,"Drunk Driving":20,"Jumping Red Light":15,
                       "Distracted Driving":18}.get(cause, 10)
        v = cols_pol[i%2].slider(
            f"{cause}",0,80,default_pct,5,
            help=CAUSE_INTERVENTIONS.get(cause,"Policy intervention"),
            key=f"pol_{i}")
        if v > 0:
            interventions[cause] = v

    if st.button("⚡  Run Simulation", use_container_width=True, key="pol_btn"):
        res = policy_simulator(fdf, interventions)
        if res:
            bl = res["baseline"]; pr = res["projected"]; sv = res["saved"]

            st.markdown(f"""
            <div style="display:grid;grid-template-columns:1fr 1fr 1fr;gap:12px;margin:12px 0;">
              <div style="background:#111520;border:1px solid #1e2640;border-radius:12px;padding:16px;">
                <div style="font-size:.65rem;color:#546e7a;letter-spacing:.1em;text-transform:uppercase;
                     font-family:'JetBrains Mono',monospace;margin-bottom:8px;">Baseline</div>
                <div style="font-family:'JetBrains Mono',monospace;font-size:1.5rem;color:#eceff4;">{bl['accidents']:,}</div>
                <div style="font-size:.78rem;color:#b0bec5;">accidents · {bl['fatalities']:,} deaths</div>
              </div>
              <div style="background:#111520;border:2px solid #00e67644;border-radius:12px;padding:16px;">
                <div style="font-size:.65rem;color:#00e676;letter-spacing:.1em;text-transform:uppercase;
                     font-family:'JetBrains Mono',monospace;margin-bottom:8px;">After Intervention</div>
                <div style="font-family:'JetBrains Mono',monospace;font-size:1.5rem;color:#00e676;">{pr['accidents']:,}</div>
                <div style="font-size:.78rem;color:#b0bec5;">accidents · {pr['fatalities']:,} deaths</div>
              </div>
              <div style="background:#111520;border:1px solid #1e2640;border-radius:12px;padding:16px;">
                <div style="font-size:.65rem;color:#ffd600;letter-spacing:.1em;text-transform:uppercase;
                     font-family:'JetBrains Mono',monospace;margin-bottom:8px;">Lives Saved</div>
                <div style="font-family:'JetBrains Mono',monospace;font-size:1.5rem;color:#ffd600;">{sv['fatalities']:,}</div>
                <div style="font-size:.78rem;color:#b0bec5;">deaths prevented · ₹{sv['eco_cr']} Cr saved</div>
              </div>
            </div>
            """, unsafe_allow_html=True)

            st.success(f"✅ Total projected reduction: **{res['pct_reduction']}%** of accidents")

            if not res["breakdown"].empty:
                bd = res["breakdown"]
                fig_bd = px.bar(bd.sort_values("accidents_saved"),
                    x="accidents_saved", y="cause", orientation="h",
                    color="fatalities_saved",
                    color_continuous_scale=["#111520","#ffd600","#00e676"],
                    template="plotly_dark", title="Accidents Saved per Intervention",
                    labels={"accidents_saved":"Accidents Saved","cause":""})
                ply(fig_bd,h=320,t=36)
                fig_bd.update_layout(coloraxis_colorbar=dict(title="Deaths Saved",thickness=10))
                st.plotly_chart(fig_bd,use_container_width=True)

                st.dataframe(bd[["cause","intervention","reduction_pct","accidents_saved",
                                  "fatalities_saved","cost_saving_cr"]].rename(
                    columns={"reduction_pct":"Red. %","accidents_saved":"Acc. Saved",
                             "fatalities_saved":"Deaths Saved","cost_saving_cr":"₹ Cr Saved"}),
                    use_container_width=True, hide_index=True)

# ────────────────────────────────────────────────────────────────────────────
# TAB 12 — COMPARE STATES
# ────────────────────────────────────────────────────────────────────────────
with tabs[12]:
    st.markdown(section_title("Head-to-Head State Comparison","📊"), unsafe_allow_html=True)
    cmp1,cmp2 = st.columns(2)
    state_a = cmp1.selectbox("State A", all_states, index=0,   key="cmp_a")
    state_b = cmp2.selectbox("State B", all_states, index=min(3,len(all_states)-1), key="cmp_b")

    if st.button("⚡  Compare", use_container_width=True, key="cmp_btn"):
        cr = state_comparison(fdf, state_a, state_b)
        a, b = cr["a"], cr["b"]
        if not a or not b:
            st.warning("One or both states have no data in current filters.")
        else:
            MN = {1:"Jan",2:"Feb",3:"Mar",4:"Apr",5:"May",6:"Jun",
                  7:"Jul",8:"Aug",9:"Sep",10:"Oct",11:"Nov",12:"Dec"}

            def render_cmp_card(d, title, col):
                fr = round(d["fatalities"]/d["accidents"]*100,1) if d["accidents"] else 0
                rows = [
                    ("Total Accidents",  f"{d['accidents']:,}"),
                    ("Fatalities",       f"{d['fatalities']:,}"),
                    ("Injuries",         f"{d['injuries']:,}"),
                    ("Fatality Rate",    f"{fr}%"),
                    ("Top Cause",        d["top_cause"]),
                    ("Top Road Type",    d["top_road"]),
                    ("Top Vehicle",      d["top_vehicle"]),
                    ("Worst Month",      MN.get(d["worst_month"],"—")),
                    ("Peak Hour",        f"{d['worst_hour']:02d}:00"),
                ]
                html = f"""
                <div style="background:var(--s1);border:1px solid var(--b2);
                     border-radius:12px;padding:18px 20px;">
                  <div style="font-size:1rem;font-weight:800;color:var(--red);
                       margin-bottom:12px;">{title}</div>
                """
                for lbl, val in rows:
                    html += stat_row(lbl, val)
                html += "</div>"
                col.markdown(html, unsafe_allow_html=True)

            cc1, cc2 = st.columns(2)
            render_cmp_card(a, state_a, cc1)
            render_cmp_card(b, state_b, cc2)

            yoy_df = (pd.DataFrame({"year":list(a["yoy"].keys()), state_a:list(a["yoy"].values())})
                        .merge(pd.DataFrame({"year":list(b["yoy"].keys()), state_b:list(b["yoy"].values())}),
                               on="year", how="outer").fillna(0))
            fig_yoy = go.Figure()
            fig_yoy.add_trace(go.Scatter(x=yoy_df["year"],y=yoy_df[state_a],name=state_a,
                mode="lines+markers",line=dict(color="#e53935",width=2.5),marker_size=8))
            fig_yoy.add_trace(go.Scatter(x=yoy_df["year"],y=yoy_df[state_b],name=state_b,
                mode="lines+markers",line=dict(color="#00e5ff",width=2.5),marker_size=8))
            fig_yoy.update_layout(title="Year-on-Year Comparison")
            ply(fig_yoy,h=280,t=36,legend=True)
            st.plotly_chart(fig_yoy,use_container_width=True)

            all_sevs = ["Fatal","Grievous","Simple","Non-injury"]
            ra = [a["sev_dist"].get(s,0) for s in all_sevs]
            rb = [b["sev_dist"].get(s,0) for s in all_sevs]
            mx = max(max(ra),max(rb),1)
            fig_rad = go.Figure()
            fig_rad.add_trace(go.Scatterpolar(
                r=[v/mx for v in ra]+[ra[0]/mx],theta=all_sevs+[all_sevs[0]],
                fill="toself",name=state_a,
                line=dict(color="#e53935",width=2),fillcolor="rgba(229,57,53,.15)"))
            fig_rad.add_trace(go.Scatterpolar(
                r=[v/mx for v in rb]+[rb[0]/mx],theta=all_sevs+[all_sevs[0]],
                fill="toself",name=state_b,
                line=dict(color="#00e5ff",width=2),fillcolor="rgba(0,229,255,.12)"))
            fig_rad.update_layout(title="Severity Radar",
                polar=dict(bgcolor="rgba(0,0,0,0)",
                    radialaxis=dict(visible=True,showticklabels=False,gridcolor="#1e2640"),
                    angularaxis=dict(gridcolor="#1e2640",tickfont=dict(color="#b0bec5"))),
                paper_bgcolor="rgba(0,0,0,0)",template="plotly_dark",
                margin=dict(l=0,r=0,t=42,b=0),height=300,
                font_family="Inter",font_color="#b0bec5")
            st.plotly_chart(fig_rad,use_container_width=True)
    else:
        st.info("Select two states and click **Compare**.")

# ────────────────────────────────────────────────────────────────────────────
# TAB 13 — CAUSES
# ────────────────────────────────────────────────────────────────────────────
with tabs[13]:
    st.markdown(section_title("Accident Cause & Vehicle Analysis","📄"), unsafe_allow_html=True)
    cac1,cac2 = st.columns(2)
    with cac1:
        cg = fdf.groupby("cause").agg(acc=("fatalities","count"),fat=("fatalities","sum")).reset_index()
        fig_cc = px.bar(cg.sort_values("acc",ascending=True),x="acc",y="cause",
            orientation="h",color="fat",color_continuous_scale=SEQ,template="plotly_dark",
            title="Accidents by Cause",labels={"acc":"Accidents","cause":""})
        ply(fig_cc,h=360,t=36)
        fig_cc.update_layout(coloraxis_showscale=False)
        st.plotly_chart(fig_cc,use_container_width=True)
    with cac2:
        vg = fdf.groupby("vehicle_type").size().reset_index(name="count")
        fig_vv = px.pie(vg,names="vehicle_type",values="count",hole=.52,
            template="plotly_dark",title="By Vehicle Type",
            color_discrete_sequence=["#e53935","#ff6d00","#ffd600","#00e5ff","#7c4dff","#00e676","#b0bec5"])
        ply(fig_vv,h=360,t=36)
        st.plotly_chart(fig_vv,use_container_width=True)

    csp = fdf.groupby(["cause","severity"]).size().reset_index(name="c").pivot(
        index="cause",columns="severity",values="c").fillna(0)
    fig_csm = px.imshow(csp,color_continuous_scale=SEQ,template="plotly_dark",
        aspect="auto",labels=dict(color="Accidents"),title="Cause × Severity Matrix")
    ply(fig_csm,h=340,t=36)
    fig_csm.update_layout(font_family="JetBrains Mono",font_size=9)
    st.plotly_chart(fig_csm,use_container_width=True)

    sun = fdf.groupby(["cause","vehicle_type"]).size().reset_index(name="c").nlargest(60,"c")
    fig_sun = px.sunburst(sun,path=["cause","vehicle_type"],values="c",
        color="c",color_continuous_scale=SEQ,template="plotly_dark",
        title="Cause → Vehicle Type Drill-down")
    fig_sun.update_layout(paper_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=0,r=0,t=42,b=0),height=420,font_family="Inter",font_color="#b0bec5")
    st.plotly_chart(fig_sun,use_container_width=True)

# ────────────────────────────────────────────────────────────────────────────
# TAB 14 — BLACKSPOTS
# ────────────────────────────────────────────────────────────────────────────
with tabs[14]:
    st.markdown(section_title("Accident Blackspots","🔴"), unsafe_allow_html=True)
    bsn  = st.slider("Top N",5,60,25,key="bsn")
    bsdf = get_top_blackspots(fdf,bsn)
    if not bsdf.empty:
        st.dataframe(
            bsdf[["state","road_type","severity","fatalities","injuries","year",
                  "latitude","longitude","risk"]].reset_index(drop=True),
            use_container_width=True, hide_index=True,
            column_config={
                "latitude":   st.column_config.NumberColumn("Lat",  format="%.4f"),
                "longitude":  st.column_config.NumberColumn("Lon",  format="%.4f"),
                "fatalities": st.column_config.ProgressColumn("Deaths",
                    min_value=0,max_value=int(bsdf["fatalities"].max()+1),format="%d"),
                "injuries":   st.column_config.ProgressColumn("Injuries",
                    min_value=0,max_value=int(bsdf["injuries"].max()+1),format="%d"),
                "risk":       st.column_config.TextColumn("Risk"),
            })

        fig_bs = px.scatter(bsdf,x="longitude",y="latitude",
            size="cluster_count",color="risk",
            color_discrete_map={"Critical":"#e53935","High":"#ff6d00","Medium":"#ffd600","Low":"#00e676"},
            template="plotly_dark",title="Blackspot Spatial Distribution",
            hover_data={"state":True,"fatalities":True,"cluster_count":True},
            size_max=32)
        ply(fig_bs,h=400,t=36)
        st.plotly_chart(fig_bs,use_container_width=True)

# ────────────────────────────────────────────────────────────────────────────
# TAB 15 — EXPORT
# ────────────────────────────────────────────────────────────────────────────
with tabs[15]:
    st.markdown(section_title("Export & Download","📥"), unsafe_allow_html=True)
    ex1,ex2,ex3 = st.columns(3)
    with ex1:
        st.download_button("⬇  Filtered CSV", fdf.to_csv(index=False).encode("utf-8"),
            "morth_filtered.csv","text/csv",use_container_width=True)
    with ex2:
        bs2 = get_top_blackspots(fdf,100)
        st.download_button("⬇  Blackspots CSV",bs2.to_csv(index=False).encode("utf-8"),
            "blackspots.csv","text/csv",use_container_width=True)
    with ex3:
        @st.cache_data
        def to_geojson(h):
            cols = ["state","year","severity","road_type","fatalities","injuries",
                    "cause","weather","vehicle_type","road_condition","light_condition",
                    "junction_type","age_group","gender","speed_limit","risk","cluster","risk_score"]
            feats = []
            for _,r in fdf.iterrows():
                feats.append({"type":"Feature",
                    "geometry":{"type":"Point","coordinates":[float(r["longitude"]),float(r["latitude"])]},
                    "properties":{c:r[c] for c in cols if c in r.index}})
            return json.dumps({"type":"FeatureCollection","features":feats},indent=2)
        st.download_button("⬇  GeoJSON",to_geojson(hash(tuple(fdf.index))),
            "accidents.geojson","application/geo+json",use_container_width=True)

    st.markdown("---")
    st.markdown(section_title("PDF Report",""), unsafe_allow_html=True)
    try:
        from pdf_report import generate_pdf_report, REPORTLAB_OK
        if REPORTLAB_OK:
            if st.button("🖨️  Generate PDF Report",use_container_width=True,key="pdf_btn"):
                with st.spinner("Building report …"):
                    pdf = generate_pdf_report(fdf,
                        {"states":sel_states,"year_min":yr_range[0],"year_max":yr_range[1],
                         "severity":sel_sev,"road_types":sel_road},
                        get_top_blackspots(fdf,15),ml_accuracy=model.accuracy)
                if pdf:
                    st.download_button("⬇  Download PDF",pdf,
                        "road_safety_report.pdf","application/pdf",use_container_width=True)
        else:
            st.info("Install `reportlab` to enable PDF: `pip install reportlab`")
    except ImportError:
        st.info("Install `reportlab` to enable PDF: `pip install reportlab`")

    st.markdown("---")
    st.dataframe(fdf.describe(include="all").T,use_container_width=True)
