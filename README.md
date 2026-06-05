# 🚨 India Road Safety Intelligence Platform — v3

> **MORTH Road Accident Data · OpenStreetMap · AI Risk Engine · 12-Tab Dashboard**

A production-grade Streamlit application for deep analysis of India's road accident data.
Plug in real MORTH CSV exports or run instantly with the built-in synthetic dataset.

---

## ✨ What's New in v3

| Tab | Feature |
|-----|---------|
| 🗺️ Map | Folium interactive map · HeatMap · Cluster markers · AI Risk overlay · Blackspot pins · 4 tile styles |
| 🤖 AI Predictor | RandomForest (120 trees, 15+ features) · Live scenario risk scorer · Feature importance chart · Risk distribution |
| ⏰ Time & Weather | Polar clock · Day×Hour heatmap · Monthly trend · Weather breakdown · Auto-insights |
| 🧭 Route Safety | A→B scorer across 25 cities · Segment danger map · Cause breakdown · Grade A–F |
| 📈 Forecast | Polynomial regression forecast · Accident + fatality projections · Confidence bands |
| 💰 Economic Impact | ₹ cost by state/severity/year · Pie + area charts |
| 👥 Demographics | Age group × severity · Gender × severity · Fatality rate by age |
| 🔬 Deep Analytics | Junction type · Road condition · Speed limit · Light condition analysis |
| 🔴 Blackspots | Spatial scatter · Progress-bar table · Top-N selector |
| 📊 Compare States | Head-to-head cards · YoY line · Severity radar chart |
| 📄 Causes | Cause bar · Vehicle donut · Cause×Severity matrix · Sunburst drill-down |
| 📥 Export | Filtered CSV · Blackspot CSV · GeoJSON · PDF Report |

---

## 🚀 Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run
streamlit run app.py
```

Open **http://localhost:8501**

---

## 📁 Project Structure

```
traffic_hotspot_mapper/
├── app.py                ← Main dashboard (1 179 lines, 12 tabs)
├── data_loader.py        ← MORTH loader + 20-field synthetic dataset
├── clustering.py         ← DBSCAN / K-Means wrappers
├── utils.py              ← Colours, formatting, blackspot helpers
├── ml_model.py           ← RandomForest risk predictor
├── route_safety.py       ← A→B route scorer (25 Indian cities)
├── analytics_engine.py   ← Forecasting, economic, demographics, comparison
├── pdf_report.py         ← ReportLab PDF generator
├── requirements.txt
└── .streamlit/
    └── config.toml       ← Dark theme pre-configured
```

---

## 📂 Using Real MORTH Data

MORTH annual publications: **https://morth.nic.in/road-accident-in-india**

```python
# In data_loader.py, change:
df = load_morth_data()
# to:
df = load_morth_data(csv_path="your_morth_export.csv")
```

**Minimum required columns:**
`state, year, severity, road_type, fatalities, injuries, latitude, longitude`

**Optional (unlocks all features):**
`hour, month, day_of_week, weather, cause, vehicle_type, road_condition,
 light_condition, junction_type, age_group, gender, speed_limit, econ_cost_lakh`

Column name aliases are handled automatically (e.g. `Killed` → `fatalities`).

---

## ☁️ Deploy to Streamlit Cloud

1. Push this folder to a **public GitHub repo**
2. Visit [share.streamlit.io](https://share.streamlit.io) → connect repo
3. Main file: `app.py`
4. Click **Deploy** — done in ~2 minutes

---

## 🔧 Configuration

### Change cluster defaults (`app.py` sidebar section)
```python
eps      = st.slider("ε radius (km)", 5, 100, 30, 5)   # default ε
min_samp = st.slider("Min samples",   2, 20,  5)        # default min_samples
```

### Add more cities to Route Scorer (`route_safety.py`)
```python
INDIA_CITIES["Mysuru"] = (12.2958, 76.6394)
```

### Adjust economic cost assumptions (`analytics_engine.py`)
```python
cost_map = {"Fatal": 25.0, "Grievous": 5.0, "Simple": 0.5, "Non-injury": 0.1}  # ₹ lakh
```

---

## 📦 Dependencies

| Package | Purpose |
|---------|---------|
| `streamlit` | Web app framework |
| `pandas` / `numpy` | Data manipulation |
| `folium` + `streamlit-folium` | Interactive Leaflet map |
| `scikit-learn` | RandomForest, DBSCAN, K-Means, regression |
| `plotly` | All charts (20+ chart types used) |
| `reportlab` | PDF report generation |

---

## 📜 Data Sources

- **MORTH Road Accidents in India** — Ministry of Road Transport and Highways, Govt. of India
- **OpenStreetMap** — CartoDB / OSM tiles
- **Esri World Imagery** — Satellite tile layer

---

## 📄 License
MIT — free to use, modify, and deploy.
