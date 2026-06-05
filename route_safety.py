"""
route_safety.py — Route Safety Scorer (A → B)
Interpolates a route as waypoints, queries accident density along the path,
and returns a safety grade + breakdown.
"""
import numpy as np
import pandas as pd

INDIA_CITIES = {
    "Delhi":         (28.6139, 77.2090),
    "Mumbai":        (19.0760, 72.8777),
    "Chennai":       (13.0827, 80.2707),
    "Kolkata":       (22.5726, 88.3639),
    "Bengaluru":     (12.9716, 77.5946),
    "Hyderabad":     (17.3850, 78.4867),
    "Ahmedabad":     (23.0225, 72.5714),
    "Pune":          (18.5204, 73.8567),
    "Jaipur":        (26.9124, 75.7873),
    "Lucknow":       (26.8467, 80.9462),
    "Kanpur":        (26.4499, 80.3319),
    "Nagpur":        (21.1458, 79.0882),
    "Patna":         (25.5941, 85.1376),
    "Indore":        (22.7196, 75.8577),
    "Bhopal":        (23.2599, 77.4126),
    "Visakhapatnam": (17.6868, 83.2185),
    "Surat":         (21.1702, 72.8311),
    "Vadodara":      (22.3072, 73.1812),
    "Coimbatore":    (11.0168, 76.9558),
    "Kochi":         (9.9312,  76.2673),
    "Chandigarh":    (30.7333, 76.7794),
    "Bhubaneswar":   (20.2961, 85.8245),
    "Thiruvananthapuram": (8.5241,76.9366),
    "Guwahati":      (26.1445, 91.7362),
    "Amritsar":      (31.6340, 74.8723),
}

def interpolate_route(lat1, lon1, lat2, lon2, n_points=20):
    """Linear interpolation of n_points along great-circle approx."""
    lats = np.linspace(lat1, lat2, n_points)
    lons = np.linspace(lon1, lon2, n_points)
    return list(zip(lats, lons))

def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0
    dlat = np.radians(lat2 - lat1)
    dlon = np.radians(lon2 - lon1)
    a = np.sin(dlat/2)**2 + np.cos(np.radians(lat1))*np.cos(np.radians(lat2))*np.sin(dlon/2)**2
    return R * 2 * np.arcsin(np.sqrt(a))

def score_route(df, origin_name, dest_name, radius_km=30):
    """
    Score the A→B route against accident database.
    Returns dict with grade, score, segment stats.
    """
    coords = INDIA_CITIES
    if origin_name not in coords or dest_name not in coords:
        return None

    lat1,lon1 = coords[origin_name]
    lat2,lon2 = coords[dest_name]
    total_km  = haversine_km(lat1,lon1,lat2,lon2)
    waypoints = interpolate_route(lat1,lon1,lat2,lon2, n_points=15)

    segments  = []
    for wlat, wlon in waypoints:
        dlat = np.radians(df["latitude"].values  - wlat)
        dlon = np.radians(df["longitude"].values - wlon)
        a    = (np.sin(dlat/2)**2
                + np.cos(np.radians(wlat)) * np.cos(np.radians(df["latitude"].values))
                * np.sin(dlon/2)**2)
        dist_km = 6371.0 * 2 * np.arcsin(np.sqrt(np.clip(a,0,1)))
        nearby  = df[dist_km <= radius_km]
        segments.append({
            "lat":         wlat,
            "lon":         wlon,
            "accidents":   len(nearby),
            "fatalities":  int(nearby["fatalities"].sum()),
            "injuries":    int(nearby["injuries"].sum()),
            "fatal_pct":   round((nearby["severity"]=="Fatal").mean()*100,1) if len(nearby) else 0,
        })

    seg_df = pd.DataFrame(segments)
    total_acc = seg_df["accidents"].sum()
    total_fat = seg_df["fatalities"].sum()
    avg_acc   = seg_df["accidents"].mean()

    # Score: lower accidents/fatalities → higher score
    max_possible = 200
    raw_penalty  = min(total_acc * 0.5 + total_fat * 2, max_possible)
    safety_score = round(100 - (raw_penalty / max_possible) * 100, 1)
    safety_score = max(0, safety_score)

    if safety_score >= 80:    grade, color = "A — Very Safe",   "#22c55e"
    elif safety_score >= 65:  grade, color = "B — Moderately Safe","#84cc16"
    elif safety_score >= 50:  grade, color = "C — Caution",     "#facc15"
    elif safety_score >= 35:  grade, color = "D — High Risk",   "#f97316"
    else:                     grade, color = "F — Very Dangerous","#ff4545"

    # Top danger zones along route
    hot_idx  = seg_df["accidents"].nlargest(3).index
    hotspots = seg_df.loc[hot_idx].to_dict("records")

    # Cause breakdown near route
    all_nearby_idx = []
    for wlat,wlon in waypoints:
        dlat = np.radians(df["latitude"].values  - wlat)
        dlon = np.radians(df["longitude"].values - wlon)
        a    = np.sin(dlat/2)**2 + np.cos(np.radians(wlat))*np.cos(np.radians(df["latitude"].values))*np.sin(dlon/2)**2
        dist_km = 6371.0*2*np.arcsin(np.sqrt(np.clip(a,0,1)))
        all_nearby_idx.extend(df.index[dist_km<=radius_km].tolist())
    route_df = df.loc[list(set(all_nearby_idx))] if all_nearby_idx else pd.DataFrame()

    cause_breakdown = {}
    if not route_df.empty and "cause" in route_df.columns:
        cause_breakdown = route_df["cause"].value_counts().head(5).to_dict()

    return {
        "origin":         origin_name,
        "destination":    dest_name,
        "total_km":       round(total_km,1),
        "safety_score":   safety_score,
        "grade":          grade,
        "grade_color":    color,
        "total_accidents":int(total_acc),
        "total_fatalities":int(total_fat),
        "total_injuries": int(seg_df["injuries"].sum()),
        "segments":       seg_df,
        "hotspots":       hotspots,
        "cause_breakdown":cause_breakdown,
        "waypoints":      waypoints,
    }
