"""
clustering.py — DBSCAN, K-Means, and risk scoring
"""
import numpy as np
from sklearn.cluster import DBSCAN, KMeans
from sklearn.preprocessing import StandardScaler

def run_dbscan(coords, eps_km=30, min_samples=5):
    if len(coords) == 0:
        return np.array([], dtype=int)
    eps_deg = eps_km / 111.0
    db = DBSCAN(eps=eps_deg, min_samples=min_samples, algorithm="ball_tree", metric="haversine")
    labels = db.fit_predict(np.radians(coords))
    return labels

def run_kmeans(coords, n_clusters=10):
    if len(coords) == 0:
        return np.array([], dtype=int)
    n_clusters = min(n_clusters, len(coords))
    scaled = StandardScaler().fit_transform(coords)
    labels = KMeans(n_clusters=n_clusters, random_state=42, n_init="auto").fit_predict(scaled)
    return labels

def get_risk_level(severity, fatalities):
    if severity == "Fatal" and fatalities >= 3:
        return "Critical"
    if severity == "Fatal" or fatalities >= 1:
        return "High"
    if severity == "Grievous":
        return "Medium"
    return "Low"

def cluster_summary(df):
    summary = {}
    for cid, grp in df[df["cluster"] != -1].groupby("cluster"):
        summary[cid] = {
            "count":     len(grp),
            "fatalities":int(grp["fatalities"].sum()),
            "injuries":  int(grp["injuries"].sum()),
            "centroid":  (grp["latitude"].mean(), grp["longitude"].mean()),
            "states":    grp["state"].value_counts().index[0],
        }
    return summary
