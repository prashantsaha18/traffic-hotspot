"""
ml_model.py — AI Risk Prediction Engine
Trains a RandomForest on historical accident data and predicts:
  - Risk score (0-100)
  - Predicted severity class
  - Feature importance
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
import warnings
warnings.filterwarnings("ignore")

SEV_ORDER = {"Non-injury":0,"Simple":1,"Grievous":2,"Fatal":3}

class AccidentRiskModel:
    def __init__(self):
        self.model      = None
        self.encoders   = {}
        self.feature_cols = []
        self.trained    = False
        self.accuracy   = 0.0
        self.report     = {}

    def _encode(self, df, col, fit=True):
        if col not in self.encoders:
            self.encoders[col] = LabelEncoder()
        le = self.encoders[col]
        if fit:
            return le.fit_transform(df[col].astype(str))
        else:
            known = set(le.classes_)
            safe  = df[col].astype(str).apply(lambda x: x if x in known else le.classes_[0])
            return le.transform(safe)

    def _build_features(self, df, fit=True):
        cat_cols = ["state","road_type","weather","cause","vehicle_type","day_of_week"]
        num_cols = ["year","month","hour","latitude","longitude"]

        X = pd.DataFrame()
        for col in cat_cols:
            if col in df.columns:
                X[col] = self._encode(df, col, fit=fit)
            else:
                X[col] = 0

        for col in num_cols:
            if col in df.columns:
                X[col] = pd.to_numeric(df[col], errors="coerce").fillna(df[col].median() if col in df.columns else 0)
            else:
                X[col] = 0

        # Derived features
        X["is_night"]     = ((X["hour"] >= 20) | (X["hour"] <= 5)).astype(int)
        X["is_weekend"]   = (df["day_of_week"].isin(["Sat","Sun"])).astype(int) if "day_of_week" in df.columns else 0
        X["is_monsoon"]   = (df["month"].between(6,9)).astype(int) if "month" in df.columns else 0
        X["is_nh"]        = (df["road_type"]=="National Highway").astype(int) if "road_type" in df.columns else 0

        self.feature_cols = list(X.columns)
        return X.values

    def train(self, df):
        if len(df) < 50:
            return False
        X = self._build_features(df, fit=True)
        y = df["severity"].map(SEV_ORDER).fillna(1).astype(int).values

        X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2,random_state=42,stratify=y)

        self.model = RandomForestClassifier(
            n_estimators=120, max_depth=12, min_samples_leaf=4,
            class_weight="balanced", random_state=42, n_jobs=-1
        )
        self.model.fit(X_train, y_train)
        y_pred = self.model.predict(X_test)
        self.accuracy = round(accuracy_score(y_test, y_pred)*100, 1)
        self.trained  = True
        return True

    def predict_risk_score(self, df):
        """Return a 0–100 risk score per row."""
        if not self.trained or df.empty:
            return np.zeros(len(df))
        X   = self._build_features(df, fit=False)
        proba = self.model.predict_proba(X)          # shape (N, n_classes)
        n_cls = proba.shape[1]
        # weight by class severity index
        weights = np.array([i/(n_cls-1) for i in range(n_cls)])
        scores  = (proba * weights).sum(axis=1) * 100
        return np.clip(scores, 0, 100)

    def predict_severity(self, df):
        if not self.trained or df.empty:
            return ["Unknown"]*len(df)
        X   = self._build_features(df, fit=False)
        idx = self.model.predict(X)
        inv = {v:k for k,v in SEV_ORDER.items()}
        return [inv.get(i,"Simple") for i in idx]

    def feature_importance(self):
        if not self.trained:
            return pd.DataFrame()
        imp = self.model.feature_importances_
        return (pd.DataFrame({"Feature":self.feature_cols,"Importance":imp})
                  .sort_values("Importance",ascending=False).reset_index(drop=True))

    def predict_single(self, state, road_type, weather, cause, vehicle_type,
                        day_of_week, year, month, hour, lat, lon):
        """Predict risk for a single scenario (dict → score, label, confidence)."""
        if not self.trained:
            return {"score":50,"severity":"Unknown","confidence":0}
        row = pd.DataFrame([{
            "state":state,"road_type":road_type,"weather":weather,
            "cause":cause,"vehicle_type":vehicle_type,"day_of_week":day_of_week,
            "year":year,"month":month,"hour":hour,
            "latitude":lat,"longitude":lon,
        }])
        score    = float(self.predict_risk_score(row)[0])
        severity = self.predict_severity(row)[0]
        X        = self._build_features(row, fit=False)
        proba    = self.model.predict_proba(X)[0]
        conf     = round(float(proba.max())*100, 1)
        return {"score":round(score,1),"severity":severity,"confidence":conf}
