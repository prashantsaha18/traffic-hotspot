"""data_loader.py — MORTH data with full enriched schema for v3"""
import pandas as pd
import numpy as np

STATE_COORDS = {
    "Andhra Pradesh":(15.91,79.74),"Arunachal Pradesh":(27.10,93.62),
    "Assam":(26.20,92.94),"Bihar":(25.09,85.31),
    "Chhattisgarh":(21.27,81.86),"Goa":(15.30,74.12),
    "Gujarat":(22.26,71.19),"Haryana":(29.06,76.08),
    "Himachal Pradesh":(31.10,77.17),"Jharkhand":(23.61,85.28),
    "Karnataka":(15.32,75.71),"Kerala":(10.85,76.27),
    "Madhya Pradesh":(23.47,77.95),"Maharashtra":(19.75,75.71),
    "Manipur":(24.66,93.91),"Meghalaya":(25.47,91.37),
    "Mizoram":(23.16,92.94),"Nagaland":(26.16,94.56),
    "Odisha":(20.95,85.10),"Punjab":(31.15,75.34),
    "Rajasthan":(27.02,74.22),"Sikkim":(27.53,88.51),
    "Tamil Nadu":(11.13,78.66),"Telangana":(17.12,79.02),
    "Tripura":(23.94,91.99),"Uttar Pradesh":(26.85,80.91),
    "Uttarakhand":(30.07,79.35),"West Bengal":(22.98,87.85),
    "Delhi":(28.70,77.10),"Jammu & Kashmir":(33.73,76.92),
    "Ladakh":(34.17,77.58),"Chandigarh":(30.73,76.78),
    "Puducherry":(11.94,79.81),
}

def get_state_coordinates(): return STATE_COORDS

def load_morth_data(csv_path=None):
    if csv_path:
        try:
            df = pd.read_csv(csv_path)
            return _normalize_columns(df)
        except FileNotFoundError:
            pass
    return _generate_synthetic_data()

def _normalize_columns(df):
    rename = {
        "State":"state","State/UT":"state","Year":"year",
        "Severity":"severity","Road Type":"road_type",
        "Killed":"fatalities","Deaths":"fatalities",
        "Injured":"injuries","Injuries":"injuries",
        "Lat":"latitude","Latitude":"latitude",
        "Lon":"longitude","Longitude":"longitude",
    }
    df = df.rename(columns=rename)
    for col in ["state","year","severity","road_type","fatalities","injuries","latitude","longitude",
                "hour","month","day_of_week","weather","cause","vehicle_type","speed_limit",
                "road_condition","light_condition","junction_type","age_group","gender"]:
        if col not in df.columns: df[col] = np.nan
    df["year"]       = pd.to_numeric(df["year"],       errors="coerce").fillna(2022).astype(int)
    df["fatalities"] = pd.to_numeric(df["fatalities"], errors="coerce").fillna(0).astype(int)
    df["injuries"]   = pd.to_numeric(df["injuries"],   errors="coerce").fillna(0).astype(int)
    return df

def _generate_synthetic_data(n_records=12_000, seed=42):
    rng = np.random.default_rng(seed)
    states      = list(STATE_COORDS.keys())
    state_w     = np.array([800,50,200,600,400,80,700,500,150,300,700,400,800,1100,
                             50,60,40,50,400,400,800,30,900,600,60,1500,200,600,700,
                             200,30,60,80],dtype=float)
    state_w    /= state_w.sum()

    severities  = ["Fatal","Grievous","Simple","Non-injury"]
    sev_w       = [0.25,0.35,0.30,0.10]
    road_types  = ["National Highway","State Highway","MDR / ODR","Urban Road","Other"]
    road_w      = [0.40,0.28,0.14,0.12,0.06]
    weather_c   = ["Clear","Rainy","Foggy","Hazy/Dusty","Night-Dark","Cloudy"]
    weather_w   = [0.45,0.22,0.10,0.07,0.11,0.05]
    causes      = ["Over-speeding","Drunk Driving","Jumping Red Light","Wrong Lane",
                   "Overloading","Pothole / Poor Road","Pedestrian Fault",
                   "Distracted Driving","Vehicle Defect","Adverse Weather"]
    cause_w     = [0.32,0.14,0.10,0.09,0.07,0.08,0.06,0.07,0.04,0.03]
    vehicles    = ["Two-Wheeler","Car/Jeep","Truck/Lorry","Bus","Auto-Rickshaw","Bicycle","Others"]
    vehicle_w   = [0.35,0.28,0.18,0.07,0.06,0.03,0.03]
    years       = np.arange(2018,2024)
    months      = np.arange(1,13)
    month_w     = np.array([0.07,0.07,0.08,0.08,0.09,0.10,0.10,0.10,0.09,0.08,0.07,0.07])
    month_w    /= month_w.sum()
    dows        = ["Mon","Tue","Wed","Thu","Fri","Sat","Sun"]
    dow_w       = [0.13,0.13,0.13,0.13,0.15,0.17,0.16]
    # New enrichment fields
    road_conds  = ["Dry","Wet","Under Repair","Flooded","Slippery"]
    road_cond_w = [0.55,0.25,0.08,0.05,0.07]
    light_conds = ["Daylight","Dark-Street Lit","Dark-Unlit","Dawn/Dusk"]
    light_w     = [0.55,0.20,0.18,0.07]
    junctions   = ["Not at Junction","T-Junction","Cross Junction","Roundabout","Y-Junction","Bridge"]
    junction_w  = [0.45,0.20,0.18,0.06,0.05,0.06]
    age_groups  = ["18-25","26-35","36-45","46-55","56-65","65+","Unknown"]
    age_w       = [0.22,0.30,0.22,0.13,0.07,0.03,0.03]
    genders     = ["Male","Female","Unknown"]
    gender_w    = [0.78,0.15,0.07]
    speed_limits= [30,40,50,60,80,100,120]
    speed_w     = [0.05,0.08,0.15,0.22,0.28,0.15,0.07]

    hour_probs  = np.array([0.5,0.3,0.2,0.2,0.3,0.5,1.0,1.5,2.5,2.0,1.5,1.5,
                             1.8,1.8,1.8,1.8,2.5,3.5,3.0,2.5,2.0,1.5,1.0,0.7])
    hour_probs /= hour_probs.sum()

    N = n_records
    chosen_states  = rng.choice(states,     size=N, p=state_w)
    chosen_sev     = rng.choice(severities, size=N, p=sev_w)
    chosen_road    = rng.choice(road_types, size=N, p=road_w)
    chosen_weather = rng.choice(weather_c,  size=N, p=weather_w)
    chosen_cause   = rng.choice(causes,     size=N, p=cause_w)
    chosen_vehicle = rng.choice(vehicles,   size=N, p=vehicle_w)
    chosen_years   = rng.choice(years,      size=N)
    chosen_months  = rng.choice(months,     size=N, p=month_w)
    chosen_dow     = rng.choice(dows,       size=N, p=dow_w)
    chosen_hour    = rng.choice(np.arange(24), size=N, p=hour_probs)
    chosen_rc      = rng.choice(road_conds, size=N, p=road_cond_w)
    chosen_lc      = rng.choice(light_conds,size=N, p=light_w)
    chosen_junc    = rng.choice(junctions,  size=N, p=junction_w)
    chosen_age     = rng.choice(age_groups, size=N, p=age_w)
    chosen_gender  = rng.choice(genders,    size=N, p=gender_w)
    chosen_speed   = rng.choice(speed_limits,size=N,p=speed_w)

    lats, lons = [], []
    for s in chosen_states:
        clat,clon = STATE_COORDS[s]
        lats.append(float(clat+rng.normal(0,1.5)))
        lons.append(float(clon+rng.normal(0,1.5)))

    fatal_map = {"Fatal":lambda n:rng.integers(1,6,n),"Grievous":lambda n:rng.integers(0,2,n),
                 "Simple":lambda n:np.zeros(n,int),"Non-injury":lambda n:np.zeros(n,int)}
    inj_map   = {"Fatal":lambda n:rng.integers(0,5,n),"Grievous":lambda n:rng.integers(1,8,n),
                 "Simple":lambda n:rng.integers(1,4,n),"Non-injury":lambda n:np.zeros(n,int)}
    fatalities = np.zeros(N,int); injuries = np.zeros(N,int)
    for sev in severities:
        idx = np.where(np.array(chosen_sev)==sev)[0]
        if len(idx):
            fatalities[idx] = fatal_map[sev](len(idx))
            injuries[idx]   = inj_map[sev](len(idx))

    # Economic cost proxy (₹ lakhs)
    cost_map = {"Fatal":25.0,"Grievous":5.0,"Simple":0.5,"Non-injury":0.1}
    econ_cost = np.array([cost_map[s]*(1+rng.uniform(0,0.5)) for s in chosen_sev])

    df = pd.DataFrame({
        "state":chosen_states,"year":chosen_years,"month":chosen_months,
        "day_of_week":chosen_dow,"hour":chosen_hour,"severity":chosen_sev,
        "road_type":chosen_road,"weather":chosen_weather,"cause":chosen_cause,
        "vehicle_type":chosen_vehicle,"road_condition":chosen_rc,
        "light_condition":chosen_lc,"junction_type":chosen_junc,
        "age_group":chosen_age,"gender":chosen_gender,"speed_limit":chosen_speed,
        "fatalities":fatalities,"injuries":injuries,
        "econ_cost_lakh":np.round(econ_cost,2),
        "latitude":np.clip(lats,7.0,37.5),"longitude":np.clip(lons,68.0,97.5),
    })

    # Dense hotspot clusters
    hotspot_centers = [
        (28.62,77.21,"Delhi"),(19.08,72.88,"Maharashtra"),
        (13.08,80.27,"Tamil Nadu"),(22.57,88.36,"West Bengal"),
        (17.39,78.49,"Telangana"),(26.85,80.95,"Uttar Pradesh"),
        (23.02,72.57,"Gujarat"),(12.97,77.59,"Karnataka"),
        (18.52,73.85,"Maharashtra"),(22.57,88.36,"West Bengal"),
    ]
    hs_rows = []
    for clat,clon,state in hotspot_centers:
        n_hs = rng.integers(60,150)
        for _ in range(n_hs):
            sev = str(rng.choice(severities,p=sev_w))
            hs_rows.append({
                "state":state,"year":int(rng.choice(years)),
                "month":int(rng.choice(months,p=month_w)),
                "day_of_week":str(rng.choice(dows,p=dow_w)),
                "hour":int(rng.choice(np.arange(24),p=hour_probs)),
                "severity":sev,"road_type":str(rng.choice(road_types,p=road_w)),
                "weather":str(rng.choice(weather_c,p=weather_w)),
                "cause":str(rng.choice(causes,p=cause_w)),
                "vehicle_type":str(rng.choice(vehicles,p=vehicle_w)),
                "road_condition":str(rng.choice(road_conds,p=road_cond_w)),
                "light_condition":str(rng.choice(light_conds,p=light_w)),
                "junction_type":str(rng.choice(junctions,p=junction_w)),
                "age_group":str(rng.choice(age_groups,p=age_w)),
                "gender":str(rng.choice(genders,p=gender_w)),
                "speed_limit":int(rng.choice(speed_limits,p=speed_w)),
                "fatalities":int(rng.integers(0,5)),"injuries":int(rng.integers(0,8)),
                "econ_cost_lakh":round(float(cost_map.get(sev,1.0)*(1+rng.uniform(0,0.5))),2),
                "latitude":float(clat+rng.normal(0,0.15)),
                "longitude":float(clon+rng.normal(0,0.15)),
            })
    return pd.concat([df,pd.DataFrame(hs_rows)],ignore_index=True)
