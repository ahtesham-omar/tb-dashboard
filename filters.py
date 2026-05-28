import pandas as pd
import numpy as np
import os

# Auto-detect CSV location (works locally in data/ folder AND on Streamlit Cloud in root)
def _find_csv():
    names = [
        "data/TB_notifications_2026-05-26.csv",
        "TB_notifications_2026-05-26.csv",
    ]
    for p in names:
        if os.path.exists(p):
            return p
    raise FileNotFoundError("CSV file not found. Please check it is uploaded.")

REGION_MAP = {
    "AFR": "Africa", "AMR": "Americas",
    "EMR": "Eastern Mediterranean", "EUR": "Europe",
    "SEA": "South-East Asia", "WPR": "Western Pacific",
}

NUMERIC_COLS = [
    "c_newinc","new_sp","new_sn","new_ep","new_oth","ret_rel",
    "conf_rrmdr","conf_mdr","all_conf_xdr","newrel_hivpos",
    "newrel_hivtest","newrel_art","newrel_m014","newrel_m1524",
    "newrel_m2534","newrel_m3544","newrel_m4554","newrel_m5564","newrel_m65",
    "newrel_f014","newrel_f1524","newrel_f2534","newrel_f3544",
    "newrel_f4554","newrel_f5564","newrel_f65","new_labconf","new_clindx",
]

def load_data():
    path = _find_csv()
    df = pd.read_csv(path, low_memory=False)
    df["country"]     = df["country"].str.strip()
    df["g_whoregion"] = df["g_whoregion"].str.strip()
    for col in NUMERIC_COLS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    df["year"] = pd.to_numeric(df["year"], errors="coerce").astype("Int64")
    df2 = df.copy()
    df2["region_label"] = df2["g_whoregion"].map(REGION_MAP).fillna(df2["g_whoregion"])
    return df2

def apply_filters(df, year_range, regions, countries, search_text, newinc_range):
    mask = (df["year"] >= year_range[0]) & (df["year"] <= year_range[1])
    if regions:
        mask &= df["g_whoregion"].isin(regions)
    if countries:
        mask &= df["country"].isin(countries)
    if search_text and search_text.strip():
        mask &= df["country"].str.contains(search_text.strip(), case=False, na=False)
    lo, hi = newinc_range
    mask &= df["c_newinc"].isna() | ((df["c_newinc"] >= lo) & (df["c_newinc"] <= hi))
    return df[mask].reset_index(drop=True)
