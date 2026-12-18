from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]

@st.cache_data
def load_market():
    p = ROOT / 'data' / 'dashboard_data.parquet'
    if not p.exists():
        st.error('Missing data/dashboard_data.parquet. Run export_dashboard.py from your project root first.')
        st.stop()
    df = pd.read_parquet(p)
    if 'hour' in df.columns:
        df = df.set_index('hour')
    df.index = df.index.astype(int)
    return df.sort_index()

@st.cache_data
def load_predictions():
    p = ROOT / 'data' / 'test_predictions.csv'
    if not p.exists():
        st.error('Missing data/test_predictions.csv. Run export_dashboard.py after training.')
        st.stop()
    return pd.read_csv(p).sort_values('hour').reset_index(drop=True)

@st.cache_resource
def load_model():
    p = ROOT / 'models' / 'xgboost_model.pkl'
    c = ROOT / 'models' / 'model_config.pkl'
    if not p.exists() or not c.exists():
        st.error('Missing model or configuration. Run export_dashboard.py after training.')
        st.stop()
    return joblib.load(p), joblib.load(c)

def onset_hours(df):
    current = df['current_depeg'].astype(bool)
    starts = current & ~current.shift(1, fill_value=False)
    return df.index[starts].to_numpy()

def event_metrics(pred, onsets, threshold, horizon=3):
    available = set(pred['hour'].astype(int))
    alerts = set(pred.loc[pred['probability'] >= threshold, 'hour'].astype(int))
    eligible = detected = 0
    lead = []
    for onset in onsets:
        window = range(int(onset)-horizon, int(onset))
        if not all(h in available for h in window):
            continue
        eligible += 1
        hits = [h for h in window if h in alerts]
        if hits:
            detected += 1
            lead.append(int(onset)-min(hits))
    return eligible, detected, detected/eligible if eligible else np.nan, float(np.mean(lead)) if lead else np.nan, lead
