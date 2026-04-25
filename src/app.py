"""
app.py - CFB Win Probability Streamlit Dashboard

Usage:
    streamlit run src/app.py
"""

import json, os
import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import shap
import streamlit as st

_BASE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH    = os.path.join(_BASE, "..", "models", "win_prob_model.pkl")
METADATA_PATH = os.path.join(_BASE, "..", "models", "model_metadata.json")
FEATURES_PATH = os.path.join(_BASE, "..", "data", "features.csv")

st.set_page_config(page_title="CFB Win Probability", page_icon="🏈", layout="wide")

MODEL_FEATURES = [
    "score_diff", "seconds_remaining", "down", "yards_to_go", "yard_line",
    "is_home_team", "quarter", "score_diff_squared", "time_x_score",
]
FEATURE_LABELS = {
    "score_diff": "Score Differential", "seconds_remaining": "Seconds Remaining",
    "down": "Down", "yards_to_go": "Yards to Go", "yard_line": "Yard Line",
    "is_home_team": "Home Team Has Ball", "quarter": "Quarter",
    "score_diff_squared": "Score Diff^2", "time_x_score": "Time x Score",
}

PRESETS = {
    "4th Qtr, Down 7, 2 Min Left": {"score_diff": -7,  "minutes_remaining": 2,  "down": 4, "yards_to_go": 10, "yard_line": 50, "is_home": True},
    "Halftime Tied":                {"score_diff": 0,   "minutes_remaining": 30, "down": 1, "yards_to_go": 10, "yard_line": 25, "is_home": True},
    "Garbage Time Blowout":         {"score_diff": -28, "minutes_remaining": 4,  "down": 1, "yards_to_go": 10, "yard_line": 35, "is_home": True},
    "1st Qtr, Up 3":                {"score_diff": 3,   "minutes_remaining": 55, "down": 2, "yards_to_go": 7,  "yard_line": 45, "is_home": True},
    "Red Zone, Tied, OT":           {"score_diff": 0,   "minutes_remaining": 0,  "down": 1, "yards_to_go": 10, "yard_line": 85, "is_home": False},
}


@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        st.error("Model not found. Run `python src/train.py` first.")
        st.stop()
    return joblib.load(MODEL_PATH)

@st.cache_data
def load_metadata():
    if not os.path.exists(METADATA_PATH):
        return {}
    with open(METADATA_PATH) as f:
        return json.load(f)

@st.cache_data
def load_features_df():
    if not os.path.exists(FEATURES_PATH):
        return None
    return pd.read_csv(FEATURES_PATH)

@st.cache_resource
def get_explainer(_model):
    return shap.TreeExplainer(_model)


def build_feature_vector(score_diff, seconds_remaining, down, yards_to_go, yard_line, is_home):
    quarter = max(1, min(4, 4 - int(seconds_remaining // 900)))
    return np.array([[
        score_diff, seconds_remaining, down, yards_to_go, yard_line,
        int(is_home), quarter, score_diff ** 2, score_diff * (3600 - seconds_remaining),
    ]], dtype=float)


def prob_color(p):
    if p >= 0.65: return "#22c55e"
    if p >= 0.40: return "#eab308"
    return "#ef4444"


def win_prob_gauge(prob, team_label):
    color = prob_color(prob)
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=round(prob * 100, 1),
        number={"suffix": "%", "font": {"size": 56, "color": color}},
        title={"text": f"{team_label} Win Probability", "font": {"size": 20}},
        gauge={
            "axis": {"range": [0, 100]},
            "bar": {"color": color, "thickness": 0.25},
            "bgcolor": "#1e1e2e", "borderwidth": 0,
            "steps": [
                {"range": [0,  40], "color": "#3f1010"},
                {"range": [40, 60], "color": "#3f3a10"},
                {"range": [60, 100], "color": "#103f1a"},
            ],
            "threshold": {"line": {"color": "white", "width": 3}, "thickness": 0.85, "value": prob * 100},
        },
    ))
    fig.update_layout(paper_bgcolor="#0f0f1a", font_color="white", height=320,
                      margin=dict(t=60, b=20, l=30, r=30))
    return fig


def shap_waterfall(explainer, feature_vec):
    sv = explainer.shap_values(feature_vec)
    sv = sv[0] if sv.ndim == 2 else sv
    base = float(explainer.expected_value)
    labels = [FEATURE_LABELS[f] for f in MODEL_FEATURES]
    vals   = sv.tolist()
    fvals  = feature_vec[0].tolist()
    order  = sorted(range(len(vals)), key=lambda i: abs(vals[i]), reverse=True)
    labels = [f"{labels[i]} = {fvals[i]:.1f}" for i in order]
    vals   = [vals[i] for i in order]
    colors = ["#22c55e" if v > 0 else "#ef4444" for v in vals]
    fig = go.Figure(go.Bar(
        x=vals, y=labels, orientation="h", marker_color=colors,
        text=[f"{'+' if v > 0 else ''}{v:.3f}" for v in vals], textposition="outside",
    ))
    fig.update_layout(
        title={"text": f"SHAP Feature Contributions  (base = {base:.3f})", "font": {"size": 14}},
        paper_bgcolor="#0f0f1a", plot_bgcolor="#0f0f1a", font_color="white", height=360,
        margin=dict(t=50, b=20, l=180, r=80),
        xaxis=dict(title="SHAP value (impact on log-odds)", zeroline=True, zerolinecolor="#555"),
        yaxis=dict(autorange="reversed"),
    )
    return fig


def historical_comparison(df, score_diff, seconds_remaining):
    if df is None:
        return None
    mask = (
        df["score_diff"].between(score_diff - 3, score_diff + 3) &
        df["seconds_remaining"].between(seconds_remaining - 120, seconds_remaining + 120)
    )
    subset = df[mask]
    if len(subset) < 20:
        return None
    return f"In **{len(subset):,}** similar game states, the home team won **{subset['did_home_team_win'].mean():.1%}** of the time."


def main():
    model     = load_model()
    meta      = load_metadata()
    feat_df   = load_features_df()
    explainer = get_explainer(model)

    st.markdown("<h1 style='text-align:center;color:#f8c307;'>🏈 CFB Win Probability Model</h1>", unsafe_allow_html=True)
    st.markdown("<p style='text-align:center;color:#aaa;'>Powered by XGBoost · Trained on 2015-2021 Power 5 play-by-play data</p>", unsafe_allow_html=True)
    st.divider()

    st.markdown("#### Quick Scenario Presets")
    preset_cols  = st.columns(len(PRESETS))
    chosen_preset = None
    for col, (label, vals) in zip(preset_cols, PRESETS.items()):
        if col.button(label, use_container_width=True):
            chosen_preset = vals

    with st.sidebar:
        st.markdown("## 🎮 Game State Inputs")
        p = chosen_preset or {}
        score_diff        = st.slider("Score Differential (home - away)", -35, 35,  p.get("score_diff", 0))
        minutes_remaining = st.slider("Minutes Remaining",                  0, 60,  p.get("minutes_remaining", 30))
        down              = st.slider("Down",                                1,  4,  p.get("down", 1))
        yards_to_go       = st.slider("Yards to Go",                        1, 30,  p.get("yards_to_go", 10))
        yard_line         = st.slider("Yard Line (from own end zone)",       1, 99,  p.get("yard_line", 25))
        is_home           = st.toggle("Home Team Has the Ball",              value=p.get("is_home", True))

        st.divider()
        st.markdown("## 📊 Model Stats")
        if meta:
            st.metric("XGBoost AUC-ROC",    f"{meta.get('xgb_auc', 0):.4f}")
            st.metric("XGBoost Brier Score", f"{meta.get('xgb_brier', 0):.4f}")
            st.metric("LR Baseline AUC",     f"{meta.get('lr_auc', 0):.4f}")
            st.metric("Training Plays",      f"{meta.get('n_train', 0):,}")
        else:
            st.info("Run `python src/train.py` to populate model stats.")

    seconds_remaining = minutes_remaining * 60
    feature_vec = build_feature_vector(score_diff, seconds_remaining, down, yards_to_go, yard_line, is_home)
    prob_home = float(model.predict_proba(feature_vec)[0, 1])
    prob_away = 1.0 - prob_home
    team_label   = "Home Team" if is_home else "Away Team"
    display_prob = prob_home if is_home else prob_away

    left, right = st.columns([1, 1], gap="large")

    with left:
        st.plotly_chart(win_prob_gauge(display_prob, team_label), use_container_width=True)
        st.markdown(f"""
        <div style="background:#1e1e2e;border-radius:12px;padding:16px;margin-top:8px;">
          <div style="display:flex;justify-content:space-between;margin-bottom:6px;">
            <span style="color:#22c55e;font-weight:bold;">Home  {prob_home:.1%}</span>
            <span style="color:#ef4444;font-weight:bold;">{prob_away:.1%}  Away</span>
          </div>
          <div style="display:flex;height:18px;border-radius:9px;overflow:hidden;">
            <div style="width:{prob_home*100:.1f}%;background:#22c55e;"></div>
            <div style="width:{prob_away*100:.1f}%;background:#ef4444;"></div>
          </div>
        </div>""", unsafe_allow_html=True)
        hist = historical_comparison(feat_df, score_diff, seconds_remaining)
        if hist:
            st.markdown("")
            st.info("📚 Historical Comparison: " + hist)

    with right:
        st.plotly_chart(shap_waterfall(explainer, feature_vec), use_container_width=True)
        st.caption("Green bars push probability higher. Red bars push it lower. Length = magnitude.")

    st.divider()
    st.markdown("#### Current Game State")
    qtr = max(1, min(4, 4 - int(seconds_remaining // 900)))
    st.dataframe(pd.DataFrame([{
        "Quarter": qtr, "Minutes Remaining": minutes_remaining,
        "Score Differential": f"{score_diff:+d}", "Down & Distance": f"{down} & {yards_to_go}",
        "Yard Line": yard_line, "Offense": "Home" if is_home else "Away",
        "Home Win Prob": f"{prob_home:.1%}", "Away Win Prob": f"{prob_away:.1%}",
    }]), hide_index=True, use_container_width=True)


if __name__ == "__main__":
    main()
