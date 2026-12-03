"""Battery Studio: smartphone battery drain forecasting with a Random Forest.

Run with:  streamlit run app.py
Needs battery_model.pkl (a dict bundle) in the same folder.
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# ==========================================
# CONFIG
# ==========================================
APP_TITLE = "Battery Studio"
AUTHOR = "Ankit"
MODEL_PATH = Path(__file__).parent / "battery_model.pkl"
LOW_RESERVE = 20  # % line drawn on the discharge chart

BRAND_MODELS = {
    "Apple": ["iPhone 13", "iPhone 14", "iPhone 15", "iPhone SE"],
    "Motorola": ["Edge 40", "Edge 50 Neo", "Moto G54", "Moto G84"],
    "OnePlus": ["Nord 3", "Nord CE 3", "Nord CE 4", "OnePlus 11"],
    "Realme": ["GT Neo 3", "Narzo 70", "Realme 12 Pro", "Realme C55"],
    "Samsung": ["Galaxy A15", "Galaxy A54", "Galaxy M34", "Galaxy S23"],
    "Xiaomi": ["Poco X6", "Redmi 12", "Redmi Note 13", "Xiaomi 13T"],
}

st.set_page_config(
    page_title=f"{APP_TITLE} · Battery Telemetry & ML",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ==========================================
# MODEL LOADING (with validation)
# ==========================================
REQUIRED_KEYS = [
    "model", "categorical_features", "numeric_features", "category_options",
    "numeric_ranges", "metrics", "actual_values", "predicted_values",
]


@st.cache_resource
def load_bundle():
    bundle = joblib.load(MODEL_PATH)
    missing = [k for k in REQUIRED_KEYS if k not in bundle]
    if missing:
        raise KeyError(f"battery_model.pkl is missing keys: {missing}")
    return bundle


try:
    bundle = load_bundle()
except Exception as e:  # noqa: BLE001
    st.error(
        f"Could not load the model: {e}\n\n"
        "Check that battery_model.pkl is next to app.py and that your "
        "scikit-learn version matches the one used for training."
    )
    st.stop()

model = bundle["model"]
cat_features = bundle["categorical_features"]
num_features = bundle["numeric_features"]
categories = bundle["category_options"]
ranges = bundle["numeric_ranges"]
metrics = bundle["metrics"]

# ==========================================
# THEME
# ==========================================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@500;700&display=swap');
html, body, [class*="css"] { font-family: 'Inter', -apple-system, sans-serif; }
.stApp { background: radial-gradient(circle at 15% 0%, #0f172a 0%, #060913 55%, #04070f 100%); color: #e2e8f0; }
[data-testid="stHeader"] { background: transparent; }
.block-container { max-width: 1440px; padding-top: 1.4rem; padding-bottom: 3rem; }

.topbar { display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:16px;
  background: linear-gradient(135deg, rgba(15,23,42,.9), rgba(30,41,59,.65)); backdrop-filter: blur(12px);
  border:1px solid rgba(148,163,184,.14); border-radius:18px; padding:20px 28px; margin-bottom:20px;
  box-shadow:0 12px 32px rgba(0,0,0,.35); }
.brand-wrap { display:flex; align-items:center; gap:14px; }
.brand-icon { width:44px; height:44px; border-radius:12px; background:linear-gradient(135deg,#3b82f6,#06b6d4);
  display:flex; align-items:center; justify-content:center; font-size:22px; box-shadow:0 0 24px rgba(59,130,246,.45); }
.brand-title { font-size:24px; font-weight:800; color:#f8fafc; letter-spacing:-.6px; line-height:1.1; }
.brand-sub { font-size:12.5px; color:#94a3b8; margin-top:3px; }
.model-pill { display:flex; align-items:center; gap:10px; background:rgba(15,23,42,.85);
  border:1px solid rgba(56,189,248,.25); padding:9px 16px; border-radius:999px; font-size:12px; font-weight:600; color:#cbd5e1; }
.live-dot { width:8px; height:8px; border-radius:50%; background:#10b981; box-shadow:0 0 10px #10b981; }

[data-testid="stVerticalBlockBorderWrapper"] { background:rgba(15,23,42,.72) !important; backdrop-filter:blur(10px);
  border:1px solid rgba(148,163,184,.12) !important; border-radius:16px !important; padding:8px 12px !important;
  box-shadow:0 8px 24px rgba(0,0,0,.22); }

.kpi-card { background:linear-gradient(180deg, rgba(30,41,59,.55) 0%, rgba(15,23,42,.85) 100%);
  border:1px solid rgba(148,163,184,.14); border-radius:16px; padding:18px 20px; height:100%;
  transition: transform .18s ease, border-color .18s ease; }
.kpi-card:hover { border-color:rgba(56,189,248,.35); transform:translateY(-2px); }
.kpi-eyebrow { font-size:11px; font-weight:700; letter-spacing:.9px; text-transform:uppercase; color:#94a3b8; }
.kpi-num { font-family:'JetBrains Mono', monospace; font-size:28px; font-weight:700; color:#f8fafc; margin:8px 0 4px 0; line-height:1.1; }
.kpi-foot { font-size:12px; color:#64748b; }

.stButton > button { border-radius:10px !important; font-weight:600 !important; font-size:12.5px !important;
  border:1px solid rgba(148,163,184,.2) !important; background:rgba(30,41,59,.7) !important; color:#e2e8f0 !important; transition:all .18s ease !important; }
.stButton > button:hover { border-color:#38bdf8 !important; background:rgba(56,189,248,.15) !important; color:#fff !important; }

.stTabs [data-baseweb="tab-list"] { gap:8px; background:rgba(15,23,42,.7); padding:6px; border-radius:12px; border:1px solid rgba(148,163,184,.12); }
.stTabs [data-baseweb="tab"] { border-radius:8px; padding:8px 18px; color:#94a3b8; font-weight:600; }
.stTabs [aria-selected="true"] { background:linear-gradient(90deg,#2563eb,#0284c7) !important; color:#fff !important; }
div[data-baseweb="select"] > div { background-color:#0f172a !important; border-color:#334155 !important; border-radius:10px !important; }
.section-tag { font-size:11px; font-weight:800; letter-spacing:1.4px; text-transform:uppercase; color:#38bdf8; margin-bottom:4px; }
</style>
""", unsafe_allow_html=True)

# ==========================================
# HELPERS
# ==========================================


def format_duration(total_hours: float) -> str:
    mins = max(0, int(round(total_hours * 60)))
    h, m = divmod(mins, 60)
    return f"{h}h {m}m" if h else f"{m}m"


def models_for(brand: str) -> list:
    """Only offer phone models that actually exist in the training data."""
    known = set(categories["Phone_Model"])
    return [m for m in BRAND_MODELS[brand] if m in known] or list(known)


def os_options_for(brand: str) -> list:
    all_os = list(categories["Operating_System"])
    ios = [o for o in all_os if o.lower().startswith("ios")]
    android = [o for o in all_os if o not in ios]
    return (ios if brand == "Apple" else android) or all_os


PRESET_LEVEL = {"saver": 0.15, "balanced": None, "heavy": 0.85}
PRESET_CHARGE = {"saver": 88, "balanced": 72, "heavy": 38}


def apply_preset(mode: str) -> None:
    level = PRESET_LEVEL[mode]
    for feat in num_features:
        info = ranges[feat]
        span = info["max"] - info["min"]
        if level is None or feat == "Battery_Capacity_mAh":
            val = info["median"]
        elif feat == "Battery_Health_Percent":
            val = info["max"] if mode == "saver" else info["min"] + 0.25 * span
        else:
            val = info["min"] + level * span
        st.session_state[f"w_{feat}"] = float(val)
    st.session_state["w_battery_pct"] = PRESET_CHARGE[mode]


def predict_drain(df: pd.DataFrame):
    """Return (drain %/hr, tree-to-tree std-dev or None).

    The std-dev across the forest's trees is a rough uncertainty signal.
    It is not a formal confidence interval.
    """
    pred = max(float(model.predict(df)[0]), 0.1)
    spread = None
    try:
        pre, forest = model[:-1], model[-1]
        X = pre.transform(df)
        spread = float(np.std([t.predict(X)[0] for t in forest.estimators_]))
    except Exception:  # noqa: BLE001 - model may not be a plain Pipeline
        pass
    return pred, spread


def grouped_importance():
    """Random Forest importances, summed back to the original features."""
    try:
        names = model[:-1].get_feature_names_out()
        imp = model[-1].feature_importances_
    except Exception:  # noqa: BLE001
        return None
    feats = cat_features + num_features
    totals = {f: 0.0 for f in feats}
    by_len = sorted(feats, key=len, reverse=True)
    for name, val in zip(names, imp):
        clean = name.split("__", 1)[-1]
        match = next((f for f in by_len if clean ==
                     f or clean.startswith(f + "_")), None)
        if match:
            totals[match] += float(val)
    return pd.Series(totals).sort_values()


def dark_layout(fig, height, **kw):
    fig.update_layout(
        height=height, margin=dict(l=10, r=15, t=15, b=10),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter", color="#94a3b8", size=12), **kw)
    fig.update_xaxes(gridcolor="rgba(148,163,184,0.10)", zeroline=False)
    fig.update_yaxes(gridcolor="rgba(148,163,184,0.10)", zeroline=False)
    return fig


def discharge_plot(batt_pct, curr_hrs, opt_hrs, accent):
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=[0, curr_hrs], y=[batt_pct, 0], mode="lines",
        name=f"Current ({format_duration(curr_hrs)})",
        line=dict(color=accent, width=3.2), fill="tozeroy",
        fillcolor="rgba(56,189,248,0.10)",
        hovertemplate="<b>%{x:.1f} hrs</b><br>Charge: %{y:.0f}%<extra></extra>"))
    if opt_hrs - curr_hrs >= 0.08:
        fig.add_trace(go.Scatter(
            x=[0, opt_hrs], y=[batt_pct, 0], mode="lines",
            name=f"Tuned ({format_duration(opt_hrs)})",
            line=dict(color="#10b981", width=2.5, dash="dash"),
            hovertemplate="<b>%{x:.1f} hrs</b><br>Tuned: %{y:.0f}%<extra></extra>"))
    fig.add_hline(y=LOW_RESERVE, line_dash="dot", line_color="#ef4444", opacity=0.65,
                  annotation_text=f"{LOW_RESERVE}% low reserve",
                  annotation_font_color="#f87171", annotation_font_size=11)
    dark_layout(fig, 290, hovermode="x unified",
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1))
    fig.update_xaxes(title="Time elapsed (hours), assuming constant drain",
                     range=[0, max(curr_hrs, opt_hrs) * 1.06])
    fig.update_yaxes(title="Battery (%)", range=[0, 105])
    return fig


def status_for(charge, runtime_h, drain):
    if charge <= 15 or runtime_h <= 1.0:
        return "CRITICAL", "#ef4444"
    if charge <= 30:
        return "LOW CHARGE", "#f97316"
    if drain >= 18.0:
        return "HIGH LOAD", "#f97316"
    if charge <= 60:
        return "MODERATE", "#eab308"
    return "OPTIMAL", "#10b981"


def kpi(eyebrow, value, foot, color="#f8fafc"):
    return (f'<div class="kpi-card"><div class="kpi-eyebrow">{eyebrow}</div>'
            f'<div class="kpi-num" style="color:{color};">{value}</div>'
            f'<div class="kpi-foot">{foot}</div></div>')


# ==========================================
# HEADER
# ==========================================
st.markdown(f"""
<div class="topbar">
  <div class="brand-wrap">
    <div class="brand-icon">⚡</div>
    <div>
      <div class="brand-title">{APP_TITLE}</div>
      <div class="brand-sub">Smartphone power telemetry &amp; what-if drain forecasting · by {AUTHOR}</div>
    </div>
  </div>
  <div class="model-pill"><span class="live-dot"></span>
    <span>Random Forest · R² {metrics['R2']:.3f} · MAE {metrics['MAE']:.2f}%/hr</span>
  </div>
</div>
""", unsafe_allow_html=True)

tab_sim, tab_perf, tab_docs = st.tabs([
    "⚡ Simulator & Diagnostics",
    "📈 Model Validation",
    "🧬 About & Limitations",
])

# ==========================================
# TAB 1: SIMULATOR
# ==========================================
with tab_sim:
    col_in, col_out = st.columns([1.05, 1.65], gap="large")

    with col_in:
        with st.container(border=True):
            st.markdown(
                '<div class="section-tag">Scenario presets</div>', unsafe_allow_html=True)
            p1, p2, p3 = st.columns(3)
            p1.button("🌿 Eco", on_click=apply_preset, args=(
                "saver",), use_container_width=True)
            p2.button("⚖️ Balanced", on_click=apply_preset,
                      args=("balanced",), use_container_width=True)
            p3.button("🔥 Heavy", on_click=apply_preset,
                      args=("heavy",), use_container_width=True)

        with st.container(border=True):
            st.markdown(
                '<div class="section-tag">01 · Hardware &amp; environment</div>', unsafe_allow_html=True)
            d1, d2 = st.columns(2)
            brand = d1.selectbox("Brand", list(BRAND_MODELS), key="w_brand")
            phone_model = d2.selectbox(
                "Model", models_for(brand), key=f"w_model_{brand}")
            d3, d4, d5 = st.columns(3)
            operating_system = d3.selectbox(
                "OS", os_options_for(brand), key=f"w_os_{brand}")
            network = d4.selectbox("Network", categories["Network_Type"])
            usage = d5.selectbox("Workload", categories["Primary_Usage"])

        with st.container(border=True):
            st.markdown(
                '<div class="section-tag">02 · Live telemetry</div>', unsafe_allow_html=True)

            def num_slider(feat, label, step):
                info = ranges[feat]
                key = f"w_{feat}"
                st.session_state.setdefault(key, float(info["median"]))
                return st.slider(label, float(info["min"]), float(info["max"]), step=step, key=key)

            st.session_state.setdefault("w_battery_pct", 72)
            current_battery = st.slider(
                "Current charge (%)", 1, 100, key="w_battery_pct")

            s1, s2 = st.columns(2)
            with s1:
                screen_time = num_slider(
                    "Screen_Time_Hours", "Screen time (hrs)", 0.1)
                active_apps = num_slider("Active_Apps", "Active apps", 1.0)
                battery_health = num_slider(
                    "Battery_Health_Percent", "Battery health (%)", 1.0)
                temperature = num_slider(
                    "Device_Temperature_C", "Device temp (°C)", 0.5)
            with s2:
                brightness = num_slider(
                    "Brightness_Percent", "Brightness (%)", 1.0)
                background_apps = num_slider(
                    "Background_Apps", "Background apps", 1.0)
                charge_cycles = num_slider(
                    "Charge_Cycles", "Charge cycles", 1.0)
                capacity = num_slider(
                    "Battery_Capacity_mAh", "Capacity (mAh)", 50.0)

        with st.expander("🎯 What-if tuning targets"):
            st.caption("The tuned scenario lowers these three inputs (never raises them) "
                       "and re-runs the model.")
            br, bg, tp = (ranges["Brightness_Percent"], ranges["Background_Apps"],
                          ranges["Device_Temperature_C"])
            t_bright = st.slider("Brightness cap (%)", float(br["min"]), float(br["max"]),
                                 float(br["min"] + 0.30 * (br["max"] - br["min"])), 1.0)
            t_bg = st.slider("Background apps cap", float(bg["min"]), float(bg["max"]),
                             float(bg["min"] + 0.20 * (bg["max"] - bg["min"])), 1.0)
            t_temp = st.slider("Temperature target (°C)", float(tp["min"]), float(tp["max"]),
                               float(tp["min"] + 0.30 * (tp["max"] - tp["min"])), 0.5)

    # ---------- inference ----------
    row = {
        "Phone_Brand": brand, "Phone_Model": phone_model,
        "Operating_System": operating_system, "Network_Type": network,
        "Primary_Usage": usage, "Screen_Time_Hours": screen_time,
        "Brightness_Percent": brightness, "Active_Apps": active_apps,
        "Background_Apps": background_apps, "Battery_Health_Percent": battery_health,
        "Charge_Cycles": charge_cycles, "Device_Temperature_C": temperature,
        "Battery_Capacity_mAh": capacity,
    }
    input_df = pd.DataFrame([row], columns=cat_features + num_features)

    drain, spread = predict_drain(input_df)
    runtime = current_battery / drain
    if spread:
        rt_lo = current_battery / (drain + spread)
        rt_hi = current_battery / max(drain - spread, 0.1)
        runtime_foot = f"likely {format_duration(rt_lo)} – {format_duration(rt_hi)}"
    else:
        runtime_foot = "until 0% reserve"

    opt_df = input_df.copy()
    opt_df["Brightness_Percent"] = min(brightness, t_bright)
    opt_df["Background_Apps"] = min(background_apps, t_bg)
    opt_df["Device_Temperature_C"] = min(temperature, t_temp)
    opt_drain, _ = predict_drain(opt_df)
    opt_runtime = current_battery / opt_drain
    gain = opt_runtime - runtime

    status_label, status_color = status_for(current_battery, runtime, drain)

    # ---------- outputs ----------
    with col_out:
        with st.container(border=True):
            left, right = st.columns([1.4, 1])
            left.markdown(f"""
            <div style="padding:4px 2px;">
              <span style="display:inline-block;padding:4px 10px;border-radius:999px;font-size:10.5px;font-weight:800;
                letter-spacing:.8px;background:{status_color}22;color:{status_color};border:1px solid {status_color}55;">{status_label}</span>
              <div style="font-size:24px;font-weight:800;color:#f8fafc;margin-top:8px;letter-spacing:-.4px;">{brand} {phone_model}</div>
              <div style="font-size:13px;color:#94a3b8;margin-top:2px;">{operating_system} · {network} · {usage.title()} · {int(capacity)} mAh</div>
            </div>""", unsafe_allow_html=True)
            fill = status_color if current_battery <= 30 else "#38bdf8"
            right.markdown(f"""
            <div style="display:flex;align-items:center;justify-content:flex-end;height:100%;padding-top:10px;gap:14px;">
              <div style="display:flex;align-items:center;">
                <div style="width:128px;height:46px;border:2.5px solid #475569;border-radius:10px;padding:4px;background:#090e1a;">
                  <div style="width:{current_battery}%;height:100%;border-radius:5px;background:linear-gradient(90deg,{fill},#60a5fa);"></div>
                </div>
                <div style="width:6px;height:18px;background:#475569;border-radius:0 4px 4px 0;margin-left:2px;"></div>
              </div>
              <div style="font-family:'JetBrains Mono',monospace;font-size:30px;font-weight:800;color:#f8fafc;">{current_battery}%</div>
            </div>""", unsafe_allow_html=True)

        gain_txt = f"+{format_duration(gain)}" if gain >= 0.08 else "0m"
        gain_foot = (f"Tuned drain: {opt_drain:.2f}%/hr" if gain >= 0.08
                     else "No gain predicted for these targets")
        health_color = "#10b981" if battery_health >= 85 else "#f59e0b"
        st.markdown(
            '<div style="display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px;margin:12px 0;">'
            + kpi("Hourly drain", f"{drain:.2f}%",
                  "per hour (predicted)", "#38bdf8")
            + kpi("Est. runtime", format_duration(runtime), runtime_foot)
            + kpi("Recoverable", gain_txt, gain_foot, "#10b981")
            + kpi("Cell health", f"{int(battery_health)}%",
                  f"{int(charge_cycles)} charge cycles", health_color)
            + "</div>", unsafe_allow_html=True)

        with st.container(border=True):
            st.markdown(
                '<div class="section-tag">Discharge trajectory forecast</div>', unsafe_allow_html=True)
            st.plotly_chart(
                discharge_plot(current_battery, runtime, opt_runtime,
                               "#38bdf8" if current_battery > 30 else status_color),
                use_container_width=True, config={"displayModeBar": False})

        with st.container(border=True):
            st.markdown(
                '<div class="section-tag">Bottleneck diagnostics</div>', unsafe_allow_html=True)
            notes = []
            if brightness > ranges["Brightness_Percent"]["median"] * 1.15:
                notes.append(f"🔆 **Display ({int(brightness)}%):** brightness is well above typical. "
                             f"The tuned scenario caps it at {int(min(brightness, t_bright))}%.")
            if temperature > ranges["Device_Temperature_C"]["median"] * 1.08:
                notes.append(f"🌡️ **Thermal ({temperature:.1f}°C):** hotter than typical; "
                             "heat usually goes with heavier drain.")
            if background_apps > ranges["Background_Apps"]["median"] * 1.2:
                notes.append(f"⚙️ **Background apps ({int(background_apps)}):** above typical; "
                             "trimming them may lower idle drain.")
            if battery_health < ranges["Battery_Health_Percent"]["median"] * 0.92:
                notes.append(f"🔋 **Cell health ({int(battery_health)}%):** degraded cells "
                             "shorten real-world runtime.")
            if current_battery <= LOW_RESERVE:
                notes.append(
                    f"⚡ **Low charge:** below {LOW_RESERVE}%, so recharge soon.")
            if not notes:
                notes.append(
                    "✅ **Efficient envelope:** display, thermal and background load look balanced.")
            for n in notes:
                st.markdown(n)

        report = pd.DataFrame([{**row, "Charge_%": current_battery,
                                "Pred_Drain_%/hr": round(drain, 3),
                                "Est_Runtime_hrs": round(runtime, 2),
                                "Tuned_Drain_%/hr": round(opt_drain, 3),
                                "Tuned_Runtime_hrs": round(opt_runtime, 2)}])
        st.download_button("⬇️ Download this scenario (CSV)", report.to_csv(index=False),
                           file_name="battery_scenario.csv", mime="text/csv")

# ==========================================
# TAB 2: VALIDATION
# ==========================================
with tab_perf:
    actual = np.asarray(bundle["actual_values"]).flatten()
    predicted = np.asarray(bundle["predicted_values"]).flatten()
    resid = predicted - actual
    baseline_mae = float(np.mean(np.abs(actual - actual.mean())))

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("MAE", f"{metrics['MAE']:.3f} %/hr",
              help="Average absolute error of the held-out predictions.")
    m2.metric("RMSE", f"{metrics['RMSE']:.3f} %/hr")
    m3.metric("R²", f"{metrics['R2']:.4f}")
    m4.metric("Baseline MAE", f"{baseline_mae:.3f} %/hr",
              delta=f"{(1 - metrics['MAE'] / baseline_mae) * 100:.0f}% better with the model",
              help="Error if you always predicted the average drain.")

    c1, c2 = st.columns(2)
    with c1, st.container(border=True):
        st.markdown(
            '<div class="section-tag">Actual vs predicted (test set)</div>', unsafe_allow_html=True)
        lo, hi = float(min(actual.min(), predicted.min())), float(
            max(actual.max(), predicted.max()))
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=actual, y=predicted, mode="markers", name="Test predictions",
            marker=dict(size=7, color=np.abs(resid), colorscale="Tealgrn", opacity=0.8,
                        colorbar=dict(title="Abs err", thickness=12)),
            hovertemplate="Actual: %{x:.2f}<br>Predicted: %{y:.2f}<extra></extra>"))
        fig.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines", name="Perfect fit",
                                 line=dict(color="#f59e0b", width=2, dash="dash")))
        dark_layout(fig, 380, legend=dict(
            orientation="h", yanchor="bottom", y=1.02))
        fig.update_xaxes(title="Actual drain (%/hr)")
        fig.update_yaxes(title="Predicted drain (%/hr)")
        st.plotly_chart(fig, use_container_width=True,
                        config={"displayModeBar": False})

    with c2, st.container(border=True):
        st.markdown(
            '<div class="section-tag">Residual distribution</div>', unsafe_allow_html=True)
        fig = go.Figure(go.Histogram(x=resid, nbinsx=30,
                        marker_color="#38bdf8", opacity=0.85))
        fig.add_vline(x=0, line_dash="dash", line_color="#f59e0b")
        dark_layout(fig, 380, showlegend=False)
        fig.update_xaxes(title="Prediction error (predicted − actual, %/hr)")
        fig.update_yaxes(title="Count")
        st.plotly_chart(fig, use_container_width=True,
                        config={"displayModeBar": False})
        st.caption(f"Mean error (bias): {resid.mean():+.3f} %/hr · "
                   f"Std of errors: {resid.std():.3f} %/hr")

    imp = grouped_importance()
    if imp is not None:
        with st.container(border=True):
            st.markdown('<div class="section-tag">What drives the predictions (feature importance)</div>',
                        unsafe_allow_html=True)
            fig = go.Figure(go.Bar(x=imp.values, y=[n.replace("_", " ") for n in imp.index],
                                   orientation="h", marker_color="#38bdf8"))
            dark_layout(fig, 360, showlegend=False)
            fig.update_xaxes(title="Share of total importance")
            st.plotly_chart(fig, use_container_width=True,
                            config={"displayModeBar": False})
            st.caption("Importance shows what the model relies on, not what physically "
                       "causes drain.")

# ==========================================
# TAB 3: ABOUT
# ==========================================
with tab_docs:
    with st.container(border=True):
        st.markdown(f"""
### {APP_TITLE}: overview
- **Model:** `RandomForestRegressor` inside a scikit-learn pipeline (one-hot encoding for categorical features + numeric features).
- **Target:** battery drain in % per hour. Runtime is derived as `charge ÷ drain`.
- **What-if simulation:** a second model pass with lower brightness, fewer background apps and a cooler device.
- **Uncertainty:** the runtime range comes from the spread across the forest's individual trees.

### Limitations
- Forecasts are **statistical estimates**, not live hardware readings.
- The what-if tool shows what the model *associates* with lower drain. It does not prove that changing one setting causes the saving, because temperature, for example, is partly a *result* of heavy usage.
- The discharge curve assumes **constant drain**. Real batteries discharge non-linearly.
- Accuracy is limited to the phone models and value ranges in the training data.
""")
        st.markdown("**Input feature schema**")
        schema = pd.DataFrame(
            [{"Feature": f, "Type": "Numeric", "Min": ranges[f]["min"],
              "Median": ranges[f]["median"], "Max": ranges[f]["max"]} for f in num_features]
            + [{"Feature": f, "Type": "Categorical",
                "Min": "", "Median": "", "Max": f"{len(categories[f])} options"} for f in cat_features])
        st.dataframe(schema, use_container_width=True, hide_index=True)
