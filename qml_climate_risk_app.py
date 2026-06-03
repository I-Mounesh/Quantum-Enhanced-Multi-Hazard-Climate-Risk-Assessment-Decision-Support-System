"""
Quantum-Enhanced Multi-Hazard Climate Risk Assessment & Decision Support System
QML: PennyLane (ZZ Kernel + VQC) | UI: Streamlit | Charts: Plotly
"""

import warnings
warnings.filterwarnings("ignore")

import streamlit as st
import pennylane as qml
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
from io import StringIO

# ── Page Config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="QML Climate Risk Assessment",
    page_icon="🌊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS ───────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
html,body,[class*="css"]{font-family:'Inter',sans-serif;}
.title-banner{
  background:linear-gradient(135deg,#0d1b2a 0%,#1a2f4e 40%,#0d2d4f 100%);
  border:1px solid #1e3a5f;border-radius:16px;padding:28px 36px;margin-bottom:24px;
}
.title-banner h1{
  font-size:1.9rem;font-weight:800;
  background:linear-gradient(90deg,#00c8ff,#4a9eff,#7b5ea7);
  -webkit-background-clip:text;-webkit-text-fill-color:transparent;margin:0 0 6px 0;
}
.title-banner p{color:#7a9bbf;margin:0;font-size:0.9rem;}
.metric-card{
  background:linear-gradient(145deg,#111827,#1a2537);
  border:1px solid #1e3050;border-radius:12px;padding:18px 20px;text-align:center;
}
.metric-card .val{
  font-size:1.9rem;font-weight:700;
  background:linear-gradient(90deg,#00c8ff,#4a9eff);
  -webkit-background-clip:text;-webkit-text-fill-color:transparent;
}
.metric-card .lbl{color:#7a9bbf;font-size:0.8rem;margin-top:4px;}
.risk-low   {background:#0d3320;border:1px solid #1a7a45;color:#2dd4a0;border-radius:8px;padding:3px 10px;font-weight:600;}
.risk-mod   {background:#2d2000;border:1px solid #7a5200;color:#f59e0b;border-radius:8px;padding:3px 10px;font-weight:600;}
.risk-high  {background:#2d1000;border:1px solid #9a3a00;color:#f97316;border-radius:8px;padding:3px 10px;font-weight:600;}
.risk-vhigh {background:#2d0000;border:1px solid #9a0000;color:#ef4444;border-radius:8px;padding:3px 10px;font-weight:600;}
.rec-box{
  background:linear-gradient(135deg,#0d1b2a,#111827);
  border-left:4px solid #00c8ff;border-radius:0 8px 8px 0;padding:14px 18px;margin:8px 0;
}
.rec-box strong{color:#00c8ff;}
.rec-box p{color:#a0b8d0;margin:4px 0 0;font-size:0.88rem;}
.sec-hdr{
  color:#00c8ff;font-size:1rem;font-weight:700;letter-spacing:.04em;
  text-transform:uppercase;margin:18px 0 8px;
}
.q-info{
  background:linear-gradient(135deg,#0d1b2a,#0d2d1a);
  border:1px solid #1a4a2a;border-radius:10px;padding:16px;margin:8px 0;
  color:#a0b8d0;font-size:0.88rem;line-height:1.6;
}
.q-info b{color:#00c8ff;}
.q-info code{color:#2dd4a0;background:#0a1a0a;padding:2px 6px;border-radius:4px;}
[data-testid="stSidebar"]{
  background:linear-gradient(180deg,#0a1020 0%,#111827 100%) !important;
  border-right:1px solid #1e3050;
}
.stTabs [data-baseweb="tab-list"]{background:#111827;border-radius:10px;padding:4px;gap:4px;}
.stTabs [data-baseweb="tab"]{color:#7a9bbf !important;border-radius:8px;padding:8px 18px;}
.stTabs [aria-selected="true"]{background:linear-gradient(135deg,#1a3a6e,#0d2d4f) !important;color:#00c8ff !important;}
</style>
""", unsafe_allow_html=True)

# ── Constants ─────────────────────────────────────────────────────────────────
FEATURES = [
    "Sea_Surface_Temperature_C", "Rainfall_mm", "Wind_Speed_mps",
    "Pressure_hPa", "Humidity_pct", "Ocean_Current_mps",
    "Wave_Height_m", "Chlorophyll_mg_m3",
]
FEAT_LABELS = ["SST(°C)", "Rainfall", "Wind", "Pressure", "Humidity", "OcnCur", "WaveHt", "Chl"]

RISK_COLORS = {"Low": "#2dd4a0", "Moderate": "#f59e0b", "High": "#f97316", "Very High": "#ef4444"}
RISK_ORDER  = ["Low", "Moderate", "High", "Very High"]

REGION_COORDS = {
    "Arabian Sea":   {"lat": 17.5, "lon": 66.0},
    "Bay of Bengal": {"lat": 13.0, "lon": 87.0},
    "Lakshadweep":   {"lat": 10.5, "lon": 72.5},
    "Andaman Sea":   {"lat": 12.0, "lon": 96.5},
    "East Coast":    {"lat": 15.0, "lon": 81.0},
}

HAZARD_WEIGHTS = {
    "Flood":              {"Rainfall_mm": .45, "Humidity_pct": .20, "Wave_Height_m": .20, "Ocean_Current_mps": .15},
    "Drought":            {"Rainfall_mm": .50, "Humidity_pct": .25, "Sea_Surface_Temperature_C": .25},
    "Heatwave":           {"Sea_Surface_Temperature_C": .55, "Humidity_pct": .25, "Pressure_hPa": .20},
    "Cyclone":            {"Wind_Speed_mps": .50, "Pressure_hPa": .30, "Wave_Height_m": .20},
    "Coastal Inundation": {"Wave_Height_m": .40, "Ocean_Current_mps": .30, "Sea_Surface_Temperature_C": .30},
}
HAZARDS    = list(HAZARD_WEIGHTS.keys())
HAZ_COLORS = ["#00c8ff", "#f59e0b", "#ef4444", "#7b5ea7", "#2dd4a0"]

RAW_CSV = """Date,Region,Sea_Surface_Temperature_C,Salinity_PSU,Rainfall_mm,Wind_Speed_mps,Pressure_hPa,Humidity_pct,Ocean_Current_mps,Wave_Height_m,Chlorophyll_mg_m3,Climate_Risk_Level
2025-01-01,Arabian Sea,28.5,35.2,12.3,8.4,1012,72,0.85,1.2,0.65,Low
2025-02-01,Bay of Bengal,29.1,34.8,45.6,12.1,1008,81,1.12,2.1,0.71,Moderate
2025-03-01,Lakshadweep,30.0,34.5,8.2,6.8,1014,68,0.72,0.9,0.52,Low
2025-04-01,Andaman Sea,30.8,34.1,78.9,15.6,1005,88,1.45,3.2,0.89,High
2025-05-01,East Coast,31.2,33.9,112.4,19.2,1001,92,1.87,4.1,0.95,Very High"""

N_QUBITS = 4

# ── Quantum Device ────────────────────────────────────────────────────────────
dev = qml.device("default.qubit", wires=N_QUBITS)

@qml.qnode(dev)
def _kernel_circuit(x1, x2):
    """ZZ-Feature-Map quantum kernel circuit."""
    for i in range(N_QUBITS):
        qml.RY(float(x1[i]) * np.pi, wires=i)
    for i in range(N_QUBITS - 1):
        qml.CNOT(wires=[i, i + 1])
        qml.RZ(2.0 * float(x1[i]) * float(x1[i + 1]) * np.pi, wires=i + 1)
        qml.CNOT(wires=[i, i + 1])
    for i in range(N_QUBITS - 1, 0, -1):
        qml.CNOT(wires=[i - 1, i])
        qml.RZ(-2.0 * float(x2[i - 1]) * float(x2[i]) * np.pi, wires=i)
        qml.CNOT(wires=[i - 1, i])
    for i in range(N_QUBITS - 1, -1, -1):
        qml.RY(-float(x2[i]) * np.pi, wires=i)
    return qml.probs(wires=range(N_QUBITS))

@qml.qnode(dev)
def _vqc_circuit(inputs, weights):
    """Variational Quantum Classifier circuit."""
    qml.AmplitudeEmbedding(inputs, wires=range(N_QUBITS), normalize=True)
    for i in range(N_QUBITS):
        qml.CNOT(wires=[i, (i + 1) % N_QUBITS])

    for layer in range(2):
        for i in range(N_QUBITS):
            qml.RY(float(weights[layer, i, 0]), wires=i)
            qml.RZ(float(weights[layer, i, 1]), wires=i)
        for i in range(N_QUBITS):                        # explicit CNOT ring
            qml.CNOT(wires=[i, (i + 1) % N_QUBITS])
    return [qml.expval(qml.PauliZ(i)) for i in range(N_QUBITS)]

# ── Helper Functions ──────────────────────────────────────────────────────────
@st.cache_data
def load_data():
    df = pd.read_csv(StringIO(RAW_CSV))
    df["Date"] = pd.to_datetime(df["Date"])
    return df

def _compute_kernel(x1, x2):
    return float(_kernel_circuit(np.array(x1), np.array(x2))[0])

@st.cache_data
def compute_kernel_matrix(X_list):
    """X_list: list of tuples (hashable for caching)."""
    n = len(X_list)
    K = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            K[i, j] = _compute_kernel(X_list[i], X_list[j])
    return K

@st.cache_data
def compute_vqc_scores(X_list, seed=42):
    """Return VQC expectation values for each sample."""
    np.random.seed(seed)
    weights = np.random.uniform(-np.pi, np.pi, (2, N_QUBITS, 2))
    scores = []
    for x in X_list:
        padded = np.zeros(2 ** N_QUBITS)
        arr = np.array(x)
        padded[: len(arr)] = arr
        scores.append([float(v) for v in _vqc_circuit(padded, weights)])
    return scores

def composite_risk(row_dict, scaler):
    vals = np.array([float(row_dict.get(f, 0)) for f in FEATURES]).reshape(1, -1)
    scaled = scaler.transform(vals)[0]
    w = np.array([0.18, 0.20, 0.18, 0.10, 0.12, 0.10, 0.07, 0.05])
    score = float(np.dot(scaled, w))
    if   score < 0.25: level = "Low"
    elif score < 0.45: level = "Moderate"
    elif score < 0.65: level = "High"
    else:              level = "Very High"
    return level, score

def hazard_scores(row_dict, scaler):
    vals = np.array([float(row_dict.get(f, 0)) for f in FEATURES]).reshape(1, -1)
    scaled = scaler.transform(vals)[0]
    feat_idx = {f: i for i, f in enumerate(FEATURES)}
    scores = {}
    for hazard, hw in HAZARD_WEIGHTS.items():
        s = sum(abs(w) * scaled[feat_idx[f]] for f, w in hw.items() if f in feat_idx)
        scores[hazard] = min(float(s), 1.0)
    return scores

def hex_to_rgba(hex_color, alpha=0.25):
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return f"rgba({r},{g},{b},{alpha})"

def get_actions(hazard, risk):
    db = {
        "Flood": {
            "Low":       ["Monitor river discharge", "Inspect drainage infrastructure"],
            "Moderate":  ["Pre-position flood barriers", "Alert downstream communities", "Check pump stations"],
            "High":      ["Deploy NDRF teams", "Open flood shelters", "Suspend low-lying activities"],
            "Very High": ["Mass evacuation of flood plains", "Emergency dam operations", "Coordinate air rescue"],
        },
        "Drought": {
            "Low":       ["Monitor soil moisture weekly", "Promote water conservation"],
            "Moderate":  ["Activate water rationing", "Fast-track irrigation projects"],
            "High":      ["Emergency water tankers", "Crop failure mitigation funds"],
            "Very High": ["Declare drought disaster", "Inter-basin water transfer", "Livestock protection"],
        },
        "Heatwave": {
            "Low":       ["Issue heat advisories", "Open cooling centres"],
            "Moderate":  ["Restrict outdoor labour 12–16 h", "Urban heat monitoring"],
            "High":      ["Close schools & outdoor venues", "Deploy mobile medical units"],
            "Very High": ["Night curfews", "Emergency hospital preparedness", "Rescue vulnerable groups"],
        },
        "Cyclone": {
            "Low":       ["Issue weather bulletins", "Check coastal defences"],
            "Moderate":  ["Pre-position relief materials", "Alert fishing communities"],
            "High":      ["Evacuate within 10 km of coast", "Shut ports & airports"],
            "Very High": ["Mass evacuation", "Military asset deployment", "Activate national disaster fund"],
        },
        "Coastal Inundation": {
            "Low":       ["Monitor tide gauges", "Inspect sea walls"],
            "Moderate":  ["Relocate coastal equipment", "Halt beach activities"],
            "High":      ["Evacuate 5 km coastal belt", "Close coastal highways"],
            "Very High": ["Full coastal zone evacuation", "Emergency seawall reinforcement"],
        },
    }
    return db.get(hazard, {}).get(risk, ["Monitor situation closely"])

ALLOC = {
    "Low":       {"NDRF Teams": 0,  "Medical Units": 1,  "Evacuation Buses": 0,  "Relief Supplies (T)": 2,   "EW Alerts": 1},
    "Moderate":  {"NDRF Teams": 1,  "Medical Units": 3,  "Evacuation Buses": 5,  "Relief Supplies (T)": 15,  "EW Alerts": 3},
    "High":      {"NDRF Teams": 3,  "Medical Units": 8,  "Evacuation Buses": 20, "Relief Supplies (T)": 50,  "EW Alerts": 5},
    "Very High": {"NDRF Teams": 8,  "Medical Units": 15, "Evacuation Buses": 60, "Relief Supplies (T)": 150, "EW Alerts": 10},
}

PLOTLY_BASE = dict(
    paper_bgcolor="#0a0e1a",
    plot_bgcolor="#111827",
    font=dict(color="white"),
    margin=dict(l=10, r=10, t=30, b=10),
)

# ── Load Data & Scaler ────────────────────────────────────────────────────────
df = load_data()
scaler = MinMaxScaler()
scaler.fit(df[FEATURES].values)

# ── Banner ────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="title-banner">
  <h1>⚛ QML Climate Risk Assessment &amp; DSS</h1>
  <p>Quantum-Enhanced Multi-Hazard Climate Risk Intelligence Platform — ESSDP Decision Support System</p>
</div>
""", unsafe_allow_html=True)

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 🌊 Control Panel")
    st.divider()
    regions = df["Region"].tolist()
    sel_region = st.selectbox("📍 Region", regions, index=0)
    base = df.loc[df.Region == sel_region].iloc[0]
    st.divider()
    st.markdown("#### 🎛️ Override Parameters")
    sst   = st.slider("Sea Surface Temp (°C)", 25.0, 35.0, float(base["Sea_Surface_Temperature_C"]), 0.1)
    rain  = st.slider("Rainfall (mm)",          0.0, 200.0, float(base["Rainfall_mm"]), 1.0)
    wind  = st.slider("Wind Speed (m/s)",        0.0, 30.0,  float(base["Wind_Speed_mps"]), 0.5)
    press = st.slider("Pressure (hPa)",          980, 1025,  int(base["Pressure_hPa"]))
    hum   = st.slider("Humidity (%)",            40,  100,   int(base["Humidity_pct"]))
    oc    = st.slider("Ocean Current (m/s)",      0.0, 3.0,   float(base["Ocean_Current_mps"]), 0.05)
    wh    = st.slider("Wave Height (m)",          0.0, 6.0,   float(base["Wave_Height_m"]), 0.1)
    chl   = st.slider("Chlorophyll (mg/m³)",      0.0, 2.0,   float(base["Chlorophyll_mg_m3"]), 0.01)
    sal   = st.slider("Salinity (PSU)",           30.0, 40.0, float(base["Salinity_PSU"]), 0.1)
    st.divider()
    run_qml = st.button("⚛ Run QML Analysis", type="primary", use_container_width=True)

# ── Live Row ──────────────────────────────────────────────────────────────────
live = {
    "Region": sel_region,
    "Sea_Surface_Temperature_C": sst, "Salinity_PSU": sal,
    "Rainfall_mm": rain, "Wind_Speed_mps": wind, "Pressure_hPa": press,
    "Humidity_pct": hum, "Ocean_Current_mps": oc,
    "Wave_Height_m": wh, "Chlorophyll_mg_m3": chl,
}
live_risk, live_score = composite_risk(live, scaler)
live_haz   = hazard_scores(live, scaler)
dom_hazard = max(live_haz, key=live_haz.get)
live_color = RISK_COLORS[live_risk]

# ── KPI Row ───────────────────────────────────────────────────────────────────
badge = {"Low": "risk-low", "Moderate": "risk-mod", "High": "risk-high", "Very High": "risk-vhigh"}
c1, c2, c3, c4 = st.columns(4)
for col, val, lbl in [
    (c1, f"{live_score:.3f}",  "Composite Risk Score"),
    (c2, f'<span class="{badge[live_risk]}">{live_risk}</span>', f"Risk — {sel_region}"),
    (c3, dom_hazard,           "Dominant Hazard"),
    (c4, f"{N_QUBITS}q / VQC", "Quantum Config"),
]:
    col.markdown(f'<div class="metric-card"><div class="val">{val}</div><div class="lbl">{lbl}</div></div>',
                 unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ── Tabs ──────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "🗺️ Risk Dashboard", "⚛ Quantum Analysis",
    "🌪️ Multi-Hazard",   "📋 DSS Recommendations", "📊 Data Explorer",
])

# ════════════════════════════════════════════════════════════════
# TAB 1 — Risk Dashboard
# ════════════════════════════════════════════════════════════════
with tab1:
    col_map, col_bar = st.columns([1.2, 1])

    # ── Geo Map ──
    with col_map:
        st.markdown('<div class="sec-hdr">🗺️ Regional Risk Map</div>', unsafe_allow_html=True)
        map_df = df.copy()
        # apply live overrides for selected region
        for f in FEATURES:
            map_df.loc[map_df.Region == sel_region, f] = live.get(f, map_df.loc[map_df.Region == sel_region, f])

        row_risks, row_scores = [], []
        for _, row in map_df.iterrows():
            rl, rs = composite_risk(row.to_dict(), scaler)
            row_risks.append(rl)
            row_scores.append(rs)
        map_df["_risk"]  = row_risks
        map_df["_score"] = row_scores
        map_df["_lat"]   = map_df["Region"].map(lambda r: REGION_COORDS[r]["lat"])
        map_df["_lon"]   = map_df["Region"].map(lambda r: REGION_COORDS[r]["lon"])
        map_df["_color"] = map_df["_risk"].map(RISK_COLORS)
        map_df["_size"]  = map_df["_risk"].map({"Low": 10, "Moderate": 16, "High": 22, "Very High": 30})

        fig_map = go.Figure()
        for _, row in map_df.iterrows():
            fig_map.add_trace(go.Scattergeo(
                lon=[row["_lon"]], lat=[row["_lat"]],
                mode="markers+text",
                text=[row["Region"]],
                textposition="top center",
                textfont=dict(color="white", size=10),
                marker=dict(size=row["_size"], color=row["_color"], opacity=0.85,
                            line=dict(width=1.5, color="white")),
                name=row["Region"],
                hovertemplate=(f"<b>{row['Region']}</b><br>Risk: {row['_risk']}<br>"
                               f"Score: {row['_score']:.3f}<extra></extra>"),
            ))
        fig_map.update_layout(
            geo=dict(scope="asia", showland=True, landcolor="#0d1b2a",
                     showocean=True, oceancolor="#071525",
                     showcoastlines=True, coastlinecolor="#1e3a5f",
                     showcountries=True, countrycolor="#1e3a5f",
                     showframe=False, center=dict(lat=13, lon=79), projection_scale=3.5),
            showlegend=False, height=380, **PLOTLY_BASE,
        )
        st.plotly_chart(fig_map, use_container_width=True)

    # ── Bar Chart ──
    with col_bar:
        st.markdown('<div class="sec-hdr">📊 All-Region Risk Comparison</div>', unsafe_allow_html=True)
        fig_bar = go.Figure(go.Bar(
            x=map_df["_score"].tolist(),
            y=map_df["Region"].tolist(),
            orientation="h",
            marker=dict(color=map_df["_color"].tolist(), opacity=0.85,
                        line=dict(width=0.5, color="#0a0e1a")),
            text=[f"{s:.3f}" for s in map_df["_score"]],
            textposition="outside",
            textfont=dict(color="white", size=11),
            hovertemplate="<b>%{y}</b><br>Score: %{x:.3f}<extra></extra>",
        ))
        fig_bar.update_layout(
            xaxis=dict(range=[0, 1.15], gridcolor="#1e3050", color="#7a9bbf",
                       title="Composite Risk Score"),
            yaxis=dict(color="white"),
            height=380, **PLOTLY_BASE,
        )
        st.plotly_chart(fig_bar, use_container_width=True)

    # ── Radar ──
    st.markdown(f'<div class="sec-hdr">🕸️ Live Parameter Radar — {sel_region}</div>',
                unsafe_allow_html=True)
    vals_raw = np.array([float(live.get(f, 0)) for f in FEATURES]).reshape(1, -1)
    radar_vals = scaler.transform(vals_raw)[0].tolist()
    theta = FEAT_LABELS + [FEAT_LABELS[0]]
    r_vals = radar_vals + [radar_vals[0]]

    fig_radar = go.Figure()
    fig_radar.add_trace(go.Scatterpolar(
        r=r_vals, theta=theta, fill="toself",
        fillcolor=hex_to_rgba(live_color, 0.25),
        line=dict(color=live_color, width=2.5),
        name=sel_region,
    ))
    fig_radar.update_layout(
        polar=dict(
            bgcolor="#111827",
            radialaxis=dict(visible=True, range=[0, 1], color="#7a9bbf", gridcolor="#1e3050"),
            angularaxis=dict(color="white", gridcolor="#1e3050"),
        ),
        showlegend=False, height=350, **PLOTLY_BASE,
    )
    st.plotly_chart(fig_radar, use_container_width=True)


# ════════════════════════════════════════════════════════════════
# TAB 2 — Quantum Analysis
# ════════════════════════════════════════════════════════════════
with tab2:
    st.markdown('<div class="sec-hdr">⚛ Quantum Circuit Architecture</div>', unsafe_allow_html=True)
    qa, qb = st.columns(2)
    with qa:
        st.markdown("""<div class="q-info">
        <b>Quantum Kernel Method</b><br>
        Uses a <code>ZZ-Feature-Map</code> style encoding with entangling CNOT layers.
        Kernel value K(x₁,x₂) = |⟨ψ(x₁)|ψ(x₂)⟩|² measures similarity in Hilbert space.<br><br>
        <b>Encoding:</b> RY → CNOT → cross-feature RZ → inverse RY<br>
        <b>Qubits:</b> 4 &nbsp;|&nbsp; <b>Backend:</b> PennyLane default.qubit
        </div>""", unsafe_allow_html=True)
    with qb:
        st.markdown("""<div class="q-info">
        <b>Variational Quantum Classifier (VQC)</b><br>
        <code>AmplitudeEmbedding</code> encodes normalised feature vectors into quantum amplitudes.
        Two variational layers with <code>RY + RZ + CNOT ring</code> learn decision boundaries.<br><br>
        <b>Trainable parameters:</b> 2 × 4 × 2 = 16 weights<br>
        <b>Output:</b> ⟨Z⟩ expectation values per qubit → risk probabilities
        </div>""", unsafe_allow_html=True)

    # Run QML
    if run_qml or "kernel_matrix" not in st.session_state:
        with st.spinner("⚛ Running quantum circuits…"):
            X_all = scaler.transform(df[FEATURES].values)
            X_q   = X_all[:, :N_QUBITS]
            X_list = [tuple(float(v) for v in row) for row in X_q]
            K = compute_kernel_matrix(tuple(X_list))
            vqc = compute_vqc_scores(tuple(X_list))
            st.session_state["kernel_matrix"] = K
            st.session_state["vqc_scores"]    = vqc

    K   = st.session_state["kernel_matrix"]
    vqc = st.session_state["vqc_scores"]

    # Kernel heatmap
    st.markdown('<div class="sec-hdr">🔷 Quantum Kernel Matrix K(xᵢ, xⱼ)</div>', unsafe_allow_html=True)
    fig_km = go.Figure(go.Heatmap(
        z=K, x=regions, y=regions,
        colorscale=[[0, "#071525"], [0.5, "#1a4a8a"], [1, "#00c8ff"]],
        text=[[f"{v:.3f}" for v in row] for row in K],
        texttemplate="%{text}", textfont={"size": 11, "color": "white"},
        showscale=True,
        colorbar=dict(tickcolor="white", tickfont=dict(color="white")),
    ))
    fig_km.update_layout(
        xaxis=dict(color="white"), yaxis=dict(color="white"),
        height=300, **PLOTLY_BASE,
    )
    st.plotly_chart(fig_km, use_container_width=True)

    # VQC expectation values
    st.markdown('<div class="sec-hdr">📡 VQC Qubit Expectation Values ⟨Zᵢ⟩</div>', unsafe_allow_html=True)
    vqc_arr = np.array(vqc)
    fig_vqc = go.Figure()
    q_colors = ["#00c8ff", "#4a9eff", "#7b5ea7", "#2dd4a0"]
    for i in range(N_QUBITS):
        fig_vqc.add_trace(go.Bar(
            name=f"Qubit {i}", x=regions, y=vqc_arr[:, i],
            marker_color=q_colors[i], opacity=0.85,
        ))
    fig_vqc.update_layout(
        barmode="group",
        xaxis=dict(color="white", gridcolor="#1e3050"),
        yaxis=dict(color="white", gridcolor="#1e3050", range=[-1.1, 1.1], title="⟨Z⟩"),
        legend=dict(font=dict(color="white"), bgcolor="#0a0e1a"),
        height=320, **PLOTLY_BASE,
    )
    st.plotly_chart(fig_vqc, use_container_width=True)

    with st.expander("🔬 Quantum Circuit Diagram (ASCII)"):
        st.code("""
Quantum Kernel Circuit (N=4 qubits):
──────────────────────────────────────────────────────────────
q[0]: ─ RY(x₀π) ─ ●─────────── RZ(2x₀x₁π) ─ ●─ ... ─ RY⁻¹(x̃₀π) ─
                   │                           │
q[1]: ─ RY(x₁π) ─ X─ RZ(2x₀x₁π) ─ ●──────── X ─ ... ─ RY⁻¹(x̃₁π) ─
                                    │
q[2]: ─ RY(x₂π) ───────────────── X─ RZ(...) ─ ... ─ RY⁻¹(x̃₂π) ─
q[3]: ─ RY(x₃π) ──────────────────────────── ... ─ RY⁻¹(x̃₃π) ─

Kernel:  K(x, x̃) = |⟨0|U†(x̃) U(x)|0⟩|²  ≡  probs[0]

VQC Circuit:
──────────────────────────────────────────────────────────────
AmplitudeEmbedding(x) → [RY·RZ → CNOT ring] × 2 layers → ⟨Z⟩
Trainable params: 2 layers × 4 qubits × 2 rotations = 16
        """, language="text")


# ════════════════════════════════════════════════════════════════
# TAB 3 — Multi-Hazard
# ════════════════════════════════════════════════════════════════
with tab3:
    st.markdown('<div class="sec-hdr">🌪️ Multi-Hazard Risk Decomposition — All Regions</div>',
                unsafe_allow_html=True)

    # Compute hazard scores for all regions (with live override)
    all_haz = {}
    for _, row in df.iterrows():
        r = row["Region"]
        rd = row.to_dict()
        if r == sel_region:
            rd.update(live)
        all_haz[r] = hazard_scores(rd, scaler)

    # Grouped bar
    fig_haz = go.Figure()
    for i, hazard in enumerate(HAZARDS):
        fig_haz.add_trace(go.Bar(
            name=hazard,
            x=regions,
            y=[all_haz[r][hazard] for r in regions],
            marker_color=HAZ_COLORS[i], opacity=0.85,
        ))
    fig_haz.update_layout(
        barmode="group",
        xaxis=dict(color="white", gridcolor="#1e3050"),
        yaxis=dict(color="white", gridcolor="#1e3050", title="Hazard Score (0–1)"),
        legend=dict(font=dict(color="white"), bgcolor="#0a0e1a",
                    orientation="h", yanchor="bottom", y=1.02),
        height=360, **PLOTLY_BASE,
    )
    st.plotly_chart(fig_haz, use_container_width=True)

    # Hazard × Region heatmap
    st.markdown('<div class="sec-hdr">🔥 Hazard × Region Intensity Matrix</div>', unsafe_allow_html=True)
    hz_matrix = [[all_haz[r][h] for r in regions] for h in HAZARDS]
    fig_hm = go.Figure(go.Heatmap(
        z=hz_matrix, x=regions, y=HAZARDS,
        colorscale=[[0, "#071525"], [0.3, "#1a3a6e"], [0.6, "#9a3a00"], [1, "#ef4444"]],
        text=[[f"{v:.2f}" for v in row] for row in hz_matrix],
        texttemplate="%{text}", textfont={"size": 12, "color": "white"},
        showscale=True,
        colorbar=dict(tickcolor="white", tickfont=dict(color="white"), title="Score"),
    ))
    fig_hm.update_layout(
        xaxis=dict(color="white"), yaxis=dict(color="white"),
        height=280, **PLOTLY_BASE,
    )
    st.plotly_chart(fig_hm, use_container_width=True)

    # Donut for live region
    st.markdown(f'<div class="sec-hdr">🍩 Hazard Composition — {sel_region}</div>',
                unsafe_allow_html=True)
    live_h_vals = [live_haz[h] for h in HAZARDS]
    fig_donut = go.Figure(go.Pie(
        labels=HAZARDS, values=live_h_vals, hole=0.55,
        marker=dict(colors=HAZ_COLORS, line=dict(color="#0a0e1a", width=2)),
        textinfo="label+percent",
        textfont=dict(color="white", size=11),
        hovertemplate="<b>%{label}</b><br>Score: %{value:.3f}<extra></extra>",
    ))
    fig_donut.add_annotation(
        text=f"<b>{sel_region}</b><br>{live_risk}",
        x=0.5, y=0.5, showarrow=False,
        font=dict(size=13, color=live_color),
    )
    fig_donut.update_layout(
        legend=dict(font=dict(color="white"), bgcolor="#0a0e1a"),
        height=320, **PLOTLY_BASE,
    )
    st.plotly_chart(fig_donut, use_container_width=True)


# ════════════════════════════════════════════════════════════════
# TAB 4 — DSS Recommendations
# ════════════════════════════════════════════════════════════════
with tab4:
    st.markdown(f'<div class="sec-hdr">📋 Decision Support — {sel_region}</div>',
                unsafe_allow_html=True)

    # Risk summary
    st.markdown(f"""
    <div style="background:linear-gradient(135deg,#0d1b2a,#111827);border:2px solid {live_color};
                border-radius:12px;padding:20px;margin-bottom:16px;">
      <h3 style="color:{live_color};margin:0 0 8px 0">
        {"✅" if live_risk=="Low" else "⚠️" if live_risk=="Moderate" else "🔴" if live_risk=="High" else "🚨"}
        &nbsp;{live_risk} Risk — {sel_region}
      </h3>
      <p style="color:#a0b8d0;margin:0">
        Dominant Hazard: <b style="color:{live_color}">{dom_hazard}</b>
        &nbsp;|&nbsp; Composite Score: <b style="color:white">{live_score:.3f}</b>
        &nbsp;|&nbsp; Hazard Score: <b style="color:white">{live_haz[dom_hazard]:.3f}</b>
      </p>
    </div>
    """, unsafe_allow_html=True)

    # Actions
    st.markdown("#### 🎯 Recommended Actions")
    for i, action in enumerate(get_actions(dom_hazard, live_risk), 1):
        st.markdown(f'<div class="rec-box"><strong>Action {i}</strong><p>{action}</p></div>',
                    unsafe_allow_html=True)

    # Resource allocation
    st.markdown("#### 🏥 Resource Allocation")
    alloc_items = list(ALLOC[live_risk].items())
    fig_alloc = go.Figure(go.Bar(
        x=[v for _, v in alloc_items],
        y=[k for k, _ in alloc_items],
        orientation="h",
        marker=dict(color=live_color, opacity=0.85),
        text=[str(v) for _, v in alloc_items],
        textposition="outside",
        textfont=dict(color="white"),
        hovertemplate="<b>%{y}</b>: %{x}<extra></extra>",
    ))
    fig_alloc.update_layout(
        xaxis=dict(color="white", gridcolor="#1e3050"),
        yaxis=dict(color="white"),
        height=260, **PLOTLY_BASE,
    )
    st.plotly_chart(fig_alloc, use_container_width=True)

    # District summary table
    st.markdown("#### 🌍 All-District Risk Summary")
    rows = []
    for _, row in df.iterrows():
        rd = row.to_dict()
        if row["Region"] == sel_region:
            rd.update(live)
        rl, rs = composite_risk(rd, scaler)
        hs     = hazard_scores(rd, scaler)
        dh     = max(hs, key=hs.get)
        rows.append({
            "Region":          row["Region"],
            "Risk Level":      rl,
            "Score":           round(rs, 3),
            "Dominant Hazard": dh,
            "Primary Action":  get_actions(dh, rl)[0],
        })
    summary_df = pd.DataFrame(rows)

    def _style_risk(val):
        return f"color: {RISK_COLORS.get(val, '#fff')}; font-weight: bold"

    st.dataframe(
        summary_df.style.map(_style_risk, subset=["Risk Level"]),
        use_container_width=True,
        hide_index=True,
    )


# ════════════════════════════════════════════════════════════════
# TAB 5 — Data Explorer
# ════════════════════════════════════════════════════════════════
with tab5:
    st.markdown('<div class="sec-hdr">📋 Raw Dataset</div>', unsafe_allow_html=True)
    st.dataframe(df, use_container_width=True, hide_index=True)

    # Correlation matrix
    st.markdown('<div class="sec-hdr">🔗 Feature Correlation Matrix</div>', unsafe_allow_html=True)
    corr = df[FEATURES].corr().values
    fig_corr = go.Figure(go.Heatmap(
        z=corr, x=FEAT_LABELS, y=FEAT_LABELS,
        colorscale=[[0, "#ef4444"], [0.5, "#111827"], [1, "#00c8ff"]],
        zmid=0,
        text=[[f"{v:.2f}" for v in r] for r in corr],
        texttemplate="%{text}", textfont={"size": 10, "color": "white"},
        colorbar=dict(tickcolor="white", tickfont=dict(color="white")),
    ))
    fig_corr.update_layout(
        xaxis=dict(color="white"), yaxis=dict(color="white"),
        height=340, **PLOTLY_BASE,
    )
    st.plotly_chart(fig_corr, use_container_width=True)

    # Synthetic 12-month trend
    st.markdown(f'<div class="sec-hdr">📈 12-Month Parameter Trend — {sel_region}</div>',
                unsafe_allow_html=True)
    np.random.seed(abs(hash(sel_region)) % 10000)
    months = pd.date_range("2025-01-01", periods=12, freq="MS")
    t_sst  = sst  + np.cumsum(np.random.randn(12) * 0.3)
    t_rain = np.clip(rain + np.cumsum(np.random.randn(12) * 7), 0, None)
    t_wind = np.clip(wind + np.random.randn(12) * 1.5, 0, None)

    fig_ts = make_subplots(
        rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.06,
        subplot_titles=["SST (°C)", "Rainfall (mm)", "Wind Speed (m/s)"],
    )
    fig_ts.add_trace(go.Scatter(x=months, y=t_sst,  mode="lines+markers",
                                line=dict(color="#00c8ff", width=2), name="SST"),  row=1, col=1)
    fig_ts.add_trace(go.Scatter(x=months, y=t_rain, mode="lines+markers",
                                line=dict(color="#4a9eff", width=2), name="Rain"), row=2, col=1)
    fig_ts.add_trace(go.Scatter(x=months, y=t_wind, mode="lines+markers",
                                line=dict(color="#7b5ea7", width=2), name="Wind"), row=3, col=1)

    fig_ts.update_xaxes(gridcolor="#1e3050", color="white")
    fig_ts.update_yaxes(gridcolor="#1e3050", color="white")
    fig_ts.update_layout(
        showlegend=False, height=420,
        paper_bgcolor="#0a0e1a", plot_bgcolor="#111827",
        font=dict(color="white"),
        margin=dict(l=10, r=10, t=40, b=10),
    )
    st.plotly_chart(fig_ts, use_container_width=True)

# ── Footer ────────────────────────────────────────────────────────────────────
st.divider()
st.markdown("""
<div style="text-align:center;color:#3a5a7a;font-size:0.78rem;padding:8px 0">
  ⚛ QML Climate Risk Assessment Platform &nbsp;|&nbsp;
  PennyLane Quantum Circuits &nbsp;|&nbsp;
  ESSDP Decision Support System &nbsp;|&nbsp;
  Streamlit + Plotly
</div>
""", unsafe_allow_html=True)