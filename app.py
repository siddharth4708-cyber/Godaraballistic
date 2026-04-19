import streamlit as st
import pandas as pd
import numpy as np
import math
from sklearn.ensemble import RandomForestRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.model_selection import train_test_split

import folium
from folium import plugins
from streamlit_folium import st_folium
import plotly.express as px

# ====================== PHYSICS FUNCTIONS ======================
def haversine(lat1, lon1, lat2, lon2):
    R = 6371.0
    φ1, λ1 = math.radians(lat1), math.radians(lon1)
    φ2, λ2 = math.radians(lat2), math.radians(lon2)
    dφ = φ2 - φ1
    dλ = λ2 - λ1
    a = math.sin(dφ/2)**2 + math.cos(φ1)*math.cos(φ2)*math.sin(dλ/2)**2
    return R * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))

def destination_point(lat, lon, dist_km, bearing_deg):
    R = 6371.0
    d = dist_km / R
    b = math.radians(bearing_deg)
    φ1, λ1 = math.radians(lat), math.radians(lon)
    φ2 = math.asin(math.sin(φ1)*math.cos(d) + math.cos(φ1)*math.sin(d)*math.cos(b))
    λ2 = λ1 + math.atan2(math.sin(b)*math.sin(d)*math.cos(φ1), math.cos(d) - math.sin(φ1)*math.sin(φ2))
    return math.degrees(φ2), math.degrees(λ2)

def calculate_bearing(lat1, lon1, lat2, lon2):
    φ1, φ2 = math.radians(lat1), math.radians(lat2)
    dλ = math.radians(lon2 - lon1)
    y = math.sin(dλ) * math.cos(φ2)
    x = math.cos(φ1)*math.sin(φ2) - math.sin(φ1)*math.cos(φ2)*math.cos(dλ)
    return (math.degrees(math.atan2(y, x)) + 360) % 360

def get_blast_radius(yield_kt):
    return max(0.1, 0.72 * (yield_kt ** (1/3)))

def estimate_casualties(radius_km, pop_density):
    return int(math.pi * radius_km**2 * pop_density * 0.48)

# ====================== DATA ======================
COUNTRIES = {
    "India":        {"lat": 28.6139, "lon": 77.2090,  "pop_density": 464},
    "United States":{"lat": 38.9072, "lon": -77.0369, "pop_density": 36},
    "Russia":       {"lat": 55.7558, "lon": 37.6173,  "pop_density": 9},
    "China":        {"lat": 39.9042, "lon": 116.4074, "pop_density": 153},
    "Pakistan":     {"lat": 33.6844, "lon": 73.0479,  "pop_density": 287},
    "Iran":         {"lat": 35.6892, "lon": 51.3890,  "pop_density": 52},
    "North Korea":  {"lat": 39.0392, "lon": 125.7625, "pop_density": 214},
    "Israel":       {"lat": 31.7683, "lon": 35.2137,  "pop_density": 402},
    "France":       {"lat": 48.8566, "lon": 2.3522,   "pop_density": 122},
    "United Kingdom":{"lat": 51.5074, "lon": -0.1278,  "pop_density": 281},
}

WARHEADS = {
    "Conventional":               {"yield_kt": 0.001, "color": "#64748b"},
    "Nuclear — Low (10 kt)":      {"yield_kt": 10,   "color": "#f59e0b"},
    "Nuclear — Med (100 kt)":     {"yield_kt": 100,  "color": "#f97316"},
    "Nuclear — High (1 Mt)":      {"yield_kt": 1000, "color": "#ef4444"},
}

MISSILES = {
    "SRBM — Short Range":         {"max_range": 1000,  "apogee": 300,  "tof_min": 8},
    "MRBM — Medium Range":        {"max_range": 3000,  "apogee": 800,  "tof_min": 15},
    "IRBM — Intermediate":        {"max_range": 5500,  "apogee": 1200, "tof_min": 20},
    "ICBM — Intercontinental":    {"max_range": 12000, "apogee": 2000, "tof_min": 35},
}

# ====================== PAGE CONFIG ======================
st.set_page_config(page_title="Ballistic Missile Trajectory Predictor", layout="wide", page_icon="🎯")

# ====================== SPLASH SCREEN ======================
st.markdown("""
<style>
@keyframes splashFade {
  0% { opacity: 1; z-index: 9999; }
  80% { opacity: 1; z-index: 9999; }
  100% { opacity: 0; z-index: -1; visibility: hidden; }
}
@keyframes starlinkText {
  0% { opacity: 0; transform: scale(0.95); letter-spacing: 2px; }
  30% { opacity: 1; transform: scale(1); letter-spacing: 16px; }
  80% { opacity: 1; transform: scale(1); letter-spacing: 16px; }
  100% { opacity: 0; transform: scale(1.05); letter-spacing: 20px; }
}
@keyframes starlinkSub {
  0% { opacity: 0; transform: translateY(10px); }
  40% { opacity: 0; transform: translateY(10px); }
  60% { opacity: 1; transform: translateY(0); }
  80% { opacity: 1; transform: translateY(0); }
  100% { opacity: 0; }
}
#splash-screen {
  position: fixed;
  top: 0; left: 0; width: 100vw; height: 100vh;
  background-color: #000000;
  display: flex;
  flex-direction: column;
  justify-content: center;
  align-items: center;
  z-index: 9999;
  animation: splashFade 7s ease-in-out forwards;
  pointer-events: none;
}
.splash-title {
  font-family: 'Inter', sans-serif;
  font-size: 3.5rem;
  font-weight: 500;
  color: #ffffff;
  text-transform: uppercase;
  text-align: center;
  animation: starlinkText 7s cubic-bezier(0.25, 1, 0.5, 1) forwards;
}
.splash-subtitle {
  font-family: 'Inter', sans-serif;
  font-size: 1.2rem;
  font-weight: 400;
  color: #888888;
  margin-top: 10px;
  letter-spacing: 8px;
  text-transform: uppercase;
  text-align: center;
  max-width: 90vw;
  line-height: 2;
  animation: starlinkSub 7s ease-in-out forwards;
}
</style>
<div id="splash-screen">
  <div class="splash-title">GODARA</div>
  <div class="splash-subtitle">
    MISSILE TRAJECTORIES<br>
    <span style="font-size: 0.75rem; letter-spacing: 4px; color: #666;">Geospatial Orbital Defense And Risk Assessment</span>
  </div>
</div>
""", unsafe_allow_html=True)

st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap');
  html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
  .stApp { background: #000000; color: #ffffff; }
  .hero-title { font-size: 2.5rem; font-weight: 700; letter-spacing: -0.05em; color: #ffffff; }
  .hero-sub { color: #888888; font-size: 0.9rem; letter-spacing: 0.1em; text-transform: uppercase; }
  .metric-card { background: rgba(20, 20, 20, 0.6); border: 1px solid rgba(255, 255, 255, 0.1); border-radius: 12px;
                 padding: 16px 20px; transition: all 0.3s ease; backdrop-filter: blur(10px); }
  .metric-card:hover { transform: translateY(-3px); border-color: rgba(255, 255, 255, 0.3); box-shadow: 0 10px 20px rgba(0,0,0,0.5); }
  .section-header { font-size: 0.85rem; font-weight: 600; letter-spacing: 0.15em;
                    color: #aaaaaa; text-transform: uppercase; margin: 2.2rem 0 1rem; border-bottom: 1px solid #222; padding-bottom: 8px;}
  
  /* Hide Sidebar completely */
  [data-testid="stSidebar"] { display: none !important; }
  [data-testid="collapsedControl"] { display: none !important; }
  .stButton>button { background-color: #ef4444 !important; color: #ffffff !important; font-weight: 600; border: none; border-radius: 4px; transition: all 0.2s; }
  .stButton>button:hover { background-color: #dc2626 !important; border-color: #ef4444; }
  .stSelectbox>div>div { background-color: #111; border-color: #333; color: white; }
  .stSlider>div>div>div { background-color: #fff !important; }
  
  /* Hide Streamlit top header white box */
  [data-testid="stHeader"] { display: none; }
  .block-container { padding-top: 2rem; }
</style>
""", unsafe_allow_html=True)

st.markdown('<div style="text-align:center; padding: 1rem 0 2rem;"><p class="hero-sub">Physics-Based • ML-Augmented • Real-Time Visualization</p><h1 class="hero-title">Ballistic Missile Trajectory Predictor</h1></div>', unsafe_allow_html=True)

# ====================== MISSION PARAMETERS ======================
st.markdown('<div class="section-header">⚙️ MISSION PARAMETERS</div>', unsafe_allow_html=True)

col_p1, col_p2, col_p3 = st.columns(3)

with col_p1:
    launch_country = st.selectbox("Launch Origin", list(COUNTRIES.keys()), index=0)
    target_country = st.selectbox("Target Country", list(COUNTRIES.keys()), index=4)

with col_p2:
    warhead_type = st.selectbox("Warhead Type", list(WARHEADS.keys()))
    missile_type = st.selectbox("Missile Class", list(MISSILES.keys()), index=3)

with col_p3:
    wind_speed = st.slider("Wind Speed (m/s)", 0, 90, 18)
    wind_direction = st.slider("Wind Direction (°)", 0, 359, 270)

st.markdown("<br>", unsafe_allow_html=True)

col_b1, col_b2, col_b3, col_b4 = st.columns(4)
simulate_btn = col_b1.button("▶ Run Simulation", use_container_width=True, type="primary")
train_btn = col_b2.button("⬡ Train ML Model", use_container_width=True)

if "show_report" not in st.session_state:
    st.session_state.show_report = False

report_btn = col_b3.button("📊 Detailed Report", use_container_width=True)

if report_btn:
    st.session_state.show_report = not st.session_state.show_report

import os
with col_b4:
    if os.path.exists("missile_trajectory_dataset.csv"):
        with open("missile_trajectory_dataset.csv", "rb") as f:
            st.download_button("📥 Download Dataset", data=f, file_name="missile_trajectory_dataset.csv", mime="text/csv", use_container_width=True)
    else:
        st.button("📥 Download Dataset", disabled=True, use_container_width=True, help="Train ML Model to generate dataset")

st.markdown("<hr style='border-color:#222; margin-top:2rem; margin-bottom:2rem;'>", unsafe_allow_html=True)

# Session State
if "ml_model" not in st.session_state: st.session_state.ml_model = None
if "ml_trained" not in st.session_state: st.session_state.ml_trained = False
if "sim_result" not in st.session_state: st.session_state.sim_result = None

# ====================== REPORT ======================
if st.session_state.show_report:
    st.markdown('<div class="section-header">📊 Comprehensive ML & Dataset Analytics</div>', unsafe_allow_html=True)
    if not st.session_state.ml_trained:
        st.warning("⚠️ Please train the ML model first to view the full report.")
    else:
        try:
            df = pd.read_csv("missile_trajectory_dataset.csv")
            
            # Key Metrics
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Total Trajectories Simulated", f"{len(df):,}")
            m2.metric("Max Yield Analyzed", f"{df['yield_kt'].max():,} kt")
            m3.metric("Avg Atmospheric Drift", f"{df['dev_km'].mean():.2f} km")
            m4.metric("Avg Casualties per Strike", f"{int(df['casualties'].mean()):,}")
            
            st.markdown("<br>", unsafe_allow_html=True)
            
            # Custom Plotly Theme
            def apply_custom_theme(fig):
                fig.update_layout(
                    paper_bgcolor='rgba(0,0,0,0)',
                    plot_bgcolor='rgba(0,0,0,0)',
                    font=dict(family="Inter, sans-serif", color="#e2e8f0"),
                    title_font=dict(size=16, color="#ffffff", family="Inter, sans-serif"),
                    margin=dict(l=20, r=20, t=50, b=20),
                )
                fig.update_xaxes(showgrid=True, gridwidth=1, gridcolor='rgba(255,255,255,0.05)', zeroline=False)
                fig.update_yaxes(showgrid=True, gridwidth=1, gridcolor='rgba(255,255,255,0.05)', zeroline=False)
                return fig
            
            c1, c2 = st.columns(2)
            with c1:
                fig_scatter = px.scatter(df.sample(min(2000, len(df))), x="range_km", y="tof_min", color="missile_apogee", title="Flight Kinematics: Range vs TOF", color_continuous_scale="reds")
                st.plotly_chart(apply_custom_theme(fig_scatter), use_container_width=True)
            with c2:
                yield_counts = df["yield_kt"].value_counts().reset_index()
                yield_counts.columns = ["Yield (kt)", "Count"]
                fig_pie = px.pie(yield_counts, names="Yield (kt)", values="Count", title="Payload Yield Distribution", color_discrete_sequence=px.colors.sequential.Reds)
                # Pie charts don't have x/y axes, so apply layout directly
                fig_pie.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', font=dict(family="Inter, sans-serif", color="#e2e8f0"), title_font=dict(size=16, color="#ffffff", family="Inter, sans-serif"))
                st.plotly_chart(fig_pie, use_container_width=True)
                
            c3, c4 = st.columns(2)
            with c3:
                fig_wind = px.density_heatmap(df, x="wind_speed", y="dev_km", title="Weather Impact: Wind Speed vs Trajectory Drift", color_continuous_scale="Reds")
                st.plotly_chart(apply_custom_theme(fig_wind), use_container_width=True)
            with c4:
                corr = df[["range_km", "wind_speed", "yield_kt", "tof_min", "dev_km", "casualties"]].corr()
                fig_corr = px.imshow(corr, text_auto=".2f", aspect="auto", title="Global Feature Correlation Matrix", color_continuous_scale="RdBu_r")
                st.plotly_chart(apply_custom_theme(fig_corr), use_container_width=True)
            
            st.markdown("### 🧠 Random Forest Decision Architecture")
            model = st.session_state.ml_model
            importances = np.mean([est.feature_importances_ for est in model.estimators_], axis=0)
            features = ["Range", "Bearing", "Wind Speed", "Wind Dir", "Yield", "Pop Density", "Max Range", "Missile Apogee", "Missile TOF"]
            feat_df = pd.DataFrame({"Feature": features, "Importance": importances}).sort_values("Importance", ascending=True)
            fig_bar = px.bar(feat_df, x="Importance", y="Feature", orientation='h', title="Model Feature Importance Weights", color="Importance", color_continuous_scale="reds")
            st.plotly_chart(apply_custom_theme(fig_bar), use_container_width=True)
            
        except Exception as e:
            st.error(f"Error generating report: {e}")
            
    st.markdown("<hr style='border-color:#222; margin-top:2rem; margin-bottom:2rem;'>", unsafe_allow_html=True)

# ====================== ML TRAINING ======================
if train_btn:
    with st.spinner("Loading dataset and training Random Forest on 25,000 trajectories..."):
        try:
            df = pd.read_csv("missile_trajectory_dataset.csv")
            X = df[["range_km", "bearing", "wind_speed", "wind_dir", "yield_kt", "pop_density", "missile_max_range", "missile_apogee", "missile_tof"]]
            y = df[["tof_min", "dev_km", "casualties"]]
            
            X_train, _, y_train, _ = train_test_split(X, y, test_size=0.2, random_state=42)
            model = MultiOutputRegressor(RandomForestRegressor(n_estimators=50, random_state=42, n_jobs=-1))
            model.fit(X_train, y_train)
            
            st.session_state.ml_model = model
            st.session_state.ml_trained = True
            st.success("✅ ML Model trained successfully on local dataset!", icon="🎯")
        except FileNotFoundError:
            st.error("❌ Dataset not found. Please ensure 'missile_trajectory_dataset.csv' exists.", icon="⚠️")

# ====================== SIMULATION ======================
if simulate_btn:
    launch = COUNTRIES[launch_country]
    target = COUNTRIES[target_country]

    dist_km = haversine(launch["lat"], launch["lon"], target["lat"], target["lon"])
    bearing = calculate_bearing(launch["lat"], launch["lon"], target["lat"], target["lon"])

    missile = MISSILES[missile_type]
    warhead = WARHEADS[warhead_type]

    if dist_km > missile["max_range"] * 1.05:
        st.error(f"⚠️ Target is out of range ({dist_km:.0f} km > {missile['max_range']} km)")
        st.stop()

    tof_min = missile["tof_min"] * (dist_km / missile["max_range"]) + np.random.uniform(-1, 3)
    apogee_km = missile["apogee"] * (dist_km / missile["max_range"])**0.7
    blast_r = get_blast_radius(warhead["yield_kt"])

    wind_impact_angle = abs((wind_direction - bearing + 180) % 360 - 180)
    dev_km = (wind_speed * tof_min * 60 / 1000) * math.sin(math.radians(wind_impact_angle)) * 0.3
    dev_km = abs(dev_km) + np.random.uniform(0, 2)

    impact_lat, impact_lon = destination_point(target["lat"], target["lon"], dev_km, bearing + 90)

    casualties = estimate_casualties(blast_r, target["pop_density"])

    st.session_state.sim_result = {
        "dist_km": dist_km,
        "tof_min": round(tof_min, 1),
        "apogee_km": round(apogee_km, 1),
        "blast_r": round(blast_r, 2),
        "dev_km": round(dev_km, 2),
        "casualties": casualties,
        "wh_color": warhead["color"],
        "launch_lat": launch["lat"],
        "launch_lon": launch["lon"],
        "impact_lat": impact_lat,
        "impact_lon": impact_lon,
    }

# ====================== RESULTS ======================
if st.session_state.sim_result:
    r = st.session_state.sim_result

    st.markdown('<span style="background:#052e16;color:#4ade80;padding:6px 16px;border-radius:9999px;font-size:0.85rem;">✓ Simulation Complete</span>', unsafe_allow_html=True)

    # Metrics
    cols = st.columns(5)
    metrics = [
        ("Distance", f"{r['dist_km']:,.0f}", "km"),
        ("Time of Flight", f"{r['tof_min']}", "min"),
        ("Apogee", f"{r['apogee_km']}", "km"),
        ("Blast Radius", f"{r['blast_r']:.2f}", "km"),
        ("Wind Drift", f"{r['dev_km']:.1f}", "km"),
    ]
    for col, (label, value, unit) in zip(cols, metrics):
        with col:
            st.markdown(f"""
            <div class="metric-card">
                <div style="font-size:0.72rem;color:#64748b;text-transform:uppercase;">{label}</div>
                <div style="font-family:'JetBrains Mono';font-size:1.55rem;font-weight:600;margin-top:8px;">
                    {value}<span style="font-size:0.85rem;color:#94a3b8;"> {unit}</span>
                </div>
            </div>
            """, unsafe_allow_html=True)

    # Casualties
    st.markdown(f"""
    <div style="margin-top:15px;">
        <div class="metric-card" style="border-color:#7f1d1d;background:#160b0b;">
            <div style="color:#f87171;font-size:0.72rem;text-transform:uppercase;">Estimated Casualties</div>
            <div style="font-family:'JetBrains Mono';font-size:1.8rem;color:#fca5a5;margin-top:8px;">{r['casualties']:,}</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # ==================== SINGLE SATELLITE MAP ====================
    st.markdown('<div class="section-header">🌍 Global Flight Path — Satellite View</div>', unsafe_allow_html=True)

    center_lat = (r["launch_lat"] + r["impact_lat"]) / 2
    center_lon = (r["launch_lon"] + r["impact_lon"]) / 2

    m = folium.Map(location=[center_lat, center_lon], zoom_start=4, tiles='cartodbdark_matter')

    # Inject custom CSS for animated map markers
    m.get_root().header.add_child(folium.Element("""
    <style>
    @keyframes launchPulse {
      0% { box-shadow: 0 0 0 0 rgba(74, 222, 128, 0.7); }
      70% { box-shadow: 0 0 0 15px rgba(74, 222, 128, 0); }
      100% { box-shadow: 0 0 0 0 rgba(74, 222, 128, 0); }
    }
    @keyframes blastPulse {
      0% { transform: scale(0.5); opacity: 0.8; }
      100% { transform: scale(3.5); opacity: 0; }
    }
    .launch-marker {
      width: 14px; height: 14px;
      background-color: #4ade80;
      border-radius: 50%;
      animation: launchPulse 2s infinite;
      border: 2px solid #fff;
      box-shadow: 0 0 10px #4ade80;
    }
    .blast-marker {
      position: relative;
      width: 14px; height: 14px;
      background-color: #f87171;
      border-radius: 50%;
      border: 2px solid #fff;
      box-shadow: 0 0 10px #f87171;
    }
    .blast-marker::after {
      content: '';
      position: absolute;
      top: -7px; left: -7px;
      width: 24px; height: 24px;
      background-color: #f87171;
      border-radius: 50%;
      animation: blastPulse 1.2s infinite ease-out;
      z-index: -1;
    }
    </style>
    """))

    # Animated Launch Marker
    folium.Marker(
        [r["launch_lat"], r["launch_lon"]],
        popup=f"<b>Launch:</b> {launch_country}",
        icon=folium.DivIcon(html='<div class="launch-marker"></div>', icon_anchor=(7, 7))
    ).add_to(m)

    # Animated Impact/Blast Marker
    folium.Marker(
        [r["impact_lat"], r["impact_lon"]],
        popup=f"<b>Impact Point</b><br>Drift: +{r['dev_km']:.1f} km",
        icon=folium.DivIcon(html='<div class="blast-marker"></div>', icon_anchor=(7, 7))
    ).add_to(m)

    # Animated Trajectory Line
    plugins.AntPath(
        locations=[[r["launch_lat"], r["launch_lon"]], [r["impact_lat"], r["impact_lon"]]],
        color="#1e293b",
        pulse_color=r["wh_color"],
        delay=1000,
        weight=4,
        opacity=0.8,
        dash_array=[15, 30]
    ).add_to(m)

    st_folium(m, width="100%", height=580)

    # Trajectory Animation
    st.markdown('<div class="section-header">🚀 Trajectory Arc — Real-Time Animation</div>', unsafe_allow_html=True)

    dist_km = r["dist_km"]
    apogee = r["apogee_km"]
    wh_color = r["wh_color"]

    trajectory_html = f"""
    <div class="canvas-wrap" style="background:#050505;border:1px solid #222;border-radius:14px;overflow:hidden;box-shadow: 0 4px 30px rgba(0,0,0,0.5);">
      <canvas id="trajCanvas" width="920" height="360" style="width:100%;display:block;"></canvas>
    </div>
    <div style="margin-top:16px;display:flex;gap:12px;flex-wrap:wrap;align-items:center;">
      <button onclick="startTraj()" style="background:#ffffff;color:#000000;border:none;border-radius:4px;padding:10px 24px;font-weight:600;font-family:'Inter',sans-serif;cursor:pointer;transition:0.2s;">▶ Launch</button>
      <button onclick="resetTraj()" style="background:transparent;color:#ffffff;border:1px solid #444;border-radius:4px;padding:10px 24px;font-family:'Inter',sans-serif;cursor:pointer;transition:0.2s;">↺ Reset</button>
      <span id="trajStatus" style="color:#888;font-family:'JetBrains Mono',monospace;font-size:0.9rem;">STATUS: READY</span>
    </div>

    <script>
      const canvas = document.getElementById('trajCanvas');
      const ctx = canvas.getContext('2d');
      let W = canvas.width, H = canvas.height;
      const PAD = {{l:80, r:60, t:50, b:70}};
      const PW = W - PAD.l - PAD.r;
      const PH = H - PAD.t - PAD.b;
      const DIST = {dist_km:.1f};
      const APOGEE = {apogee:.1f};
      const COLOR = '{wh_color}';
      const TOF = {r['tof_min']};

      let progress = 0; 
      let trail = []; 
      let animId = null; 
      let impactFrame = 0;
      let state = 'idle';
      
      let stars = [];
      for(let i=0; i<80; i++) {{
         stars.push({{x: Math.random()*W, y: Math.random()*H, s: Math.random()*1.5 + 0.5}});
      }}

      function x(d) {{ return PAD.l + (d / DIST) * PW; }}
      function y(d) {{
        const parabolic = 4 * APOGEE * (d / DIST) * (1 - d / DIST);
        return PAD.t + PH - (parabolic / Math.max(APOGEE, 100)) * PH * 0.85;
      }}

      function drawBackground() {{
        ctx.fillStyle = '#020202'; ctx.fillRect(0, 0, W, H);
        
        // Draw moving stars (parallax effect)
        ctx.fillStyle = '#ffffff';
        stars.forEach(star => {{
           let sx = star.x;
           if(state === 'flying') {{
               sx = (star.x - progress * star.s * 0.2) % W;
               if(sx < 0) sx += W;
           }}
           ctx.globalAlpha = star.s / 2;
           ctx.beginPath(); ctx.arc(sx, star.y, star.s, 0, Math.PI*2); ctx.fill();
        }});
        ctx.globalAlpha = 1.0;

        ctx.strokeStyle = 'rgba(255,255,255,0.05)'; ctx.lineWidth = 1;
        for (let i = 1; i < 6; i++) {{
          let xx = PAD.l + (PW * i / 5); ctx.beginPath(); ctx.moveTo(xx, PAD.t); ctx.lineTo(xx, PAD.t + PH); ctx.stroke();
          let yy = PAD.t + (PH * i / 5); ctx.beginPath(); ctx.moveTo(PAD.l, yy); ctx.lineTo(PAD.l + PW, yy); ctx.stroke();
        }}
        ctx.strokeStyle = '#333'; ctx.lineWidth = 1;
        ctx.beginPath(); ctx.moveTo(PAD.l, PAD.t + PH); ctx.lineTo(PAD.l + PW, PAD.t + PH);
        ctx.moveTo(PAD.l, PAD.t); ctx.lineTo(PAD.l, PAD.t + PH); ctx.stroke();

        ctx.fillStyle = '#e2e8f0'; ctx.font = '11px "JetBrains Mono"'; ctx.textAlign = 'center';
        for (let i = 0; i <= 5; i++) {{
          let val = Math.round(DIST * i / 5);
          ctx.fillText(val + ' km', PAD.l + PW * i / 5, H - 22);
        }}
        
        ctx.save();
        ctx.translate(20, PAD.t + PH / 2);
        ctx.rotate(-Math.PI / 2);
        ctx.fillText('ALTITUDE (km)', 0, 0);
        ctx.restore();
        
        for (let i=0; i<=2; i++) {{
           let alt = Math.round(APOGEE * i / 2);
           let yy = PAD.t + PH - (PH * 0.85 * i / 2);
           ctx.textAlign = 'right';
           ctx.fillText(alt, PAD.l - 10, yy + 4);
        }}
      }}

      function drawTrail() {{
        if(trail.length < 2) return;
        
        ctx.lineCap = 'round';
        ctx.lineJoin = 'round';
        
        // Tapered glowing plasma tail
        for(let i=1; i<trail.length; i++) {{
           let alpha = i / trail.length;
           ctx.beginPath();
           ctx.moveTo(trail[i-1].x, trail[i-1].y);
           ctx.lineTo(trail[i].x, trail[i].y);
           ctx.strokeStyle = COLOR;
           ctx.globalAlpha = alpha;
           ctx.lineWidth = 1 + alpha * 3;
           ctx.shadowBlur = 15 * alpha;
           ctx.shadowColor = COLOR;
           ctx.stroke();
        }}
        ctx.globalAlpha = 1.0;
        ctx.shadowBlur = 0;
        
        // Dashed target path
        ctx.beginPath();
        ctx.moveTo(trail[trail.length-1].x, trail[trail.length-1].y);
        for(let p = progress; p <= DIST; p += DIST/50) {{
            ctx.lineTo(x(p), y(p));
        }}
        ctx.lineTo(x(DIST), y(DIST));
        ctx.strokeStyle = 'rgba(255,255,255,0.15)';
        ctx.lineWidth = 1;
        ctx.setLineDash([4, 6]);
        ctx.stroke();
        ctx.setLineDash([]);
      }}

      function drawMissile(px, py, angle) {{
        ctx.save();
        ctx.translate(px, py);
        ctx.rotate(angle);
        
        // Glow
        ctx.shadowBlur = 20;
        ctx.shadowColor = '#fff';
        
        // Missile Body
        ctx.fillStyle = '#fff';
        ctx.beginPath();
        ctx.moveTo(10, 0);
        ctx.lineTo(-5, 4);
        ctx.lineTo(-5, -4);
        ctx.closePath();
        ctx.fill();
        
        // Engine flare
        ctx.fillStyle = '#f59e0b';
        ctx.shadowColor = '#f59e0b';
        ctx.beginPath();
        ctx.moveTo(-5, 2);
        ctx.lineTo(-12 - Math.random()*5, 0);
        ctx.lineTo(-5, -2);
        ctx.closePath();
        ctx.fill();
        
        ctx.restore();
      }}
      
      function drawImpact() {{
         if(impactFrame > 40) return;
         let ix = x(DIST), iy = y(DIST);
         let r = impactFrame * 2;
         let alpha = 1 - (impactFrame/40);
         
         ctx.beginPath();
         ctx.arc(ix, iy, r, 0, Math.PI*2);
         ctx.fillStyle = COLOR;
         ctx.globalAlpha = alpha * 0.5;
         ctx.fill();
         
         ctx.beginPath();
         ctx.arc(ix, iy, r*0.5, 0, Math.PI*2);
         ctx.fillStyle = '#fff';
         ctx.globalAlpha = alpha;
         ctx.fill();
         
         ctx.globalAlpha = 1.0;
      }}

      function animate() {{
        drawBackground();
        
        if(state === 'flying') {{
            progress += DIST / 120; // 2 seconds roughly at 60fps
            if(progress >= DIST) {{
                progress = DIST;
                state = 'impact';
                impactFrame = 0;
                document.getElementById('trajStatus').innerText = 'STATUS: IMPACT DETECTED';
            }}
            
            let px = x(progress);
            let py = y(progress);
            trail.push({{x: px, y: py}});
            if(trail.length > 80) trail.shift();
            
            drawTrail();
            
            // Calculate smooth mathematical angle for missile
            let dY_dP = - (PH * 0.85 / Math.max(APOGEE, 100)) * (4 * APOGEE / DIST) * (1 - 2 * progress / DIST);
            let dX_dP = PW / DIST;
            let angle = Math.atan2(dY_dP, dX_dP);
            
            drawMissile(px, py, angle);
            
            // Draw HUD Details
            let currentAlt = Math.max(0, APOGEE * (progress / DIST) * (1 - progress / DIST) * 4);
            let speed = Math.round((DIST / TOF) * 60); // approx km/h
            
            ctx.fillStyle = 'rgba(10, 10, 10, 0.8)';
            ctx.beginPath();
            ctx.roundRect(PAD.l + 20, PAD.t + 20, 180, 70, 8);
            ctx.fill();
            ctx.strokeStyle = 'rgba(255,255,255,0.1)';
            ctx.lineWidth = 1;
            ctx.stroke();
            
            ctx.font = '12px "JetBrains Mono"';
            ctx.textAlign = 'left';
            ctx.fillStyle = '#94a3b8';
            ctx.fillText('DIST:', PAD.l + 35, PAD.t + 40);
            ctx.fillStyle = '#ffffff';
            ctx.fillText(Math.round(progress) + ' / ' + Math.round(DIST) + ' km', PAD.l + 85, PAD.t + 40);
            
            ctx.fillStyle = '#94a3b8';
            ctx.fillText('ALT:', PAD.l + 35, PAD.t + 58);
            ctx.fillStyle = '#4ade80';
            ctx.fillText(Math.round(currentAlt) + ' km', PAD.l + 85, PAD.t + 58);
            
            ctx.fillStyle = '#94a3b8';
            ctx.fillText('SPEED:', PAD.l + 35, PAD.t + 76);
            ctx.fillStyle = '#facc15';
            ctx.fillText('~' + speed + ' km/h', PAD.l + 85, PAD.t + 76);
            
            document.getElementById('trajStatus').innerText = 'STATUS: IN FLIGHT (' + Math.round(progress) + 'km)';
            animId = requestAnimationFrame(animate);
            
        }} else if (state === 'impact') {{
            drawTrail();
            drawImpact();
            impactFrame++;
            if(impactFrame <= 40) {{
                animId = requestAnimationFrame(animate);
            }}
        }} else {{
            // idle
            drawTrail();
        }}
      }}

      window.startTraj = function() {{
        if(animId) cancelAnimationFrame(animId);
        progress = 0;
        trail = [];
        state = 'flying';
        animate();
      }};
      
      window.resetTraj = function() {{
        if(animId) cancelAnimationFrame(animId);
        progress = 0;
        trail = [];
        state = 'idle';
        document.getElementById('trajStatus').innerText = 'STATUS: READY';
        drawBackground();
      }};

      drawBackground();
    </script>
    """
    st.components.v1.html(trajectory_html, height=550, scrolling=True)

    # ML Prediction
    if st.session_state.ml_trained and st.session_state.ml_model:
        st.markdown('<div class="section-header">🤖 ML-Augmented Prediction</div>', unsafe_allow_html=True)
        model = st.session_state.ml_model
        
        target = COUNTRIES[target_country]
        missile = MISSILES[missile_type]
        bearing = calculate_bearing(r["launch_lat"], r["launch_lon"], target["lat"], target["lon"])
        
        input_df = pd.DataFrame([{
            "range_km": r["dist_km"],
            "bearing": bearing,
            "wind_speed": wind_speed,
            "wind_dir": wind_direction,
            "yield_kt": WARHEADS[warhead_type]["yield_kt"],
            "pop_density": target["pop_density"],
            "missile_max_range": missile["max_range"],
            "missile_apogee": missile["apogee"],
            "missile_tof": missile["tof_min"]
        }])
        
        pred = model.predict(input_df)[0]
        st.info(f"**ML Predicted TOF:** {pred[0]:.1f} min | **Drift:** {pred[1]:.1f} km | **Casualties:** {int(pred[2]):,}", icon="📊")

else:
    st.info("👆 Configure mission parameters above and click **Run Simulation** to begin.", icon="🎯")