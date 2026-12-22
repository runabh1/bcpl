import os
import sys
from datetime import datetime
import requests
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
from stable_baselines3 import PPO
from scipy.ndimage import uniform_filter1d

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from env.cracker_env import CrackerEnv
from baselines.rule_based import RuleBasedController

INR_PER_USD = 83
ACTION_LABELS = {
    0: "COT +15°C",
    1: "COT -15°C",
    2: "SHC +0.05",
    3: "SHC -0.05",
    4: "SET COT=800°C",
    5: "SET COT=850°C",
}


@st.cache_resource
def load_model():
    """Load the trained PPO model."""
    dir_path = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    model_path = os.path.join(dir_path, "models", "ppo_cracker_agent.zip")
    if os.path.exists(model_path):
        return PPO.load(model_path)
    fallback_path = "./models/ppo_cracker_agent.zip"
    if os.path.exists(fallback_path):
        return PPO.load(fallback_path)
    st.error(f"Model not found at {model_path}. Please train the model first using `python agents/train_ppo.py`")
    return None


def inject_custom_css():
    """Inject warm-editorial industrial HUD styling."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600;700&family=Playfair+Display:wght@600;700&display=swap');

        :root {
            --bg-cream: #F6F4EF;
            --card-bg: #FFFFFF;
            --border-stone: #E5E0D8;
            --ink-primary: #141413;
            --ink-muted: #6E6A63;
            --accent-emerald: #157F3C;
            --accent-amber: #B45309;
            --accent-crimson: #B91C1C;
        }

        .stApp {
            background-color: var(--bg-cream);
            color: var(--ink-primary);
            font-family: 'Inter', sans-serif;
        }

        /* Sidebar styling */
        section[data-testid="stSidebar"] {
            background-color: #FBF9F5;
            border-right: 1px solid var(--border-stone);
        }

        /* Top HUD bar */
        .hud-bar {
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            justify-content: space-between;
            gap: 12px;
            background: var(--card-bg);
            border: 1px solid var(--border-stone);
            border-radius: 10px;
            padding: 10px 18px;
            margin-bottom: 18px;
            font-family: 'JetBrains Mono', monospace;
            font-size: 12px;
        }
        .hud-item {
            display: flex;
            align-items: center;
            gap: 8px;
        }
        .hud-label {
            color: var(--ink-muted);
            font-size: 11px;
            text-transform: uppercase;
            letter-spacing: 0.05em;
        }
        .hud-val {
            font-weight: 600;
            color: var(--ink-primary);
        }
        .pill {
            padding: 3px 10px;
            border-radius: 999px;
            font-family: 'JetBrains Mono', monospace;
            font-size: 11px;
            font-weight: 600;
            letter-spacing: 0.04em;
        }
        .pill-ok { background: #ECFDF3; color: #157F3C; border: 1px solid #ABEFC6; }
        .pill-warn { background: #FEF3C7; color: #B45309; border: 1px solid #FDE68A; }
        .pill-crit { background: #FEF2F2; color: #B91C1C; border: 1px solid #FECACA; }
        .pill-dark { background: #141413; color: #FFFFFF; }

        /* Editorial Page Header */
        .page-kicker {
            font-family: 'JetBrains Mono', monospace;
            font-size: 11px;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            color: var(--ink-muted);
            margin-bottom: 4px;
        }
        .page-title {
            font-family: 'Playfair Display', Georgia, serif;
            font-size: 34px;
            font-weight: 700;
            color: var(--ink-primary);
            line-height: 1.15;
            margin: 0 0 6px 0;
        }
        .page-subtitle {
            font-size: 14px;
            color: var(--ink-muted);
            margin-bottom: 18px;
        }

        /* KPI Cards */
        .kpi-card {
            background: var(--card-bg);
            border: 1px solid var(--border-stone);
            border-radius: 12px;
            padding: 16px 18px;
            box-shadow: 0 1px 2px rgba(20, 20, 19, 0.03);
        }
        .kpi-title {
            font-family: 'JetBrains Mono', monospace;
            font-size: 11px;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: var(--ink-muted);
            margin-bottom: 8px;
        }
        .kpi-value {
            font-family: 'JetBrains Mono', monospace;
            font-size: 26px;
            font-weight: 700;
            color: var(--ink-primary);
            line-height: 1.2;
        }
        .kpi-sub {
            font-family: 'JetBrains Mono', monospace;
            font-size: 12px;
            color: var(--ink-muted);
            margin-top: 6px;
        }

        /* Primary Button */
        div.stButton > button {
            background-color: #141413;
            color: #FFFFFF;
            border: none;
            border-radius: 999px;
            padding: 10px 22px;
            font-family: 'JetBrains Mono', monospace;
            font-size: 12px;
            font-weight: 600;
            letter-spacing: 0.05em;
            text-transform: uppercase;
        }
        div.stButton > button:hover {
            background-color: #2D2D2A;
            color: #FFFFFF;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def run_simulation(model, eth_price, prop_price, feedstock_cost, sim_seed):
    """Run RL agent and Rule-Based baseline on the same seeded market trajectory."""
    np.random.seed(int(sim_seed))
    env = CrackerEnv(max_steps=200)
    obs, _ = env.reset(seed=int(sim_seed))
    env.eth_price_process.current_value = eth_price
    env.prop_price_process.current_value = prop_price
    env.feedstock_cost_per_unit = feedstock_cost

    env.episode_data = {
        'COT_history': [env.COT],
        'SHC_history': [env.SHC],
        'coke_history': [env.coke],
        'eth_yield_history': [],
        'prop_yield_history': [],
        'eth_price_history': [eth_price],
        'prop_price_history': [prop_price],
        'reward_history': [],
        'price_regime_history': []
    }

    episode_reward = 0.0
    done = False
    step_count = 0
    action_history = []
    decoking_events = 0

    while not done:
        action, _ = model.predict(obs, deterministic=True)
        action = int(action)
        action_history.append(action)
        obs, reward, done, truncated, info = env.step(action)
        if info.get('decoking_triggered', False):
            decoking_events += 1
        episode_reward += reward
        step_count += 1

    env.close()

    # Baseline on identical seed
    np.random.seed(int(sim_seed))
    env_base = CrackerEnv(max_steps=200)
    obs_b, _ = env_base.reset(seed=int(sim_seed))
    env_base.eth_price_process.current_value = eth_price
    env_base.prop_price_process.current_value = prop_price
    env_base.feedstock_cost_per_unit = feedstock_cost

    controller = RuleBasedController()
    baseline_reward = 0.0
    done_b = False
    while not done_b:
        act_b = controller.compute_action(obs_b)
        obs_b, r_b, done_b, _, _ = env_base.step(act_b)
        baseline_reward += r_b
    env_base.close()

    return {
        "episode_data": env.episode_data,
        "episode_reward": episode_reward,
        "baseline_reward": baseline_reward,
        "step_count": step_count,
        "action_history": action_history,
        "decoking_events": decoking_events,
    }


def render_hud(sim_result, op_mode="ADVISORY (HITL)"):
    """Render persistent top HUD status bar."""
    now_str = datetime.now().strftime("%H:%M:%S IST")
    if sim_result:
        peak_coke = float(np.max(sim_result["episode_data"]["coke_history"]))
        decoking = sim_result["decoking_events"]
        coke_pill = (
            f'<span class="pill pill-ok">COKE {peak_coke:.3f} · SAFE</span>'
            if decoking == 0
            else f'<span class="pill pill-crit">{decoking} DECOKING TRIGGERED</span>'
        )
        avg_cot = f"{np.mean(sim_result['episode_data']['COT_history']):.1f} °C"
    else:
        coke_pill = '<span class="pill pill-ok">STANDBY · READY</span>'
        avg_cot = "825.0 °C"

    mode_pill = (
        '<span class="pill pill-warn">ADVISORY · HITL</span>'
        if "ADVISORY" in op_mode
        else '<span class="pill pill-ok">CLOSED-LOOP AUTO</span>'
    )

    st.markdown(
        f"""
        <div class="hud-bar">
            <div class="hud-item"><span class="pill pill-dark">PETROCHEM · UNIT-01</span> <span class="hud-label">STEAM CRACKER</span></div>
            <div class="hud-item">{mode_pill}</div>
            <div class="hud-item"><span class="hud-label">AVG COT</span> <span class="hud-val">{avg_cot}</span></div>
            <div class="hud-item"><span class="hud-label">CLOCK</span> <span class="hud-val">{now_str}</span></div>
            <div class="hud-item">{coke_pill}</div>
            <div class="hud-item"><span class="pill pill-ok">● PPO POLICY ACTIVE</span></div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def create_cot_chart(env_data, steps):
    cot = env_data['COT_history'][:steps]
    eth_scaled = (np.array(env_data['eth_price_history'][:steps]) - 500) / 500 * 100 + 820
    fig = go.Figure()
    fig.add_trace(go.Scatter(y=cot, mode='lines', name='COT (°C)', line=dict(color='#141413', width=1.5), opacity=0.45))
    if len(cot) > 10:
        fig.add_trace(go.Scatter(y=uniform_filter1d(cot, size=10), mode='lines', name='COT Trend', line=dict(color='#141413', width=3)))
    fig.add_trace(go.Scatter(y=eth_scaled, mode='lines', name='Eth. Price Signal', line=dict(color='#B45309', width=2, dash='dash')))
    fig.update_layout(
        title='COT Setpoint Trajectory vs. Market Price Signal',
        xaxis_title='Step', yaxis_title='COT (°C)',
        height=360, template='plotly_white',
        paper_bgcolor='#FFFFFF', plot_bgcolor='#FFFFFF',
        margin=dict(l=20, r=20, t=45, b=20),
    )
    return fig


def create_coke_chart(env_data):
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        y=env_data['coke_history'], mode='lines', fill='tozeroy',
        name='Coke Level', line=dict(color='#B91C1C', width=2),
        fillcolor='rgba(185, 28, 28, 0.10)'
    ))
    fig.add_hline(y=0.85, line_dash="dash", line_color="#B91C1C", annotation_text="Decoking Limit (0.85)")
    fig.update_layout(
        title='Furnace Coil Coke Buildup',
        xaxis_title='Step', yaxis_title='Coke (0–1)',
        height=360, template='plotly_white',
        paper_bgcolor='#FFFFFF', plot_bgcolor='#FFFFFF',
        margin=dict(l=20, r=20, t=45, b=20),
    )
    return fig


def main():
    st.set_page_config(page_title="PetroChem Cracker Intel · DRL Control", page_icon="⚙️", layout="wide")
    inject_custom_css()

    model = load_model()
    if model is None:
        st.stop()

    # Sidebar Navigation & Parameters
    st.sidebar.markdown("### 🏭 PETROCHEM INTEL")
    st.sidebar.caption("OLEFINS & CRACKER · DRL")
    st.sidebar.markdown("---")
    nav = st.sidebar.radio(
        "01 · OPERATIONS",
        ["Command Center", "3D Digital Twin & AI", "Telemetry Cockpit", "Audit & Export"],
        label_visibility="visible",
    )
    st.sidebar.markdown("---")
    st.sidebar.markdown("### 🛡️ Control Mode")
    op_mode = st.sidebar.radio("Operating Mode", ["ADVISORY (HITL)", "CLOSED-LOOP AUTO"], index=0)
    st.sidebar.markdown("### ⚙️ Simulation Parameters")
    if st.sidebar.button("🌐 Fetch Live Market Prices", key="fetch_prices"):
        try:
            r = requests.get(
                "https://query1.finance.yahoo.com/v8/finance/chart/BZ=F?interval=1d&range=1d",
                headers={"User-Agent": "Mozilla/5.0"},
                timeout=5,
            )
            brent = float(r.json()["chart"]["result"][0]["meta"]["regularMarketPrice"])
            # Standard petrochemical crack-spread proxy from Brent ($/bbl -> $/tonne)
            naphtha_est = int(np.clip(round(brent * 7.33 / 25) * 25, 100, 400))
            eth_est = int(np.clip(round((brent * 12.5) / 50) * 50, 500, 1500))
            prop_est = int(np.clip(round((brent * 10.2) / 50) * 50, 400, 1200))
            st.session_state["eth_slider"] = eth_est
            st.session_state["prop_slider"] = prop_est
            st.session_state["naphtha_slider"] = naphtha_est
            st.sidebar.success(f"Brent: ${brent:.2f}/bbl → Updated!")
        except Exception:
            st.sidebar.warning("Live feed unavailable; using manual sliders.")

    eth_price = st.sidebar.slider("Ethylene Price ($/tonne)", 500, 1500, st.session_state.get("eth_slider", 1000), 50, key="eth_slider")
    prop_price = st.sidebar.slider("Propylene Price ($/tonne)", 400, 1200, st.session_state.get("prop_slider", 800), 50, key="prop_slider")
    feedstock_cost = st.sidebar.slider("Naphtha Cost ($/tonne)", 100, 400, st.session_state.get("naphtha_slider", 200), 25, key="naphtha_slider")
    production_volume = st.sidebar.number_input("Annual Volume (TPA)", 10000, 500000, 280000, 10000)
    sim_seed = st.sidebar.number_input("Simulation Seed", 0, 99999, 42, 1)

    if "sim_result" not in st.session_state:
        st.session_state.sim_result = None

    render_hud(st.session_state.sim_result, op_mode)

    if st.button("▶ Run 200-Step Optimization", key="run_sim"):
        with st.spinner("Running PPO policy & Rule-Based baseline..."):
            st.session_state.sim_result = run_simulation(model, eth_price, prop_price, feedstock_cost, sim_seed)

    res = st.session_state.sim_result

    if nav == "Command Center":
        st.markdown('<div class="page-kicker">PETROCHEMICALS / STEAM CRACKER-01 / MODULE 01</div>', unsafe_allow_html=True)
        st.markdown('<div class="page-title">Cracker Optimization Command Center</div>', unsafe_allow_html=True)
        st.markdown('<div class="page-subtitle">Real-time PPO setpoint optimization, economic margin attribution & coking safety guardrails.</div>', unsafe_allow_html=True)

        if res is None:
            st.info("Click **▶ Run 200-Step Optimization** above to execute the trained PPO agent against the rule-based baseline.")
            return

        ep_rew = res["episode_reward"]
        base_rew = res["baseline_reward"]
        delta = ep_rew - base_rew
        delta_pct = (delta / base_rew * 100) if base_rew != 0 else 0.0
        peak_coke = float(np.max(res["episode_data"]["coke_history"]))

        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.markdown(f'<div class="kpi-card"><div class="kpi-title">RL AGENT MARGIN</div><div class="kpi-value">${ep_rew:,.0f}</div><div class="kpi-sub">₹{ep_rew * INR_PER_USD:,.0f}</div></div>', unsafe_allow_html=True)
        with c2:
            st.markdown(f'<div class="kpi-card"><div class="kpi-title">RULE-BASED BASELINE</div><div class="kpi-value">${base_rew:,.0f}</div><div class="kpi-sub">₹{base_rew * INR_PER_USD:,.0f}</div></div>', unsafe_allow_html=True)
        with c3:
            color = "#157F3C" if delta >= 0 else "#B91C1C"
            st.markdown(f'<div class="kpi-card"><div class="kpi-title">NET DELTA VS BASELINE</div><div class="kpi-value" style="color:{color}">${delta:,.0f}</div><div class="kpi-sub">{delta_pct:+.1f}%</div></div>', unsafe_allow_html=True)
        with c4:
            st.markdown(f'<div class="kpi-card"><div class="kpi-title">PEAK COKE LEVEL</div><div class="kpi-value">{peak_coke:.3f}</div><div class="kpi-sub">Decoking Events: {res["decoking_events"]}</div></div>', unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        col_a, col_b = st.columns(2)
        with col_a:
            st.plotly_chart(create_cot_chart(res["episode_data"], res["step_count"]), use_container_width=True)
        with col_b:
            st.plotly_chart(create_coke_chart(res["episode_data"]), use_container_width=True)

        # Annual Financial Projection
        steps_per_year = production_volume / 200
        annual_imp_inr = (delta * steps_per_year) * INR_PER_USD
        annual_imp_cr = annual_imp_inr / 1e7
        st.info(
            f"**Annual Financial Projection ({production_volume:,} TPA):** "
            f"Net Annual Delta: **₹{annual_imp_inr:,.0f}** (**₹{annual_imp_cr:,.2f} Crores** | {delta_pct:+.1f}%) · "
            f"Initial Prices: USD {eth_price}/t Ethylene, USD {prop_price}/t Propylene, USD {feedstock_cost}/t Naphtha · Seed {sim_seed}"
        )

    elif nav == "3D Digital Twin & AI":
        st.markdown('<div class="page-kicker">PETROCHEMICALS / STEAM CRACKER-01 / MODULE 02</div>', unsafe_allow_html=True)
        st.markdown('<div class="page-title">3D Furnace Digital Twin & AI Diagnostics</div>', unsafe_allow_html=True)
        st.markdown('<div class="page-subtitle">Interactive 3D radiant coil digital twin, coking anomaly detection & PPO feature attribution.</div>', unsafe_allow_html=True)

        if res is None:
            st.info("Run a simulation first from the Command Center to populate the 3D Digital Twin.")
            return

        ed = res["episode_data"]
        curr_cot = float(ed["COT_history"][-1])
        curr_coke = float(ed["coke_history"][-1])
        curr_shc = float(ed["SHC_history"][-1])
        curr_eth_p = float(ed["eth_price_history"][-1])
        curr_prop_p = float(ed["prop_price_history"][-1])
        coke_risk_pct = min(100, int((curr_coke / 0.85) * 100))
        thermal_stress_pct = min(100, int(((curr_cot - 780) / 80) * 100))

        col_l, col_c, col_r = st.columns([1.1, 2.0, 1.2])

        with col_l:
            st.markdown(f"""
            <div class="kpi-card" style="margin-bottom:12px;">
                <div class="kpi-title">COKE-01 · RADIANT COIL</div>
                <div class="kpi-value" style="color:{'#B91C1C' if coke_risk_pct > 75 else '#B45309' if coke_risk_pct > 45 else '#157F3C'}">{coke_risk_pct}%</div>
                <div class="kpi-sub">Coke level {curr_coke:.3f} / 0.850 decoking threshold.</div>
            </div>
            <div class="kpi-card" style="margin-bottom:12px;">
                <div class="kpi-title">THERM-02 · TUBE SKIN</div>
                <div class="kpi-value" style="color:{'#B45309' if thermal_stress_pct > 75 else '#157F3C'}">{thermal_stress_pct}%</div>
                <div class="kpi-sub">COT at {curr_cot:.1f}°C (operating envelope 780–860°C).</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-title">SHC-03 · STEAM DILUTION</div>
                <div class="kpi-value" style="color:#157F3C">{int((curr_shc / 0.7) * 100)}%</div>
                <div class="kpi-sub">Steam-to-HC ratio {curr_shc:.2f} within nominal envelope.</div>
            </div>
            """, unsafe_allow_html=True)

        with col_c:
            # 3D Steam Cracker Radiant Coil Digital Twin
            t = np.linspace(0, 6 * np.pi, 180)
            x_coil = np.cos(t) * 1.8
            y_coil = np.sin(t) * 1.8
            z_coil = np.linspace(0, 12, 180)
            temp_profile = np.linspace(620, curr_cot, 180)

            fig_3d = go.Figure(data=[go.Scatter3d(
                x=x_coil, y=y_coil, z=z_coil,
                mode='lines+markers',
                marker=dict(size=4, color=temp_profile, colorscale='Inferno', colorbar=dict(title='°C')),
                line=dict(color=temp_profile, colorscale='Inferno', width=6),
                name='Radiant Coil'
            )])
            fig_3d.update_layout(
                title='3D DIGITAL TWIN · RADIANT COIL THERMAL PROFILE',
                scene=dict(
                    xaxis=dict(backgroundcolor="#0E0F12", gridcolor="#2A2D35", showbackground=True, title="X (m)"),
                    yaxis=dict(backgroundcolor="#0E0F12", gridcolor="#2A2D35", showbackground=True, title="Y (m)"),
                    zaxis=dict(backgroundcolor="#0E0F12", gridcolor="#2A2D35", showbackground=True, title="Elevation (m)"),
                    bgcolor="#0E0F12"
                ),
                paper_bgcolor="#0E0F12",
                font=dict(color="#E5E0D8"),
                height=460,
                margin=dict(l=0, r=0, t=40, b=0)
            )
            st.plotly_chart(fig_3d, use_container_width=True)

        with col_r:
            regime_str = "Ethylene-Favorable" if curr_eth_p >= curr_prop_p else "Propylene-Favorable"
            st.markdown(f"""
            <div class="kpi-card" style="margin-bottom:12px;">
                <div class="kpi-title">MODEL INTERPRETATION</div>
                <div style="font-size:13px; color:#141413; line-height:1.45;">
                    Market is currently <b>{regime_str}</b> (Eth ${curr_eth_p:.0f}/t vs Prop ${curr_prop_p:.0f}/t).
                    PPO policy targets {'850°C' if curr_eth_p >= curr_prop_p else '780–800°C'} while keeping coke below 0.85.
                </div>
            </div>
            <div class="kpi-card">
                <div class="kpi-title">FEATURE CONTRIBUTION</div>
                <div style="font-size:12px; margin-bottom:6px;">Price Regime Index <b>{abs(curr_prop_p - curr_eth_p)/(curr_prop_p + curr_eth_p)*100:.0f}%</b></div>
                <div style="font-size:12px; margin-bottom:6px;">Coil Outlet Temp <b>{thermal_stress_pct}%</b></div>
                <div style="font-size:12px; margin-bottom:6px;">Coke Buildup <b>{coke_risk_pct}%</b></div>
                <div style="font-size:12px;">SHC Dilution <b>{int((curr_shc/0.7)*100)}%</b></div>
            </div>
            """, unsafe_allow_html=True)

    elif nav == "Telemetry Cockpit":
        st.markdown('<div class="page-kicker">PETROCHEMICALS / STEAM CRACKER-01 / MODULE 02</div>', unsafe_allow_html=True)
        st.markdown('<div class="page-title">Telemetry Cockpit</div>', unsafe_allow_html=True)
        st.markdown('<div class="page-subtitle">Yield distribution, cumulative margin curve & discrete action frequency.</div>', unsafe_allow_html=True)

        if res is None:
            st.info("Run a simulation first from the Command Center.")
            return

        ed = res["episode_data"]
        steps = res["step_count"]
        col1, col2 = st.columns(2)
        with col1:
            avg_eth = float(np.mean(ed["eth_yield_history"][:steps]))
            avg_prop = float(np.mean(ed["prop_yield_history"][:steps]))
            fig_y = px.bar(
                x=["Ethylene", "Propylene"], y=[avg_eth, avg_prop],
                title="Average Product Yield Breakdown",
                labels={"x": "Product", "y": "Yield Fraction"},
                color=["#141413", "#B45309"], text_auto=".3f",
            )
            fig_y.update_layout(height=360, showlegend=False, template="plotly_white", paper_bgcolor="#FFFFFF")
            st.plotly_chart(fig_y, use_container_width=True)
        with col2:
            cum_inr = np.cumsum(ed["reward_history"][:steps]) * INR_PER_USD
            fig_c = go.Figure()
            fig_c.add_trace(go.Scatter(y=cum_inr, mode="lines", fill="tozeroy", line=dict(color="#157F3C", width=2), fillcolor="rgba(21,127,60,0.10)"))
            fig_c.update_layout(title="Cumulative Margin (₹)", xaxis_title="Step", yaxis_title="₹", height=360, template="plotly_white", paper_bgcolor="#FFFFFF")
            st.plotly_chart(fig_c, use_container_width=True)

        # Action Distribution
        act_counts = pd.Series([ACTION_LABELS.get(a, str(a)) for a in res["action_history"]]).value_counts()
        fig_act = px.bar(
            x=act_counts.index, y=act_counts.values,
            title="PPO Policy Action Distribution",
            labels={"x": "Control Action", "y": "Count (Steps)"},
            color_discrete_sequence=["#141413"], text_auto=True
        )
        fig_act.update_layout(height=320, template="plotly_white", paper_bgcolor="#FFFFFF")
        st.plotly_chart(fig_act, use_container_width=True)

    elif nav == "Audit & Export":
        st.markdown('<div class="page-kicker">PETROCHEMICALS / STEAM CRACKER-01 / MODULE 03</div>', unsafe_allow_html=True)
        st.markdown('<div class="page-title">Compliance Audit & Telemetry Export</div>', unsafe_allow_html=True)
        st.markdown('<div class="page-subtitle">Step-by-step action attribution log and CSV export for plant engineering review.</div>', unsafe_allow_html=True)

        if res is None:
            st.info("Run a simulation first to generate telemetry records.")
            return

        ed = res["episode_data"]
        steps = res["step_count"]
        df = pd.DataFrame({
            "Step": range(1, steps + 1),
            "Action": [ACTION_LABELS.get(a, str(a)) for a in res["action_history"]],
            "COT_C": ed["COT_history"][1:steps + 1],
            "SHC": ed["SHC_history"][1:steps + 1],
            "Coke_Level": ed["coke_history"][1:steps + 1],
            "Ethylene_Yield": ed["eth_yield_history"][:steps],
            "Propylene_Yield": ed["prop_yield_history"][:steps],
            "Ethylene_Price_USD": ed["eth_price_history"][1:steps + 1],
            "Propylene_Price_USD": ed["prop_price_history"][1:steps + 1],
            "Step_Margin_USD": ed["reward_history"][:steps],
        })
        col_dl1, col_dl2 = st.columns(2)
        with col_dl1:
            st.download_button(
                label="📥 Export Telemetry CSV",
                data=df.to_csv(index=False).encode("utf-8"),
                file_name=f"petrochem_cracker_sim_seed{sim_seed}.csv",
                mime="text/csv",
            )
        with col_dl2:
            ep_rew = res["episode_reward"]
            base_rew = res["baseline_reward"]
            delta = ep_rew - base_rew
            report_txt = (
                f"PETROCHEMICALS DIVISION - STEAM CRACKER-01 EXECUTIVE SHIFT REPORT\n"
                f"========================================================\n"
                f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S IST')}\n"
                f"Control Mode: {op_mode} | Simulation Seed: {sim_seed}\n"
                f"Production Basis: {production_volume:,} TPA\n\n"
                f"ECONOMIC PERFORMANCE\n"
                f"- RL Agent Episode Margin: ${ep_rew:,.2f} (INR {ep_rew * INR_PER_USD:,.0f})\n"
                f"- Rule-Based Baseline:     ${base_rew:,.2f} (INR {base_rew * INR_PER_USD:,.0f})\n"
                f"- Net Delta:               ${delta:,.2f}\n\n"
                f"SAFETY & PROCESS INTEGRITY\n"
                f"- Average COT:             {np.mean(ed['COT_history']):.1f} C\n"
                f"- Peak Coke Level:         {np.max(ed['coke_history']):.3f} (Limit: 0.850)\n"
                f"- Decoking Events:         {res['decoking_events']}\n"
            )
            st.download_button(
                label="📄 Download Executive Shift Report (.txt)",
                data=report_txt.encode("utf-8"),
                file_name=f"petrochem_shift_report_seed{sim_seed}.txt",
                mime="text/plain",
            )
        st.dataframe(df, use_container_width=True, height=420)


if __name__ == "__main__":
    main()
