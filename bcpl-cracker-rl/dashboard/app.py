import os
import sys
import numpy as np
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
from stable_baselines3 import PPO
from scipy.ndimage import uniform_filter1d

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from env.cracker_env import CrackerEnv

# Exchange rate: INR per USD
INR_PER_USD = 83


@st.cache_resource
def load_model():
    """Load the trained PPO model."""
    # Resolve path relative to this script's directory for Streamlit Cloud hosting compatibility
    dir_path = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    model_path = os.path.join(dir_path, "models", "ppo_cracker_agent.zip")
    if os.path.exists(model_path):
        return PPO.load(model_path)
    else:
        # Fallback to current working directory
        fallback_path = "./models/ppo_cracker_agent.zip"
        if os.path.exists(fallback_path):
            return PPO.load(fallback_path)
        st.error(f"❌ Model not found at {model_path}. Please train the model first using `python agents/train_ppo.py`")
        return None


from baselines.rule_based import RuleBasedController


def calculate_baseline_margin(env_data, feedstock_cost_per_unit):
    """
    Calculate margin using the RuleBasedController to match current env actions.
    """
    env_baseline = CrackerEnv(max_steps=200)
    obs_baseline, _ = env_baseline.reset()
    env_baseline.feedstock_cost_per_unit = feedstock_cost_per_unit
    
    # Set initial prices to match
    if env_data['eth_price_history']:
        env_baseline.eth_price_process.current_value = env_data['eth_price_history'][0]
    if env_data['prop_price_history']:
        env_baseline.prop_price_process.current_value = env_data['prop_price_history'][0]
    
    controller = RuleBasedController()
    baseline_reward = 0
    done = False
    
    while not done:
        action = controller.compute_action(obs_baseline)
        obs_baseline, reward, done, truncated, info = env_baseline.step(action)
        baseline_reward += reward
    
    env_baseline.close()
    return baseline_reward


def create_plotly_dashboard(env_data, episode_steps):
    """
    Create interactive Plotly dashboard with multiple subplots.
    """
    fig = go.Figure()
    
    # COT behavior with price signal (scaled)
    cot_history = env_data['COT_history'][:episode_steps]
    eth_price_normalized = (np.array(env_data['eth_price_history'][:episode_steps]) - 500) / 500  # Normalize to ~0-1 range
    
    fig.add_trace(go.Scatter(
        x=list(range(len(cot_history))),
        y=cot_history,
        mode='lines',
        name='COT (°C)',
        line=dict(color='#1f77b4', width=2),
        yaxis='y1',
        opacity=0.6
    ))
    
    # Add smoothed trend line (window of 10 steps)
    if len(cot_history) > 10:
        cot_smoothed = uniform_filter1d(cot_history, size=10)
        fig.add_trace(go.Scatter(
            x=list(range(len(cot_smoothed))),
            y=cot_smoothed,
            mode='lines',
            name='COT Trend (smoothed)',
            line=dict(color='#1f77b4', width=3, dash='solid'),
            yaxis='y1'
        ))
    
    fig.add_trace(go.Scatter(
        x=list(range(len(eth_price_normalized))),
        y=eth_price_normalized * 100 + 820,  # Scale to COT range for visibility
        mode='lines',
        name='Eth. Price Signal (scaled)',
        line=dict(color='#ff7f0e', width=2, dash='dash'),
        yaxis='y1'
    ))
    
    # Update layout
    fig.update_layout(
        title='Agent COT Behavior vs Market Price Signal',
        xaxis_title='Step',
        yaxis_title='COT (°C) / Price Signal',
        hovermode='x unified',
        height=400,
        template='plotly_white'
    )
    
    return fig


def create_yield_breakdown_chart(env_data, episode_steps):
    """Create pie/bar chart showing yield breakdown."""
    eth_yields = env_data['eth_yield_history'][:episode_steps]
    prop_yields = env_data['prop_yield_history'][:episode_steps]
    
    avg_eth_yield = np.mean(eth_yields) if eth_yields else 0
    avg_prop_yield = np.mean(prop_yields) if prop_yields else 0
    
    fig = px.bar(
        x=['Ethylene', 'Propylene'],
        y=[avg_eth_yield, avg_prop_yield],
        title='Average Yield Breakdown',
        labels={'y': 'Average Yield (fraction)', 'x': 'Product'},
        color=['#1f77b4', '#ff7f0e'],
        text_auto='.3f'
    )
    fig.update_layout(height=350, showlegend=False, template='plotly_white')
    return fig


def create_cumulative_reward_chart(env_data, episode_steps):
    """Create cumulative reward chart with INR and USD display."""
    rewards = env_data['reward_history'][:episode_steps]
    cumulative = np.cumsum(rewards)
    cumulative_inr = cumulative * INR_PER_USD
    
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=list(range(len(cumulative))),
        y=cumulative_inr,
        mode='lines',
        fill='tozeroy',
        name='Cumulative Margin (₹)',
        line=dict(color='#2ca02c', width=2),
        yaxis='y1',
        customdata=cumulative,
        hovertemplate='<b>Step %{x}</b><br>₹%{y:,.0f}<br>$%{customdata:,.0f}<extra></extra>'
    ))
    
    fig.update_layout(
        title='Cumulative Margin Over Episode',
        xaxis_title='Step',
        yaxis_title='Cumulative Margin (₹)',
        height=350,
        template='plotly_white'
    )
    return fig


def main():
    st.set_page_config(page_title="BCPL Steam Cracker RL Dashboard", layout="wide")
    
    st.title("⚙️ BCPL Steam Cracker Optimization Dashboard")
    st.markdown("**Real-time RL Agent Simulation for Petrochemical Yield Optimization**")
    st.markdown("---")
    
    # Load model
    model = load_model()
    if model is None:
        st.stop()
    
    # Sidebar for parameters
    st.sidebar.header("📊 Simulation Parameters")
    
    eth_price = st.sidebar.slider(
        "Ethylene Price ($/tonne)",
        min_value=500,
        max_value=1500,
        value=1000,
        step=50
    )
    
    prop_price = st.sidebar.slider(
        "Propylene Price ($/tonne)",
        min_value=400,
        max_value=1200,
        value=800,
        step=50
    )
    
    feedstock_cost = st.sidebar.slider(
        "Naphtha Cost ($/tonne)",
        min_value=100,
        max_value=400,
        value=200,
        step=25
    )
    
    production_volume = st.sidebar.number_input(
        "Annual Production Volume (TPA)",
        min_value=10000,
        max_value=500000,
        value=280000,
        step=10000
    )
    
    # Run simulation
    if st.button("🚀 Run Agent Simulation", key="run_simulation"):
        st.info("⏳ Simulating 200-step episode (RL Agent)...")
        
        # Create environment
        env = CrackerEnv(max_steps=200)
        obs, _ = env.reset()
        
        # Override prices in the environment
        env.eth_price_process.current_value = eth_price
        env.prop_price_process.current_value = prop_price
        env.feedstock_cost_per_unit = feedstock_cost
        
        # Reset episode data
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
        
        # Run simulation
        episode_reward = 0
        done = False
        step_count = 0
        
        while not done:
            action, _states = model.predict(obs, deterministic=True)
            obs, reward, done, truncated, info = env.step(action)
            episode_reward += reward
            step_count += 1
        
        # Calculate baseline (rule-based controller)
        st.info("⏳ Simulating 200-step episode (Rule-based Baseline)...")
        baseline_reward = calculate_baseline_margin(env.episode_data, feedstock_cost)
        
        # Calculate improvement
        improvement = episode_reward - baseline_reward
        improvement_pct = (improvement / baseline_reward * 100) if baseline_reward != 0 else 0
        
        st.success(f"✅ Simulation Complete!")
        
        # Headline comparison
        col_rl, col_baseline, col_delta = st.columns(3)
        with col_rl:
            st.metric("🤖 RL Agent Margin", f"${episode_reward:,.0f}", delta=f"₹{episode_reward * INR_PER_USD:,.0f}")
        with col_baseline:
            st.metric("📏 Rule-Based Baseline", f"${baseline_reward:,.0f}", delta=f"₹{baseline_reward * INR_PER_USD:,.0f}")
        with col_delta:
            st.metric("📈 Improvement (Delta)", f"${improvement:,.0f}", delta=f"{improvement_pct:.1f}%", delta_color="inverse")
        
        # Additional metrics
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Avg COT (°C)", f"{np.mean(env.episode_data['COT_history']):.1f}")
        with col2:
            st.metric("Avg Eth. Yield", f"{np.mean(env.episode_data['eth_yield_history']):.3f}")
        with col3:
            st.metric("Avg Coke Level", f"{np.mean(env.episode_data['coke_history']):.3f}")
        with col4:
            st.metric("Episodes Completed", 1)
        
        st.markdown("---")
        
        # Visualizations
        col1, col2 = st.columns(2)
        
        with col1:
            fig1 = create_plotly_dashboard(env.episode_data, step_count)
            st.plotly_chart(fig1, use_container_width=True)
        
        with col2:
            fig2 = create_yield_breakdown_chart(env.episode_data, step_count)
            st.plotly_chart(fig2, use_container_width=True)
        
        col3, col4 = st.columns(2)
        
        with col3:
            fig3 = create_cumulative_reward_chart(env.episode_data, step_count)
            st.plotly_chart(fig3, use_container_width=True)
        
        with col4:
            # Coke buildup chart
            fig4 = go.Figure()
            fig4.add_trace(go.Scatter(
                x=list(range(len(env.episode_data['coke_history']))),
                y=env.episode_data['coke_history'],
                mode='lines',
                fill='tozeroy',
                name='Coke Level',
                line=dict(color='#d62728', width=2)
            ))
            fig4.add_hline(y=0.85, line_dash="dash", line_color="red", 
                          annotation_text="Decoking Trigger", annotation_position="right")
            fig4.update_layout(
                title='Coke Buildup Over Episode',
                xaxis_title='Step',
                yaxis_title='Coke Level (0-1)',
                height=350,
                template='plotly_white'
            )
            st.plotly_chart(fig4, use_container_width=True)
        
        st.markdown("---")
        
        # Financial impact calculation
        st.subheader("💰 Estimated Annual Financial Impact")
        
        # Margin per tonne (assuming 280 tonnes average feedstock per step simulation)
        steps_per_year = production_volume / 200  # Rough estimate
        daily_margin_rl = episode_reward * (steps_per_year / 365)
        daily_margin_baseline = baseline_reward * (steps_per_year / 365)
        daily_improvement = daily_margin_rl - daily_margin_baseline
        
        annual_margin_rl = daily_margin_rl * 365
        annual_margin_baseline = daily_margin_baseline * 365
        annual_improvement = daily_improvement * 365
        
        # Convert to INR
        daily_margin_rl_inr = daily_margin_rl * INR_PER_USD
        daily_margin_baseline_inr = daily_margin_baseline * INR_PER_USD
        daily_improvement_inr = daily_improvement * INR_PER_USD
        
        annual_margin_rl_inr = annual_margin_rl * INR_PER_USD
        annual_margin_baseline_inr = annual_margin_baseline * INR_PER_USD
        annual_improvement_inr = annual_improvement * INR_PER_USD
        
        # Display in INR (primary) with USD conversion
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric(
                "🤖 RL Agent Daily Margin",
                f"₹{daily_margin_rl_inr:,.0f}",
                f"(${daily_margin_rl:,.0f})"
            )
        with col2:
            st.metric(
                "📏 Baseline Daily Margin",
                f"₹{daily_margin_baseline_inr:,.0f}",
                f"(${daily_margin_baseline:,.0f})"
            )
        with col3:
            st.metric(
                "📈 Daily Improvement",
                f"₹{daily_improvement_inr:,.0f}",
                f"(${daily_improvement:,.0f})"
            )
        
        # Annual breakdown
        st.info(f"""
        **📊 Annual Financial Projection (Based on {production_volume:,} TPA Production):**
        
        **RL Agent Strategy:**
        - Annual Margin: ₹{annual_margin_rl_inr:,.0f} (${annual_margin_rl:,.0f})
        
        **Rule-Based Baseline:**
        - Annual Margin: ₹{annual_margin_baseline_inr:,.0f} (${annual_margin_baseline:,.0f})
        
        **🎯 HEADLINE RESULT:**
        - **Annual Improvement: ₹{annual_improvement_inr:,.0f} ({improvement_pct:.1f}%)**
        - **Monthly Improvement: ₹{annual_improvement_inr/12:,.0f}**
        
        **Assumptions:**
        - Ethylene Price: ${eth_price}/tonne
        - Propylene Price: ${prop_price}/tonne
        - Naphtha Cost: ${feedstock_cost}/tonne
        - Exchange Rate: ₹{INR_PER_USD}/USD
        """)
        
        env.close()
    
    # Instructions
    st.markdown("---")
    st.subheader("📋 Instructions")
    st.markdown("""
    1. **Set Parameters**: Use the sidebar to adjust market prices and production volume
    2. **Run Simulation**: Click the "Run Agent Simulation" button to execute the trained PPO agent
    3. **Analyze Results**: Review the interactive charts showing:
       - Agent's COT decisions vs. market price signals
       - Yield breakdown (ethylene vs propylene)
       - Cumulative margin over time
       - Coke buildup and decoking events
    4. **Financial Impact**: See estimated annual revenue improvement
    """)


if __name__ == "__main__":
    main()
