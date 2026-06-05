# -*- coding: utf-8 -*-
"""
Diagnostic evaluation: Does the agent actually adapt COT to price regimes?
Tracks action usage, COT trajectories, and price-regime correlation.
"""
import os
import sys
import io

# Force UTF-8 output on Windows
if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from stable_baselines3 import PPO
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from env.cracker_env import CrackerEnv

ACTION_NAMES = {
    0: "COT +15C",
    1: "COT -15C",
    2: "SHC +0.05",
    3: "SHC -0.05",
    4: "Set COT=800",
    5: "Set COT=850",
}

def run_diagnostic(model_path="./models/ppo_cracker_agent", n_episodes=20):
    model = PPO.load(model_path)
    env = CrackerEnv()

    # Collectors across all episodes
    all_actions = []
    # Per-step: (price_regime, COT, action, eth_price, prop_price)
    all_steps = []
    episode_summaries = []

    for ep in range(n_episodes):
        obs, _ = env.reset()
        done = False
        ep_actions = []
        ep_rewards = 0

        while not done:
            action, _ = model.predict(obs, deterministic=True)
            action = int(action)
            ep_actions.append(action)

            # Record pre-action state
            price_regime = obs[5]
            cot_before = obs[0]
            eth_price = obs[3]
            prop_price = obs[4]

            obs, reward, done, _, info = env.step(action)
            cot_after = obs[0]
            ep_rewards += reward

            all_steps.append({
                'price_regime': price_regime,
                'cot_before': cot_before,
                'cot_after': cot_after,
                'action': action,
                'eth_price': eth_price,
                'prop_price': prop_price,
                'reward': reward,
            })

        all_actions.extend(ep_actions)
        
        # Compute episode-level stats
        cots = env.episode_data['COT_history']
        regimes = env.episode_data['price_regime_history']
        action_counts = Counter(ep_actions)
        
        episode_summaries.append({
            'episode': ep + 1,
            'reward': ep_rewards,
            'mean_cot': np.mean(cots),
            'min_cot': np.min(cots),
            'max_cot': np.max(cots),
            'cot_std': np.std(cots),
            'mean_regime': np.mean(regimes) if regimes else 0,
            'action_counts': action_counts,
        })

    env.close()

    # ---- ANALYSIS ----
    print("=" * 80)
    print("DIAGNOSTIC: Agent Behavior Analysis")
    print("=" * 80)

    # 1. Overall action distribution
    action_counter = Counter(all_actions)
    total_actions = len(all_actions)
    print("\n1. OVERALL ACTION DISTRIBUTION")
    print("-" * 40)
    for a in range(6):
        count = action_counter.get(a, 0)
        pct = 100 * count / total_actions
        bar = "#" * int(pct / 2)
        print(f"   {ACTION_NAMES[a]:>14s}: {count:5d} ({pct:5.1f}%) {bar}")

    # 2. Price-regime conditioned behavior
    steps_arr = np.array([(s['price_regime'], s['cot_after'], s['action']) for s in all_steps])
    prop_favorable = steps_arr[steps_arr[:, 0] > 0.0]   # propylene more valuable
    eth_favorable = steps_arr[steps_arr[:, 0] <= 0.0]    # ethylene more valuable

    print("\n2. COT BY PRICE REGIME")
    print("-" * 40)
    if len(prop_favorable) > 0:
        print(f"   When propylene favorable (regime > 0): n={len(prop_favorable)}")
        print(f"     Mean COT = {prop_favorable[:, 1].mean():.1f}°C")
        print(f"     Median COT = {np.median(prop_favorable[:, 1]):.1f}°C")
        pf_actions = Counter(prop_favorable[:, 2].astype(int))
        print(f"     Top actions: ", end="")
        for a, c in pf_actions.most_common(3):
            print(f"{ACTION_NAMES[int(a)]}={100*c/len(prop_favorable):.0f}%  ", end="")
        print()
    if len(eth_favorable) > 0:
        print(f"   When ethylene favorable (regime <= 0): n={len(eth_favorable)}")
        print(f"     Mean COT = {eth_favorable[:, 1].mean():.1f}°C")
        print(f"     Median COT = {np.median(eth_favorable[:, 1]):.1f}°C")
        ef_actions = Counter(eth_favorable[:, 2].astype(int))
        print(f"     Top actions: ", end="")
        for a, c in ef_actions.most_common(3):
            print(f"{ACTION_NAMES[int(a)]}={100*c/len(eth_favorable):.0f}%  ", end="")
        print()

    cot_diff = (prop_favorable[:, 1].mean() if len(prop_favorable) > 0 else 0) - \
               (eth_favorable[:, 1].mean() if len(eth_favorable) > 0 else 0)
    print(f"\n   ΔMean COT (prop_favorable - eth_favorable) = {cot_diff:+.1f}°C")
    if abs(cot_diff) < 5:
        print("   ⚠️  Agent shows LITTLE price-sensitivity in COT (< 5°C difference)")
    elif cot_diff < -10:
        print("   ✅ Agent LOWERS COT when propylene is valuable (correct behavior!)")
    else:
        print(f"   ℹ️  COT difference is {cot_diff:+.1f}°C")

    # 3. Does the agent ever use the direct setpoint actions?
    print("\n3. DIRECT SETPOINT ACTION USAGE")
    print("-" * 40)
    set800_count = action_counter.get(4, 0)
    set850_count = action_counter.get(5, 0)
    print(f"   Set COT=800 (action 4): {set800_count} times ({100*set800_count/total_actions:.1f}%)")
    print(f"   Set COT=850 (action 5): {set850_count} times ({100*set850_count/total_actions:.1f}%)")
    if set800_count == 0 and set850_count == 0:
        print("   ⚠️  Agent NEVER uses direct setpoint actions!")
    elif set800_count > 0:
        # When does it use set800?
        set800_regimes = [s['price_regime'] for s in all_steps if s['action'] == 4]
        print(f"   Set COT=800 used when mean price_regime = {np.mean(set800_regimes):.3f}")
    
    # 4. Episode-level summaries
    print("\n4. EPISODE SUMMARIES")
    print("-" * 80)
    print(f"   {'Ep':>3s}  {'Reward':>10s}  {'Mean COT':>9s}  {'COT Range':>14s}  {'COT σ':>6s}  {'Regime':>7s}")
    for es in episode_summaries:
        print(f"   {es['episode']:3d}  {es['reward']:10.0f}  {es['mean_cot']:9.1f}  "
              f"{es['min_cot']:6.0f}-{es['max_cot']:<6.0f}  {es['cot_std']:6.1f}  {es['mean_regime']:+7.3f}")

    # 5. Correlation
    regimes = np.array([s['price_regime'] for s in all_steps])
    cots = np.array([s['cot_after'] for s in all_steps])
    corr = np.corrcoef(regimes, cots)[0, 1]
    print(f"\n5. CORRELATION: price_regime vs COT = {corr:.4f}")
    if corr < -0.1:
        print("   ✅ Negative correlation — agent lowers COT when propylene is valuable")
    elif abs(corr) < 0.1:
        print("   ⚠️  Near-zero correlation — agent is NOT adapting COT to prices")
    else:
        print(f"   ℹ️  Positive correlation ({corr:.3f}) — agent raises COT when propylene is valuable")

    # ---- PLOTS ----
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("PPO Agent Diagnostic: Price-Regime Sensitivity", fontsize=14, fontweight='bold')

    # Plot 1: Action distribution
    ax = axes[0, 0]
    actions_list = list(range(6))
    counts = [action_counter.get(a, 0) for a in actions_list]
    colors = ['#e74c3c', '#3498db', '#2ecc71', '#f39c12', '#9b59b6', '#1abc9c']
    ax.barh([ACTION_NAMES[a] for a in actions_list], counts, color=colors)
    ax.set_xlabel("Count")
    ax.set_title("Overall Action Distribution")

    # Plot 2: COT vs price regime scatter
    ax = axes[0, 1]
    sample_idx = np.random.choice(len(regimes), min(2000, len(regimes)), replace=False)
    ax.scatter(regimes[sample_idx], cots[sample_idx], alpha=0.15, s=8, c=regimes[sample_idx],
               cmap='RdYlGn', edgecolors='none')
    ax.set_xlabel("Price Regime (+ = propylene favorable)")
    ax.set_ylabel("COT (°C)")
    ax.set_title(f"COT vs Price Regime (r={corr:.3f})")
    ax.axvline(0, color='gray', linestyle='--', alpha=0.5)
    # Add trend line
    z = np.polyfit(regimes, cots, 1)
    x_line = np.linspace(regimes.min(), regimes.max(), 100)
    ax.plot(x_line, np.polyval(z, x_line), 'r-', linewidth=2, label=f'Trend (slope={z[0]:.1f})')
    ax.legend()

    # Plot 3: Example episode COT + price trajectory
    # Pick an episode with interesting regime variation
    best_ep_idx = np.argmax([es['cot_std'] for es in episode_summaries])
    obs, _ = env.reset()
    # Re-run best episode (just use episode 0 for reproducibility)
    env2 = CrackerEnv()
    np.random.seed(42)
    obs, _ = env2.reset()
    done = False
    trace_cots, trace_regimes, trace_actions = [], [], []
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        action = int(action)
        trace_regimes.append(obs[5])
        trace_cots.append(obs[0])
        trace_actions.append(action)
        obs, _, done, _, _ = env2.step(action)

    ax = axes[1, 0]
    steps_x = range(len(trace_cots))
    ax.plot(steps_x, trace_cots, color='#e74c3c', linewidth=1.5, label='COT')
    ax.set_ylabel("COT (°C)", color='#e74c3c')
    ax.set_xlabel("Step")
    ax.set_title("Example Episode: COT & Price Regime Over Time")
    ax2 = ax.twinx()
    ax2.plot(steps_x, trace_regimes, color='#3498db', linewidth=1.0, alpha=0.7, label='Price Regime')
    ax2.set_ylabel("Price Regime", color='#3498db')
    ax2.axhline(0, color='gray', linestyle='--', alpha=0.4)
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc='upper right', fontsize=8)

    # Plot 4: Action usage by regime bin
    ax = axes[1, 1]
    regime_bins = [(-1, -0.15), (-0.15, -0.05), (-0.05, 0.05), (0.05, 0.15), (0.15, 1)]
    bin_labels = ['Strong\nEth', 'Mild\nEth', 'Neutral', 'Mild\nProp', 'Strong\nProp']
    bin_data = {a: [] for a in range(6)}
    for lo, hi in regime_bins:
        mask = (regimes >= lo) & (regimes < hi)
        bin_actions = np.array(all_actions)[mask[:len(all_actions)]] if mask.sum() > 0 else []
        bin_total = len(bin_actions) if len(bin_actions) > 0 else 1
        for a in range(6):
            bin_data[a].append(100 * np.sum(bin_actions == a) / bin_total)

    x_pos = np.arange(len(bin_labels))
    width = 0.13
    for a in range(6):
        ax.bar(x_pos + a * width, bin_data[a], width, label=ACTION_NAMES[a], color=colors[a])
    ax.set_xticks(x_pos + 2.5 * width)
    ax.set_xticklabels(bin_labels, fontsize=8)
    ax.set_ylabel("Action %")
    ax.set_title("Action Distribution by Price Regime")
    ax.legend(fontsize=7, ncol=2)

    plt.tight_layout()
    plot_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "diagnostic_results.png")
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\n📊 Diagnostic plot saved to: {plot_path}")
    print("=" * 80)

    return corr, cot_diff


if __name__ == "__main__":
    os.makedirs("./models", exist_ok=True)
    corr, cot_diff = run_diagnostic()
