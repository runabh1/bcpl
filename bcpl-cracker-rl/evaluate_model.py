import os
import sys
import io

# Force UTF-8 output on Windows
if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

import numpy as np
from stable_baselines3 import PPO
import pandas as pd

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from env.cracker_env import CrackerEnv


def evaluate_model_detailed(num_episodes=5):
    """
    Evaluate the trained model with detailed prediction analysis.
    Shows what actions the model predicts and if they make economic sense.
    """
    print("=" * 80)
    print("DETAILED MODEL EVALUATION - Prediction Accuracy & Economic Soundness")
    print("=" * 80)
    
    # Load model
    model_path = "./models/ppo_cracker_agent"
    if not os.path.exists(model_path + ".zip"):
        print(f"[ERROR] Model not found at {model_path}")
        return
    
    model = PPO.load(model_path)
    env = CrackerEnv(max_steps=200)
    
    all_episodes_data = []
    
    for episode in range(num_episodes):
        print(f"\n{'='*80}")
        print(f"EPISODE {episode + 1}/{num_episodes}")
        print(f"{'='*80}")
        
        obs, _ = env.reset()
        episode_reward = 0
        done = False
        step = 0
        
        episode_details = {
            'episode': episode + 1,
            'steps': [],
            'total_reward': 0,
            'price_regimes': [],
            'actions': [],
            'cot_targets': [],
            'margins': []
        }
        
        action_names = {
            0: "COT +15C",
            1: "COT -15C",
            2: "SHC +0.05",
            3: "SHC -0.05",
            4: "Set COT=800",
            5: "Set COT=850",
        }
        
        while not done and step < 30:  # Show first 30 steps
            # Get model prediction
            action, _states = model.predict(obs, deterministic=True)
            action = int(action)  # Convert from numpy array to int
            
            # Extract current state
            cot, shc, coke, eth_price, prop_price, price_regime = obs
            
            # Calculate what the environment considers optimal
            if price_regime > 0.15:
                target_cot = 800
                regime_label = "HIGH PROPYLENE [PROPYLENE FA]"
            elif price_regime < -0.15:
                target_cot = 850
                regime_label = "HIGH ETHYLENE [ETHYLENE FA]"
            else:
                target_cot = 825
                regime_label = "BALANCED REGIME"
            
            # Calculate expected margin components
            eth_yield, prop_yield, coke_formation = env._calculate_yields()
            ethylene_revenue = eth_yield * 1.0 * eth_price
            propylene_revenue = prop_yield * 1.0 * prop_price
            margin = ethylene_revenue + propylene_revenue - env.feedstock_cost_per_unit - env.energy_cost_per_step
            
            # Take step
            obs, reward, done, truncated, info = env.step(action)
            episode_reward += reward
            
            # Store step details
            step_info = {
                'step': step + 1,
                'action': action_names[action],
                'cot': cot,
                'shc': shc,
                'eth_price': eth_price,
                'prop_price': prop_price,
                'price_regime': price_regime,
                'regime': regime_label,
                'target_cot': target_cot,
                'cot_alignment': abs(cot - target_cot),
                'eth_yield': eth_yield,
                'prop_yield': prop_yield,
                'margin': margin,
                'step_reward': reward
            }
            
            episode_details['steps'].append(step_info)
            episode_details['price_regimes'].append(regime_label)
            episode_details['actions'].append(action_names[action])
            episode_details['margins'].append(margin)
            
            step += 1
        
        episode_details['total_reward'] = episode_reward
        all_episodes_data.append(episode_details)
        
        # Print episode summary
        print(f"\nEpisode Reward: {episode_reward:,.2f}")
        print(f"Total Steps: {step}")
        print(f"Avg Margin per Step: ${np.mean(episode_details['margins']):,.2f}")
        print(f"Margin Range: ${min(episode_details['margins']):,.2f} to ${max(episode_details['margins']):,.2f}")
        
        # Show step-by-step details for first 10 steps
        print(f"\n{'Step':<6} {'Action':<15} {'COT':<8} {'Regime':<20} {'Target':<8} {'Align':<8} {'Margin':<12} {'Reward':<12}")
        print("-" * 100)
        
        for step_data in episode_details['steps'][:10]:
            print(
                f"{step_data['step']:<6} "
                f"{step_data['action']:<15} "
                f"{step_data['cot']:<8.1f} "
                f"{step_data['regime']:<20} "
                f"{step_data['target_cot']:<8.0f} "
                f"{step_data['cot_alignment']:<8.1f} "
                f"${step_data['margin']:<11,.0f} "
                f"${step_data['step_reward']:<11,.0f}"
            )
        
        if step > 10:
            print(f"... ({step - 10} more steps)")
    
    # Overall analysis
    print(f"\n\n{'='*80}")
    print("OVERALL ANALYSIS")
    print(f"{'='*80}")
    
    total_episodes = len(all_episodes_data)
    avg_episode_reward = np.mean([ep['total_reward'] for ep in all_episodes_data])
    std_episode_reward = np.std([ep['total_reward'] for ep in all_episodes_data])
    
    all_margins = []
    for ep in all_episodes_data:
        all_margins.extend(ep['margins'])
    
    print(f"\n[INFO] REWARD METRICS:")
    print(f"  • Average Episode Reward: ${avg_episode_reward:,.2f}")
    print(f"  • Std Dev: ${std_episode_reward:,.2f}")
    print(f"  • Episodes with positive reward: {sum(1 for ep in all_episodes_data if ep['total_reward'] > 0)}/{total_episodes}")
    
    print(f"\n[INFO] MARGIN ANALYSIS:")
    print(f"  • Average Step Margin: ${np.mean(all_margins):,.2f}")
    print(f"  • Median Step Margin: ${np.median(all_margins):,.2f}")
    print(f"  • Min Step Margin: ${np.min(all_margins):,.2f}")
    print(f"  • Max Step Margin: ${np.max(all_margins):,.2f}")
    print(f"  • % Steps with positive margin: {100*np.sum(np.array(all_margins) > 0)/len(all_margins):.1f}%")
    
    print(f"\n[INFO] PRICE SENSITIVITY CHECK:")
    for ep in all_episodes_data:
        regimes = {}
        for step in ep['steps']:
            regime = step['regime']
            regimes[regime] = regimes.get(regime, 0) + 1
        print(f"  Episode {ep['episode']}: {regimes}")
    
    print(f"\n[INFO] COT ALIGNMENT:")
    cot_alignments = []
    for ep in all_episodes_data:
        for step in ep['steps']:
            cot_alignments.append(step['cot_alignment'])
    
    print(f"  • Average distance from target COT: {np.mean(cot_alignments):.1f}C")
    print(f"  • Median distance from target COT: {np.median(cot_alignments):.1f}C")
    print(f"  • Steps within +/-5C of target: {100*np.sum(np.array(cot_alignments) <= 5)/len(cot_alignments):.1f}%")
    print(f"  • Steps within +/-10C of target: {100*np.sum(np.array(cot_alignments) <= 10)/len(cot_alignments):.1f}%")
    
    print(f"\n{'='*80}")
    print("[SUCCESS] EVALUATION COMPLETE")
    print(f"{'='*80}\n")


if __name__ == "__main__":
    evaluate_model_detailed(num_episodes=5)
