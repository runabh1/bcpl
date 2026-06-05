import os
import sys
import numpy as np

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from env.cracker_env import CrackerEnv


class RuleBasedController:
    """
    Rule-based controller for steam cracker optimization.
    
    Strategy:
    - If ethylene price > propylene price: increase COT to maximize ethylene yield
    - If propylene price > ethylene price: keep COT low to maximize propylene yield
    - Adjust SHC to avoid excessive coke buildup
    """
    
    def __init__(self):
        self.cot_high = 850
        self.cot_low = 800
        self.cot_medium = 825
        self.shc_normal = 0.5
    
    def compute_action(self, observation):
        """
        Compute action based on current observation.
        
        observation: [COT, SHC, coke, eth_price, prop_price, price_regime]
        """
        cot, shc, coke, eth_price, prop_price, price_regime = observation
        
        # Decide target COT based on price regime
        if price_regime > 0.0:
            target_cot = 800
        else:
            target_cot = 850
            
        # If coke is too high, force low COT to mitigate coking
        if coke > 0.8:
            target_cot = 800
            
        # Select action to move toward target
        if target_cot == 800:
            if cot > 800:
                action = 4  # Set COT to 800
            else:
                action = 4  # Stay/set to 800
        else: # target_cot == 850
            if cot < 850:
                action = 5  # Set COT to 850
            else:
                action = 5  # Stay/set to 850
                
        # If SHC is low, occasionally increase it to help mitigate coke
        if coke > 0.5 and shc < 0.6:
            action = 2  # Increase SHC
            
        return action


def run_rule_based_episodes(num_episodes=100):
    """
    Run the rule-based controller for multiple episodes.
    
    Args:
        num_episodes: Number of episodes to run
    
    Returns:
        rewards: List of cumulative rewards per episode
    """
    print("=" * 70)
    print("Running Rule-Based Controller for Steam Cracker")
    print("=" * 70)
    
    env = CrackerEnv(max_steps=200)
    controller = RuleBasedController()
    
    rewards = []
    
    for episode in range(num_episodes):
        obs, _ = env.reset()
        episode_reward = 0
        done = False
        
        while not done:
            action = controller.compute_action(obs)
            obs, reward, done, truncated, info = env.step(action)
            episode_reward += reward
        
        rewards.append(episode_reward)
        
        if (episode + 1) % 10 == 0:
            print(f"Episode {episode + 1:3d}: Reward = {episode_reward:8.2f} | "
                  f"Avg (last 10) = {np.mean(rewards[-10:]):8.2f}")
    
    print("\n" + "=" * 70)
    print("Rule-Based Controller Results")
    print("=" * 70)
    print(f"Mean Reward:      {np.mean(rewards):8.2f}")
    print(f"Std Reward:       {np.std(rewards):8.2f}")
    print(f"Min Reward:       {min(rewards):8.2f}")
    print(f"Max Reward:       {max(rewards):8.2f}")
    print(f"Total Episodes:   {num_episodes}")
    print("=" * 70)
    
    env.close()
    
    return rewards


if __name__ == "__main__":
    rewards = run_rule_based_episodes(num_episodes=100)
    print(f"\nAll rewards saved for comparison with PPO agent.")
