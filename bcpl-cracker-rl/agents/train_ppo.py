import os
import sys
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.callbacks import EvalCallback

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from env.cracker_env import CrackerEnv


def train_ppo(total_timesteps=500000, eval_episodes=10):
    """
    Train a PPO agent on the CrackerEnv.
    
    Args:
        total_timesteps: Total timesteps for training
        eval_episodes: Number of episodes for evaluation
    """
    print("=" * 70)
    print("Training PPO Agent for BCPL Steam Cracker Optimization")
    print("=" * 70)
    
    # Create environment
    env = make_vec_env(CrackerEnv, n_envs=4, seed=42)
    
    # Create evaluation environment
    eval_env = CrackerEnv()
    
    # Create eval callback
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path="./models/",
        log_path="./logs/",
        eval_freq=25000,
        n_eval_episodes=5,
        deterministic=True,
        render=False
    )
    
    # Create PPO agent
    model = PPO(
        'MlpPolicy',
        env,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.05,  # Entropy bonus to force exploration (prevents collapsing to single policy)
        verbose=1,
        tensorboard_log="./logs/ppo_cracker"
    )
    
    print(f"Training for {total_timesteps:,} timesteps...")
    model.learn(
        total_timesteps=total_timesteps,
        callback=eval_callback,
        progress_bar=True
    )
    
    # Save the trained model
    model_path = "./models/ppo_cracker_agent"
    model.save(model_path)
    print(f"\nModel saved to {model_path}")
    
    # Run evaluation episodes
    print("\n" + "=" * 70)
    print(f"Running {eval_episodes} Evaluation Episodes")
    print("=" * 70)
    
    rewards = []
    
    for episode in range(eval_episodes):
        obs, _ = eval_env.reset()
        episode_reward = 0
        done = False
        
        while not done:
            action, _states = model.predict(obs, deterministic=True)
            obs, reward, done, truncated, info = eval_env.step(action)
            episode_reward += reward
        
        rewards.append(episode_reward)
        print(f"Episode {episode + 1:2d}: Reward = {episode_reward:8.2f}")
    
    mean_reward = np.mean(rewards)
    std_reward = np.std(rewards)
    
    print("\n" + "=" * 70)
    print("Evaluation Results (Deterministic)")
    print("=" * 70)
    print(f"Mean Reward: {mean_reward:8.2f}")
    print(f"Std Reward:  {std_reward:8.2f}")
    print(f"Min Reward:  {min(rewards):8.2f}")
    print(f"Max Reward:  {max(rewards):8.2f}")
    print("=" * 70)
    
    env.close()
    eval_env.close()
    
    return model, mean_reward, std_reward


if __name__ == "__main__":
    # Create necessary directories
    os.makedirs("./models", exist_ok=True)
    os.makedirs("./logs", exist_ok=True)
    
    # Train the model
    model, mean_reward, std_reward = train_ppo(total_timesteps=500000, eval_episodes=10)
    
    print("\nTraining complete!")
