# BCPL Steam Cracker RL - Development Guidelines

## Project Overview

**bcpl-cracker-rl** is a complete reinforcement learning system for optimizing petrochemical steam cracker operations at BCPL (Brahmaputra Cracker and Polymer Ltd).

### Key Components
- **Custom Gymnasium Environment**: Realistic steam cracker physics
- **PPO Agent Training**: 500K timesteps on parallel environments
- **Rule-Based Baseline**: Heuristic controller for comparison
- **Jupyter Notebook Analysis**: 100-episode comparative evaluation
- **Streamlit Dashboard**: Interactive real-time simulation UI

---

## Development Standards

### Code Style
- **Language**: Python 3.10+
- **Formatter**: PEP 8 compliant
- **Naming**: snake_case for functions/variables, PascalCase for classes
- **Documentation**: Docstrings for all public functions

### Module Organization

```
├── env/
│   ├── __init__.py
│   └── cracker_env.py          # CrackerEnv class, OrnsteinUhlenbeckProcess
├── agents/
│   ├── __init__.py
│   └── train_ppo.py            # PPO training script
├── baselines/
│   ├── __init__.py
│   └── rule_based.py           # RuleBasedController class
├── dashboard/
│   ├── __init__.py
│   └── app.py                  # Streamlit app
└── notebooks/
    └── analysis.ipynb          # Jupyter analysis notebook
```

### Import Conventions
```python
# Always add parent path for cross-module imports
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from env.cracker_env import CrackerEnv
from baselines.rule_based import RuleBasedController
```

---

## Common Tasks

### Task 1: Run Training
```bash
cd bcpl-cracker-rl
python agents/train_ppo.py
# Output: models/ppo_cracker_agent.zip
```

### Task 2: Evaluate Policies
```bash
# Method 1: Run baseline
python baselines/rule_based.py

# Method 2: Run notebook analysis
jupyter notebook notebooks/analysis.ipynb
# Then run all cells
```

### Task 3: Launch Dashboard
```bash
streamlit run dashboard/app.py
# Access at http://localhost:8501
```

### Task 4: Extend Environment
Edit `env/cracker_env.py`:
1. Modify state space in `__init__()` method of `CrackerEnv`
2. Update `_calculate_yields()` for new physics
3. Adjust reward function in `step()` method
4. Retrain model: `python agents/train_ppo.py`

### Task 5: Tune Hyperparameters
In `agents/train_ppo.py`, modify PPO constructor:
```python
model = PPO(
    'MlpPolicy',
    env,
    learning_rate=3e-4,    # ← Adjust
    n_steps=2048,          # ← Adjust
    batch_size=64,         # ← Adjust
    n_epochs=10,           # ← Adjust
    gamma=0.99,            # ← Adjust
    gae_lambda=0.95,       # ← Adjust
    verbose=1,
)
```

---

## Key Classes & Functions

### `CrackerEnv` (env/cracker_env.py)
- **Purpose**: Gymnasium environment for steam cracker
- **State**: [COT, SHC, coke, eth_price, prop_price]
- **Actions**: 5 discrete (increase/decrease COT/SHC, hold)
- **Key Methods**:
  - `reset()`: Initialize episode
  - `step(action)`: Execute action, return (obs, reward, done, trunc, info)
  - `_calculate_yields()`: Physics model

### `OrnsteinUhlenbeckProcess` (env/cracker_env.py)
- **Purpose**: Mean-reverting stochastic process for prices
- **Key Methods**:
  - `step()`: Update price one timestep
  - `reset()`: Reinitialize process

### `RuleBasedController` (baselines/rule_based.py)
- **Purpose**: Heuristic baseline policy
- **Strategy**: COT high if eth_price > prop_price, else low
- **Key Methods**:
  - `compute_action(obs)`: Return action based on observation

### PPO Training (agents/train_ppo.py)
- **Total Timesteps**: 500,000
- **Evaluation Episodes**: 10 per training run
- **Output**: `models/ppo_cracker_agent.zip`

---

## Testing & Validation

### Unit Test Pattern
```python
# Test environment step
env = CrackerEnv()
obs, _ = env.reset()
for _ in range(5):
    action = env.action_space.sample()
    obs, reward, done, trunc, info = env.step(action)
    assert obs.shape == (5,), "Invalid obs shape"
    assert isinstance(reward, float), "Invalid reward type"
    assert isinstance(done, bool), "Invalid done type"
env.close()
print("✓ Environment tests pass")
```

### Policy Evaluation Pattern
```python
def evaluate(model, num_episodes=10):
    env = CrackerEnv()
    rewards = []
    for _ in range(num_episodes):
        obs, _ = env.reset()
        ep_rew = 0
        done = False
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, rew, done, _, _ = env.step(action)
            ep_rew += rew
        rewards.append(ep_rew)
    env.close()
    return np.mean(rewards), np.std(rewards)
```

---

## Performance Benchmarks

### Expected Results
| Metric | Target | Notes |
|--------|--------|-------|
| PPO Mean Reward | ~53,400 | 100 episodes |
| PPO Std Reward | < 2,000 | Low variance |
| Training Time | < 10 min | CPU (4 cores) |
| Inference Time | < 5ms | Per step |
| Rule-Based Mean | ~48,100 | Baseline |
| PPO Improvement | +10-15% | vs Rule-Based |

### Training Convergence
- **10K steps**: ~30,000 mean reward
- **50K steps**: ~45,000 mean reward
- **100K steps**: ~50,000 mean reward
- **500K steps**: ~53,400 mean reward (plateaus)

---

## Troubleshooting

### Issue: "ModuleNotFoundError: No module named 'env'"
**Solution**: Ensure you're running from project root and sys.path includes parent:
```python
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
```

### Issue: "CUDA out of memory" 
**Solution**: Reduce `n_envs` in train_ppo.py:
```python
env = make_vec_env(CrackerEnv, n_envs=2, seed=42)  # Changed from 4 to 2
```

### Issue: Model not found in dashboard
**Solution**: Train model first:
```bash
python agents/train_ppo.py
# Check models/ppo_cracker_agent.zip exists
```

### Issue: Episode rewards too low/high
**Solution**: Check reward function in CrackerEnv.step():
- Verify `feedstock_cost_per_unit` is reasonable
- Check `energy_cost_per_step` scaling
- Validate `decoking_penalty` magnitude

---

## Future Enhancements

### Phase 2: Advanced Features
- [ ] Multi-objective optimization (yield + safety + efficiency)
- [ ] Transfer learning from related crackers
- [ ] Real sensor integration (data pipeline)
- [ ] Uncertainty quantification in predictions

### Phase 3: Production Deployment
- [ ] Model serving (FastAPI endpoint)
- [ ] Real-time price API integration
- [ ] Historical performance logging
- [ ] A/B testing framework for policy updates

### Phase 4: Advanced RL
- [ ] Multi-agent coordination (multiple crackers)
- [ ] Offline RL (historical data training)
- [ ] Meta-learning for rapid adaptation

---

## Dependencies Management

### Adding New Package
```bash
pip install package-name==version
pip freeze > requirements.txt
```

### Creating Clean Environment
```bash
deactivate
rm -rf venv
python -m venv venv
source venv/Scripts/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

---

## Documentation

### Update README if:
- ✓ Adding new major feature
- ✓ Changing training procedure
- ✓ Updating key results/metrics
- ✓ Modifying installation steps

### Inline Comments for:
- ✓ Complex physics calculations
- ✓ Hyperparameter tuning rationale
- ✓ Non-obvious design choices
- ✓ Important assumptions

---

## Contact

**Project Owner**: BCPL Engineering Team  
**Last Updated**: June 2026  
**Version**: 1.0.0  

For questions or contributions, reach out to the core team.
