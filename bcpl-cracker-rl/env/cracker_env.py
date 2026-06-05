import numpy as np
import gymnasium as gym
from gymnasium import spaces


class OrnsteinUhlenbeckProcess:
    """Ornstein-Uhlenbeck process for mean-reverting prices."""
    
    def __init__(self, mean, volatility, mean_reversion_speed=0.1, initial_value=None):
        self.mean = mean
        self.volatility = volatility
        self.mean_reversion_speed = mean_reversion_speed
        self.current_value = initial_value if initial_value is not None else mean
    
    def step(self):
        """Update price using OU process."""
        dt = 1.0
        dX = self.mean_reversion_speed * (self.mean - self.current_value) * dt
        dX += self.volatility * np.random.normal(0, np.sqrt(dt))
        self.current_value += dX
        return self.current_value
    
    def reset(self, initial_value=None):
        self.current_value = initial_value if initial_value is not None else self.mean


class CrackerEnv(gym.Env):
    """
    OpenAI Gymnasium environment for petrochemical steam cracker optimization.
    
    State space:
    - Coil Outlet Temperature (COT): 780-860°C
    - Steam-to-Hydrocarbon ratio (SHC): 0.3-0.7
    - Coke buildup level: 0-1
    - Ethylene price: $/tonne (mean-reverting)
    - Propylene price: $/tonne (mean-reverting)
    
    Action space (6 discrete actions):
    - 0: Increase COT (+15°C)
    - 1: Decrease COT (-15°C)
    - 2: Increase SHC (+0.05)
    - 3: Decrease SHC (-0.05)
    - 4: Set COT to 800°C (propylene mode)
    - 5: Set COT to 850°C (ethylene mode)
    """
    
    metadata = {"render_modes": []}
    
    def __init__(self, max_steps=500):
        super().__init__()
        
        # Physical parameters
        self.COT_min, self.COT_max = 780, 860
        self.SHC_min, self.SHC_max = 0.3, 0.7
        self.coke_min, self.coke_max = 0.0, 1.0
        
        # State space: [COT, SHC, coke, eth_price, prop_price, price_regime]
        # price_regime = (prop_price - eth_price) / (prop_price + eth_price), ranges -1 to +1
        self.observation_space = spaces.Box(
            low=np.array([self.COT_min, self.SHC_min, self.coke_min, 500, 400, -1.0], dtype=np.float32),
            high=np.array([self.COT_max, self.SHC_max, self.coke_max, 1500, 1200, 1.0], dtype=np.float32),
            dtype=np.float32
        )
        
        # Action space: 6 discrete actions (includes direct COT setpoints)
        self.action_space = spaces.Discrete(6)
        
        # Episode parameters
        self.max_steps = max_steps
        self.current_step = 0
        
        # State variables
        self.COT = None
        self.SHC = None
        self.coke = None
        self.eth_price_process = None
        self.prop_price_process = None
        self.cumulative_reward = 0
        
        # Economic parameters
        self.feedstock_cost_per_unit = 200  # $/tonne naphtha
        self.energy_cost_per_step = 50  # $/step
        self.decoking_penalty = -5000  # Large negative reward
        
        # Price sensitivity parameters
        self.eth_price_mean = 1000
        self.prop_price_mean = 800
        self.price_history_eth = []
        self.price_history_prop = []
        
        # Tracking for diagnostics
        self.episode_data = {
            'COT_history': [],
            'SHC_history': [],
            'coke_history': [],
            'eth_yield_history': [],
            'prop_yield_history': [],
            'eth_price_history': [],
            'prop_price_history': [],
            'reward_history': [],
            'price_regime_history': []
        }
    
    def reset(self, seed=None, options=None):
        """Reset environment to initial state."""
        super().reset(seed=seed)
        
        # Initialize state variables
        self.COT = np.random.uniform(810, 840)  # Start near middle
        self.SHC = np.random.uniform(0.4, 0.6)
        self.coke = np.random.uniform(0.0, 0.2)  # Start low
        
        # Initialize price processes
        self.eth_price_process = OrnsteinUhlenbeckProcess(
            mean=1000, volatility=100, mean_reversion_speed=0.05, initial_value=1000
        )
        self.prop_price_process = OrnsteinUhlenbeckProcess(
            mean=800, volatility=80, mean_reversion_speed=0.05, initial_value=800
        )
        
        self.current_step = 0
        self.cumulative_reward = 0
        self.price_history_eth = []
        self.price_history_prop = []
        self.episode_data = {
            'COT_history': [self.COT],
            'SHC_history': [self.SHC],
            'coke_history': [self.coke],
            'eth_yield_history': [],
            'prop_yield_history': [],
            'eth_price_history': [self.eth_price_process.current_value],
            'prop_price_history': [self.prop_price_process.current_value],
            'reward_history': [],
            'price_regime_history': []
        }
        
        return self._get_observation(), {}
    
    def _get_observation(self):
        """Return current observation."""
        eth_price = self.eth_price_process.current_value
        prop_price = self.prop_price_process.current_value
        # price_regime: positive when propylene valuable (high prop_price), negative when ethylene valuable
        price_regime = (prop_price - eth_price) / (prop_price + eth_price + 1e-6)
        return np.array([
            self.COT,
            self.SHC,
            self.coke,
            eth_price,
            prop_price,
            price_regime
        ], dtype=np.float32)
    
    def _calculate_yields(self):
        """
        Calculate ethylene and propylene yields using simplified Arrhenius equations.
        Higher COT increases ethylene but increases coke buildup.
        Lower COT favors propylene production (milder cracking).
        SHC affects conversion efficiency.
        
        Yield tradeoff (at SHC=0.5):
          COT=850 (cot_norm=0.875): eth~0.56, prop~0.10 → ethylene-dominant
          COT=800 (cot_norm=0.25):  eth~0.37, prop~0.25 → propylene-competitive
        """
        # Normalized COT (0-1)
        cot_norm = (self.COT - self.COT_min) / (self.COT_max - self.COT_min)
        
        # Ethylene yield increases with COT (Arrhenius-like)
        eth_yield = 0.25 + 0.35 * cot_norm + 0.05 * self.SHC
        eth_yield = np.clip(eth_yield, 0.15, 0.55)  # Physically realistic bounds
        
        # Propylene yield decreases strongly with COT (milder cracking preserves C3)
        # Slope of 0.25 creates near-parity tradeoff with ethylene's 0.35 slope
        prop_yield = 0.28 - 0.25 * cot_norm + 0.08 * self.SHC
        prop_yield = np.clip(prop_yield, 0.05, 0.30)
        
        # Coke formation rate increases exponentially with COT
        coke_formation_rate = 0.001 + 0.003 * cot_norm ** 2
        
        return eth_yield, prop_yield, coke_formation_rate
    
    def step(self, action):
        """Execute one step of the environment."""
        self.current_step += 1
        
        # Apply action to modify setpoints
        if action == 0:  # Increase COT by 15°C
            self.COT = np.clip(self.COT + 15, self.COT_min, self.COT_max)
        elif action == 1:  # Decrease COT by 15°C
            self.COT = np.clip(self.COT - 15, self.COT_min, self.COT_max)
        elif action == 2:  # Increase SHC
            self.SHC = np.clip(self.SHC + 0.05, self.SHC_min, self.SHC_max)
        elif action == 3:  # Decrease SHC
            self.SHC = np.clip(self.SHC - 0.05, self.SHC_min, self.SHC_max)
        elif action == 4:  # Set COT to 800°C (propylene mode)
            self.COT = 800.0
        elif action == 5:  # Set COT to 850°C (ethylene mode)
            self.COT = 850.0
        
        # Calculate production yields
        eth_yield, prop_yield, coke_formation_rate = self._calculate_yields()
        
        # Update coke buildup
        self.coke += coke_formation_rate
        self.coke = np.clip(self.coke, self.coke_min, 1.0)
        
        # Update prices (mean-reverting process)
        eth_price = self.eth_price_process.step()
        prop_price = self.prop_price_process.step()
        
        # Assume feedstock unit = 1 tonne per step
        feedstock_consumption = 1.0
        
        # Calculate revenues (normalized to per-step basis)
        ethylene_revenue = eth_yield * feedstock_consumption * eth_price
        propylene_revenue = prop_yield * feedstock_consumption * prop_price
        feedstock_cost = feedstock_consumption * self.feedstock_cost_per_unit
        
        # Track price history for adaptive sensitivity
        self.price_history_eth.append(eth_price)
        self.price_history_prop.append(prop_price)
        
        # PURE MARGIN REWARD: Simple economic signal only
        # No price multipliers, no COT penalties - let the environment physics drive the learning
        revenue = ethylene_revenue + propylene_revenue
        reward = revenue - feedstock_cost - self.energy_cost_per_step
        
        # Penalty for high coke
        coke_penalty = 0
        if self.coke > 0.85:
            # Decoking event: forced shutdown
            coke_penalty = self.decoking_penalty
            self.coke = 0.1  # After decoking, coke level drops
            reward += coke_penalty
        
        self.cumulative_reward += reward
        
        # Calculate price regime for observation
        price_regime = (prop_price - eth_price) / (prop_price + eth_price + 1e-6)
        
        # Record episode data
        self.episode_data['COT_history'].append(self.COT)
        self.episode_data['SHC_history'].append(self.SHC)
        self.episode_data['coke_history'].append(self.coke)
        self.episode_data['eth_yield_history'].append(eth_yield)
        self.episode_data['prop_yield_history'].append(prop_yield)
        self.episode_data['eth_price_history'].append(eth_price)
        self.episode_data['prop_price_history'].append(prop_price)
        self.episode_data['reward_history'].append(reward)
        self.episode_data['price_regime_history'].append(price_regime)
        
        # Check if episode is done
        done = self.current_step >= self.max_steps
        
        return self._get_observation(), reward, done, False, {
            'coke_penalty': coke_penalty,
            'eth_yield': eth_yield,
            'prop_yield': prop_yield,
            'ethylene_revenue': ethylene_revenue,
            'propylene_revenue': propylene_revenue,
            'cumulative_reward': self.cumulative_reward
        }
    
    def render(self):
        """Render environment (not implemented)."""
        pass
