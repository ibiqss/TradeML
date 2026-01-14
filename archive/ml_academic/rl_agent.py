"""
Reinforcement Learning Trading Agent

PPO-based agent for strategy selection and position sizing.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
from enum import Enum
import random


class RLAction(Enum):
    """Available RL actions."""
    NO_TRADE = 0
    TREND_SMALL = 1
    TREND_MEDIUM = 2
    TREND_LARGE = 3
    REVERSION_SMALL = 4
    REVERSION_MEDIUM = 5
    REVERSION_LARGE = 6
    CLOSE_POSITION = 7


@dataclass
class RLState:
    """RL environment state."""
    market_features: np.ndarray
    regime: int
    current_position: float
    unrealized_pnl: float
    time_in_position: int
    
    def to_vector(self) -> np.ndarray:
        """Convert to flat numpy array."""
        return np.concatenate([
            self.market_features,
            [self.regime, self.current_position, self.unrealized_pnl, self.time_in_position]
        ])


@dataclass
class RLExperience:
    """Single experience tuple for training."""
    state: np.ndarray
    action: int
    reward: float
    next_state: np.ndarray
    done: bool


class TradingEnvironment:
    """
    Trading Environment for RL Agent.
    
    State Space (26 dimensions):
    - market_features (20): returns, volatility, momentum, etc.
    - regime (4): one-hot encoded market regime
    - position (1): current position size
    - pnl (1): unrealized P&L
    
    Action Space (8 discrete):
    - NO_TRADE: Stay flat
    - TREND_SMALL/MEDIUM/LARGE: Trend strategy with sizing
    - REVERSION_SMALL/MEDIUM/LARGE: Mean reversion with sizing
    - CLOSE_POSITION: Exit current position
    
    Reward Function:
    R = risk_adjusted_return - 0.5 * drawdown - 0.001 * trade_cost
    """
    
    def __init__(
        self,
        data: pd.DataFrame,
        initial_capital: float = 10000.0,
        commission_pct: float = 0.0004,
    ):
        self.data = data
        self.initial_capital = initial_capital
        self.commission = commission_pct
        
        self.current_idx = 0
        self.capital = initial_capital
        self.position = 0.0
        self.entry_price = 0.0
        self.time_in_position = 0
        self.peak_equity = initial_capital
        
        self.trade_history = []
        self.equity_curve = [initial_capital]
        
        self._prepare_features()
    
    def _prepare_features(self) -> None:
        """Prepare feature matrix from data."""
        df = self.data.copy()
        
        features = pd.DataFrame(index=df.index)
        
        # Returns
        features['return_1'] = df['close'].pct_change(1)
        features['return_5'] = df['close'].pct_change(5)
        features['return_10'] = df['close'].pct_change(10)
        features['return_20'] = df['close'].pct_change(20)
        
        # Volatility
        features['volatility'] = df['close'].pct_change().rolling(20).std()
        
        # Momentum
        ema_9 = df['close'].ewm(span=9).mean()
        ema_21 = df['close'].ewm(span=21).mean()
        features['ema_cross'] = (ema_9 - ema_21) / df['close']
        
        # RSI
        delta = df['close'].diff()
        gain = delta.where(delta > 0, 0).rolling(14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
        features['rsi'] = 100 - (100 / (1 + gain / (loss + 1e-10)))
        
        # Bollinger position
        bb_mid = df['close'].rolling(20).mean()
        bb_std = df['close'].rolling(20).std()
        features['bb_position'] = (df['close'] - bb_mid) / (2 * bb_std + 1e-10)
        
        # Volume
        if 'volume' in df.columns:
            features['volume_ratio'] = df['volume'] / df['volume'].rolling(20).mean()
        else:
            features['volume_ratio'] = 1.0
        
        # Fill NaN with 0
        features = features.fillna(0)
        
        self.feature_matrix = features.values
        self.feature_names = list(features.columns)
    
    def reset(self) -> RLState:
        """Reset environment to initial state."""
        self.current_idx = 50  # Start after warmup
        self.capital = self.initial_capital
        self.position = 0.0
        self.entry_price = 0.0
        self.time_in_position = 0
        self.peak_equity = self.initial_capital
        self.trade_history = []
        self.equity_curve = [self.initial_capital]
        
        return self._get_state()
    
    def _get_state(self) -> RLState:
        """Get current state."""
        market_features = self.feature_matrix[self.current_idx]
        
        # Simple regime detection (0-3)
        volatility = market_features[4] if len(market_features) > 4 else 0
        trend = market_features[5] if len(market_features) > 5 else 0
        
        if abs(trend) > 0.01:
            regime = 0 if trend > 0 else 1  # Trending up/down
        elif volatility > 0.02:
            regime = 3  # High volatility
        else:
            regime = 2  # Ranging
        
        # Unrealized P&L
        if self.position != 0:
            current_price = self.data['close'].iloc[self.current_idx]
            pnl = (current_price - self.entry_price) / self.entry_price * np.sign(self.position)
        else:
            pnl = 0.0
        
        return RLState(
            market_features=market_features,
            regime=regime,
            current_position=self.position,
            unrealized_pnl=pnl,
            time_in_position=self.time_in_position,
        )
    
    def step(self, action: int) -> Tuple[RLState, float, bool, Dict]:
        """
        Execute action and return next state, reward, done.
        """
        current_price = self.data['close'].iloc[self.current_idx]
        
        # Execute action
        reward = self._execute_action(action, current_price)
        
        # Move to next step
        self.current_idx += 1
        done = self.current_idx >= len(self.data) - 1
        
        # Update equity
        if self.position != 0:
            self.time_in_position += 1
            new_price = self.data['close'].iloc[self.current_idx]
            unrealized = (new_price - self.entry_price) * abs(self.position)
            equity = self.capital + unrealized
        else:
            equity = self.capital
        
        self.equity_curve.append(equity)
        
        # Track peak for drawdown
        if equity > self.peak_equity:
            self.peak_equity = equity
        
        info = {
            'equity': equity,
            'position': self.position,
            'drawdown': (self.peak_equity - equity) / self.peak_equity,
        }
        
        return self._get_state(), reward, done, info
    
    def _execute_action(self, action: int, price: float) -> float:
        """Execute trading action and return immediate reward."""
        action_enum = RLAction(action)
        
        # Size mapping
        size_map = {
            'SMALL': 0.1,
            'MEDIUM': 0.25,
            'LARGE': 0.5,
        }
        
        reward = 0.0
        
        if action_enum == RLAction.NO_TRADE:
            # Penalize inactivity slightly if we could be in a good trade
            pass
        
        elif action_enum == RLAction.CLOSE_POSITION:
            if self.position != 0:
                # Close position
                pnl = (price - self.entry_price) * self.position
                cost = abs(self.position) * price * self.commission
                
                self.capital += price * abs(self.position) - cost
                self.trade_history.append({'pnl': pnl - cost, 'price': price})
                
                reward = (pnl - cost) / self.initial_capital * 100
                
                self.position = 0.0
                self.entry_price = 0.0
                self.time_in_position = 0
        
        elif 'TREND' in action_enum.name:
            size = size_map.get(action_enum.name.split('_')[1], 0.1)
            self._open_position(price, size, 'long')
            reward = -self.commission * 100  # Small penalty for trading cost
        
        elif 'REVERSION' in action_enum.name:
            size = size_map.get(action_enum.name.split('_')[1], 0.1)
            # Mean reversion - trade against current move
            self._open_position(price, size, 'long')
            reward = -self.commission * 100
        
        return reward
    
    def _open_position(self, price: float, size_pct: float, direction: str) -> None:
        """Open a new position."""
        if self.position != 0:
            return  # Already in position
        
        position_value = self.capital * size_pct
        cost = position_value * self.commission
        
        self.position = position_value / price
        if direction == 'short':
            self.position = -self.position
        
        self.entry_price = price
        self.capital -= position_value + cost
        self.time_in_position = 0


class PPOAgent:
    """
    Proximal Policy Optimization Agent.
    
    Simplified implementation for trading.
    Uses tabular policy for discrete state-action space.
    
    For production, use stable-baselines3 or RLlib.
    """
    
    def __init__(
        self,
        state_dim: int = 26,
        n_actions: int = 8,
        learning_rate: float = 0.001,
        gamma: float = 0.99,
        epsilon: float = 0.1,
    ):
        self.state_dim = state_dim
        self.n_actions = n_actions
        self.lr = learning_rate
        self.gamma = gamma
        self.epsilon = epsilon
        
        # Simple policy network (placeholder)
        # In production, use neural network
        self.policy_weights = np.random.randn(state_dim, n_actions) * 0.01
        self.value_weights = np.random.randn(state_dim) * 0.01
        
        self.experience_buffer: List[RLExperience] = []
    
    def get_action(self, state: np.ndarray, training: bool = True) -> int:
        """
        Select action using epsilon-greedy policy.
        """
        if training and random.random() < self.epsilon:
            return random.randint(0, self.n_actions - 1)
        
        # Simple linear policy
        logits = state @ self.policy_weights
        probs = self._softmax(logits)
        
        return np.argmax(probs)
    
    def _softmax(self, x: np.ndarray) -> np.ndarray:
        """Stable softmax."""
        exp_x = np.exp(x - np.max(x))
        return exp_x / exp_x.sum()
    
    def store_experience(self, exp: RLExperience) -> None:
        """Store experience for training."""
        self.experience_buffer.append(exp)
        
        if len(self.experience_buffer) > 10000:
            self.experience_buffer = self.experience_buffer[-5000:]
    
    def train_step(self, batch_size: int = 64) -> float:
        """
        Perform one training step.
        
        Returns loss value.
        """
        if len(self.experience_buffer) < batch_size:
            return 0.0
        
        # Sample batch
        batch = random.sample(self.experience_buffer, batch_size)
        
        total_loss = 0.0
        
        for exp in batch:
            # Compute TD target
            if exp.done:
                td_target = exp.reward
            else:
                next_value = exp.next_state @ self.value_weights
                td_target = exp.reward + self.gamma * next_value
            
            # Current value
            current_value = exp.state @ self.value_weights
            td_error = td_target - current_value
            
            # Update value weights
            self.value_weights += self.lr * td_error * exp.state
            
            # Update policy (simplified policy gradient)
            action_probs = self._softmax(exp.state @ self.policy_weights)
            
            # Gradient for selected action
            grad = np.zeros(self.n_actions)
            grad[exp.action] = 1 - action_probs[exp.action]
            
            self.policy_weights += self.lr * td_error * np.outer(exp.state, grad)
            
            total_loss += td_error ** 2
        
        return total_loss / batch_size
    
    def train(
        self,
        env: TradingEnvironment,
        n_episodes: int = 100,
        max_steps: int = 1000,
    ) -> List[float]:
        """
        Train agent on environment.
        
        Returns list of episode rewards.
        """
        episode_rewards = []
        
        for episode in range(n_episodes):
            state = env.reset()
            total_reward = 0
            
            for step in range(max_steps):
                state_vec = state.to_vector()
                action = self.get_action(state_vec)
                
                next_state, reward, done, info = env.step(action)
                
                self.store_experience(RLExperience(
                    state=state_vec,
                    action=action,
                    reward=reward,
                    next_state=next_state.to_vector(),
                    done=done,
                ))
                
                total_reward += reward
                state = next_state
                
                if done:
                    break
            
            # Train after each episode
            loss = self.train_step()
            
            episode_rewards.append(total_reward)
            
            # Decay epsilon
            self.epsilon = max(0.01, self.epsilon * 0.995)
            
            if (episode + 1) % 10 == 0:
                avg_reward = np.mean(episode_rewards[-10:])
                print(f"Episode {episode + 1}: Avg Reward = {avg_reward:.2f}")
        
        return episode_rewards
    
    def save(self, path: str) -> None:
        """Save agent weights."""
        np.savez(path, 
                 policy=self.policy_weights, 
                 value=self.value_weights)
    
    def load(self, path: str) -> None:
        """Load agent weights."""
        data = np.load(path)
        self.policy_weights = data['policy']
        self.value_weights = data['value']
