import os
import logging
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import gymnasium as gym
from gymnasium import spaces
from stable_baselines3 import PPO
from model.reward_shaping import PotentialFunctionManager, ShapedRewardCalculator
from model.sparsemax import Sparsemax, sparsemax_numpy

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# --- Gym Environments ---

class HighLevelPortfolioEnv(gym.Env):
    """
    High-level environment to allocate capital weights to 5 sectors.
    Uses potential-based reward shaping.
    """
    metadata = {"render_modes": ["human"]}

    def __init__(self, price_data, sentiment_data, regime_data, indicators_data=None, steps_per_episode=252,
                 include_momentum=True, include_relative_strength=True, include_volatility=True, 
                 include_breadth=True, include_llm_outlook=True, lambda_turnover=0.001):
        super().__init__()
        self.price_data = price_data
        self.sentiment_data = sentiment_data
        self.regime_data = regime_data
        self.indicators_data = indicators_data
        self.steps_per_episode = min(steps_per_episode, len(price_data) - 2)
        
        self.num_sectors = 5
        self.current_step = 0
        
        self.include_momentum = include_momentum
        self.include_relative_strength = include_relative_strength
        self.include_volatility = include_volatility
        self.include_breadth = include_breadth
        self.include_llm_outlook = include_llm_outlook
        
        self.action_space = spaces.Box(low=0.0, high=1.0, shape=(self.num_sectors,), dtype=np.float32)
        
        # Calculate dynamic observation dimension
        # Base: 5 prices + 5 sents + 2 global_regime + 5 weights = 17 features (v9.4: khôi phục mỏ neo vĩ mô toàn cục)
        obs_dim = self.num_sectors * 3 + 2
        if self.include_momentum:
            obs_dim += self.num_sectors
        if self.include_relative_strength:
            obs_dim += self.num_sectors
        if self.include_volatility:
            obs_dim += self.num_sectors
        if self.include_breadth:
            obs_dim += self.num_sectors
        if self.include_llm_outlook:
            obs_dim += self.num_sectors * 2 # 5 scores + 5 confidences (MCC)
            
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32)
        
        self.weights = np.ones(self.num_sectors, dtype=np.float32) / self.num_sectors
        self.portfolio_value = 1.0
        self.peak_portfolio_value = 1.0
        
        self.pm = PotentialFunctionManager(gamma=0.99)
        self.src = ShapedRewardCalculator(self.pm, lambda_turnover=lambda_turnover)

    def _get_obs(self):
        prices = self.price_data.iloc[self.current_step].values.astype(np.float32)
        sents = self.sentiment_data.iloc[self.current_step].values.astype(np.float32)
        
        # Load global regime info (v9.4: khôi phục mỏ neo vĩ mô toàn cục)
        regime_row = self.regime_data.iloc[self.current_step]
        regime_val = 0.0
        if regime_row['regime'] == 'bull': regime_val = 1.0
        elif regime_row['regime'] == 'bear': regime_val = -1.0
        elif regime_row['regime'] == 'high_volatility': regime_val = -0.5
        regime_info = np.array([regime_val, float(regime_row['confidence'])], dtype=np.float32)
        
        obs_parts = [prices, sents, regime_info, self.weights]
        
        # Pull extended sector technical indicators from precomputed indicators_data
        if self.indicators_data is not None:
            ind_row = self.indicators_data.iloc[self.current_step]
            
            if self.include_momentum:
                moms = np.array([float(ind_row.get(f"{s.lower()}_mom", 0.0)) for s in ["Financials", "RealEstate", "Materials", "Consumer", "Tech"]], dtype=np.float32)
                obs_parts.append(moms)
                
            if self.include_relative_strength:
                rss = np.array([float(ind_row.get(f"{s.lower()}_rs", 0.0)) for s in ["Financials", "RealEstate", "Materials", "Consumer", "Tech"]], dtype=np.float32)
                obs_parts.append(rss)
                
            if self.include_volatility:
                vols = np.array([float(ind_row.get(f"{s.lower()}_vol", 0.0)) for s in ["Financials", "RealEstate", "Materials", "Consumer", "Tech"]], dtype=np.float32)
                obs_parts.append(vols)
                
            if self.include_breadth:
                breadths = np.array([float(ind_row.get(f"{s.lower()}_breadth", 0.0)) for s in ["Financials", "RealEstate", "Materials", "Consumer", "Tech"]], dtype=np.float32)
                obs_parts.append(breadths)
                
        else:
            # Fallbacks if indicators_data is missing
            for flag, num in [(self.include_momentum, 5), (self.include_relative_strength, 5), (self.include_volatility, 5), (self.include_breadth, 5)]:
                if flag:
                    obs_parts.append(np.zeros(num, dtype=np.float32))
                    
        # Pull LLM Sector-specific Outlook, Regime and Confidence from regime_data
        if self.include_llm_outlook:
            regime_row = self.regime_data.iloc[self.current_step]
            sector_outlook_dict = regime_row.get('sector_outlook')
            
            if isinstance(sector_outlook_dict, str):
                import json
                try:
                    sector_outlook_dict = json.loads(sector_outlook_dict.replace("'", '"'))
                except Exception:
                    sector_outlook_dict = {}
            elif not isinstance(sector_outlook_dict, dict):
                sector_outlook_dict = {}
                
            llm_scores = []
            llm_regimes = []
            llm_confs = []
            
            for s in ["Financials", "RealEstate", "Materials", "Consumer", "Tech"]:
                sec_data = sector_outlook_dict.get(s.lower(), {"regime": "sideways", "confidence": 0.50, "score": 0.0})
                if not isinstance(sec_data, dict):
                    sec_data = {"regime": "sideways", "confidence": 0.50, "score": 0.0}
                
                # Outlook score
                llm_scores.append(float(sec_data.get("score", 0.0)))
                # Confidence
                llm_confs.append(float(sec_data.get("confidence", 0.50)))
                # Regime (numerical encoding)
                r_str = sec_data.get("regime", "sideways")
                r_val = 0.0
                if r_str == 'bull': r_val = 1.0
                elif r_str == 'bear': r_val = -1.0
                elif r_str == 'high_volatility': r_val = -0.5
                llm_regimes.append(r_val)
                
            obs_parts.extend([
                np.array(llm_scores, dtype=np.float32),
                np.array(llm_confs, dtype=np.float32)
            ])
            
        obs = np.concatenate(obs_parts)
        return obs

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.current_step = 0
        self.weights = np.ones(self.num_sectors, dtype=np.float32) / self.num_sectors
        self.portfolio_value = 1.0
        self.peak_portfolio_value = 1.0
        return self._get_obs(), {}

    def step(self, action):
        action_sum = np.sum(action)
        if action_sum > 0:
            next_weights = action / action_sum
        else:
            next_weights = np.ones(self.num_sectors, dtype=np.float32) / self.num_sectors
            
        # Calculate drawdown and weights before step execution for phi_s
        prev_drawdown = (self.peak_portfolio_value - self.portfolio_value) / self.peak_portfolio_value
        prev_weights = self.weights.copy()
        
        # Simulate returns
        price_ratio = self.price_data.iloc[self.current_step + 1].values / self.price_data.iloc[self.current_step].values
        step_return = np.sum(next_weights * price_ratio)
        
        self.portfolio_value *= step_return
        self.peak_portfolio_value = max(self.peak_portfolio_value, self.portfolio_value)
        drawdown = (self.peak_portfolio_value - self.portfolio_value) / self.peak_portfolio_value
        
        # Apply transaction costs on high-level environment reward as well
        turnover = np.sum(np.abs(next_weights - prev_weights))
        tc = turnover * 0.002
        r_env = np.log(step_return) - tc
        
        # Shaped reward calculations
        regime_row = self.regime_data.iloc[self.current_step]
        avg_sentiment = np.mean(self.sentiment_data.iloc[self.current_step].values)
        
        # Load high-frequency volume-price flow indicators
        money_flow = 0.0
        volume_spike = 1.0
        if self.indicators_data is not None:
            money_flow = self.indicators_data.iloc[self.current_step].get("Money_Flow", 0.0)
            volume_spike = self.indicators_data.iloc[self.current_step].get("Volume_Spike", 1.0)
            
        phi_s = self.pm.compute_phi(avg_sentiment, regime_row['regime'], regime_row['confidence'], prev_drawdown, prev_weights, money_flow, volume_spike)
        
        next_regime_row = self.regime_data.iloc[self.current_step + 1]
        next_avg_sentiment = np.mean(self.sentiment_data.iloc[self.current_step + 1].values)
        
        next_money_flow = 0.0
        next_volume_spike = 1.0
        if self.indicators_data is not None:
            next_money_flow = self.indicators_data.iloc[self.current_step + 1].get("Money_Flow", 0.0)
            next_volume_spike = self.indicators_data.iloc[self.current_step + 1].get("Volume_Spike", 1.0)
            
        phi_s_next = self.pm.compute_phi(next_avg_sentiment, next_regime_row['regime'], next_regime_row['confidence'], drawdown, next_weights, next_money_flow, next_volume_spike)
        
        shaped_reward = self.src.get_shaped_reward(r_env, phi_s, phi_s_next, next_weights, self.weights)
        
        self.weights = next_weights
        self.current_step += 1
        
        terminated = self.current_step >= self.steps_per_episode
        truncated = False
        
        info = {
            "portfolio_value": self.portfolio_value,
            "drawdown": drawdown,
            "raw_reward": r_env
        }
        
        return self._get_obs(), float(shaped_reward), terminated, truncated, info


def cross_sectional_zscore(df):
    """
    Applies cross-sectional z-score normalization along columns for each date (row-wise).
    Ensures relative strength is scale-invariant and compared only within the sector.
    """
    row_mean = df.mean(axis=1)
    row_std = df.std(axis=1)
    # Guard against std = 0 (single asset or flat prices)
    row_std = row_std.replace(0.0, 1e-15)
    normalized_df = df.sub(row_mean, axis=0).div(row_std, axis=0)
    return normalized_df.fillna(0.0)


class LowLevelSectorEnv(gym.Env):
    """
    Low-level environment to allocate weights to constituent stocks within a specific sector.
    """
    def __init__(self, price_data, sentiment_data, sector_weight=0.2, steps_per_episode=252, steps_window=10, volume_data=None, feature_set="extended"):
        super().__init__()
        self.price_data = price_data
        self.sentiment_data = sentiment_data
        self.sector_weight = sector_weight
        self.steps_per_episode = min(steps_per_episode, len(price_data) - 2)
        self.steps_window = steps_window
        self.tc_rate = 0.002
        self.feature_set = feature_set
        
        self.num_stocks = len(price_data.columns)
        self.current_step = 0
        
        self.action_space = spaces.Box(low=0.0, high=1.0, shape=(self.num_stocks,), dtype=np.float32)
        
        if self.feature_set == "extended":
            # Extended features: Price_Ratio (N), Sentiment (N), RSI_14 (N), MA_Deviation (N), Momentum (N), Volume_Spike (N), Past_Weight (N)
            # Macro indicators: sector_weight (1), prev_tc_paid (1), tc_rate_val (1)
            obs_dim = self.steps_window * (self.num_stocks * 7 + 3)
            # Precompute indicators to optimize rollout speeds
            self._precompute_extended_indicators(volume_data)
        else:
            # Basic features: Price_Ratio (N), Sentiment (N), Past_Weight (N) + Macro (3)
            obs_dim = self.steps_window * (self.num_stocks * 3 + 3)
            
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32)
        
        self.weights = np.ones(self.num_stocks, dtype=np.float32) / self.num_stocks
        self.portfolio_value = 1.0
        self.prev_tc_paid = 0.0
        self.weights_history = [self.weights.copy()]

    def _precompute_extended_indicators(self, volume_data):
        # 1. RSI 14
        rsi_dict = {}
        for col in self.price_data.columns:
            delta = self.price_data[col].diff()
            up = delta.clip(lower=0)
            down = -delta.clip(upper=0)
            ema_up = up.ewm(com=13, adjust=False).mean()
            ema_down = down.ewm(com=13, adjust=False).mean()
            rs = ema_up / (ema_down + 1e-15)
            rsi_dict[col] = 100 - (100 / (1 + rs))
        raw_rsi = pd.DataFrame(rsi_dict, index=self.price_data.index).fillna(50.0)
        self.rsi_df = cross_sectional_zscore(raw_rsi)
        
        # 2. MA Deviation (SMA 20)
        ma_20 = self.price_data.rolling(window=20, min_periods=1).mean()
        raw_ma_dev = ((self.price_data - ma_20) / (ma_20 + 1e-15)).fillna(0.0)
        self.ma_dev_df = cross_sectional_zscore(raw_ma_dev)
        
        # 3. Multi-horizon Momentum: 0.5 * Ret_5 + 0.3 * Ret_10 + 0.2 * Ret_20
        ret_5 = self.price_data.pct_change(periods=5).fillna(0.0)
        ret_10 = self.price_data.pct_change(periods=10).fillna(0.0)
        ret_20 = self.price_data.pct_change(periods=20).fillna(0.0)
        raw_mom = 0.5 * ret_5 + 0.3 * ret_10 + 0.2 * ret_20
        self.mom_df = cross_sectional_zscore(raw_mom)
        
        # 4. Volume Spike: Volume / SMA_Volume_20
        if volume_data is not None:
            vol_ma20 = volume_data.rolling(window=20, min_periods=1).mean()
            raw_vol_spike = (volume_data / (vol_ma20 + 1e-15)).fillna(1.0)
        else:
            raw_vol_spike = pd.DataFrame(1.0, index=self.price_data.index, columns=self.price_data.columns)
        self.vol_spike_df = cross_sectional_zscore(raw_vol_spike)

    def _get_obs(self):
        obs_list = []
        for i in range(self.steps_window):
            step_idx = max(0, self.current_step - self.steps_window + 1 + i)
            prices = self.price_data.iloc[step_idx].values.astype(np.float32)
            sents = self.sentiment_data.iloc[step_idx].values.astype(np.float32)
            sec_weight = np.array([self.sector_weight], dtype=np.float32)
            prev_tc = np.array([self.prev_tc_paid], dtype=np.float32)
            tc_rate_val = np.array([self.tc_rate], dtype=np.float32)
            
            if step_idx < len(self.weights_history):
                w = self.weights_history[step_idx]
            else:
                w = self.weights
                
            if self.feature_set == "extended":
                rsi = self.rsi_df.iloc[step_idx].values.astype(np.float32)
                ma_dev = self.ma_dev_df.iloc[step_idx].values.astype(np.float32)
                mom = self.mom_df.iloc[step_idx].values.astype(np.float32)
                vol_spike = self.vol_spike_df.iloc[step_idx].values.astype(np.float32)
                obs_step = np.concatenate([prices, sents, rsi, ma_dev, mom, vol_spike, sec_weight, prev_tc, tc_rate_val, w])
            else:
                obs_step = np.concatenate([prices, sents, sec_weight, prev_tc, tc_rate_val, w])
            obs_list.append(obs_step)
        return np.concatenate(obs_list)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.current_step = 0
        self.weights = np.ones(self.num_stocks, dtype=np.float32) / self.num_stocks
        self.portfolio_value = 1.0
        self.prev_tc_paid = 0.0
        self.weights_history = [self.weights.copy()]
        return self._get_obs(), {}

    def step(self, action):
        action_sum = np.sum(action)
        if action_sum > 0:
            next_weights = action / action_sum
        else:
            next_weights = np.ones(self.num_stocks, dtype=np.float32) / self.num_stocks
            
        price_ratio = self.price_data.iloc[self.current_step + 1].values / self.price_data.iloc[self.current_step].values
        step_return = np.sum(next_weights * price_ratio)
        
        # Calculate transaction cost for low-level rebalancing
        turnover = np.sum(np.abs(next_weights - self.weights))
        tc = turnover * self.tc_rate
        
        # Subtract transaction cost from portfolio value and environmental reward
        self.portfolio_value *= (step_return - tc)
        r_env = np.log(step_return) - tc
        
        self.prev_tc_paid = tc
        self.weights = next_weights
        self.weights_history.append(self.weights.copy())
        self.current_step += 1
        
        terminated = self.current_step >= self.steps_per_episode
        truncated = False
        
        return self._get_obs(), float(r_env), terminated, truncated, {"portfolio_value": self.portfolio_value}


# --- PyTorch MAPPO Implementation ---

class ActorNet(nn.Module):
    """
    Decentralized Actor network representing one stock agent.
    Takes agent-specific observations (flat history) and outputs policy action logits.
    Uses GRU for temporal feature extraction.
    """
    def __init__(self, input_dim, steps_window=10):
        super().__init__()
        self.steps_window = steps_window
        self.features_per_step = input_dim // steps_window
        
        self.gru = nn.GRU(
            input_size=self.features_per_step,
            hidden_size=64,
            num_layers=1,
            batch_first=True
        )
        
        self.mlp = nn.Sequential(
            nn.Linear(64, 64),
            nn.Tanh(),
            nn.Linear(64, 1) # Continuous output parameter
        )

    def forward(self, x):
        is_batched = len(x.shape) > 1
        if not is_batched:
            x = x.unsqueeze(0)
            
        batch_size = x.size(0)
        # Reshape to (batch_size, steps_window, features_per_step)
        x_seq = x.view(batch_size, self.steps_window, self.features_per_step)
        
        # Pass through GRU
        out, _ = self.gru(x_seq)
        last_out = out[:, -1, :]
        
        logits = self.mlp(last_out)
        if not is_batched:
            logits = logits.squeeze(0)
        return logits


class CentralizedCriticNet(nn.Module):
    """
    Centralized Critic network representing the sector value estimator.
    Takes joint observations of all stock agents and returns a state value V(s).
    Uses GRU for temporal feature extraction.
    """
    def __init__(self, input_dim, steps_window=10):
        super().__init__()
        self.steps_window = steps_window
        self.joint_features_per_step = input_dim // steps_window
        
        self.gru = nn.GRU(
            input_size=self.joint_features_per_step,
            hidden_size=128,
            num_layers=1,
            batch_first=True
        )
        
        self.mlp = nn.Sequential(
            nn.Linear(128, 128),
            nn.Tanh(),
            nn.Linear(128, 1)
        )

    def forward(self, x):
        is_batched = len(x.shape) > 1
        if not is_batched:
            x = x.unsqueeze(0)
            
        batch_size = x.size(0)
        # Reshape to (batch_size, steps_window, joint_features_per_step)
        x_seq = x.view(batch_size, self.steps_window, self.joint_features_per_step)
        
        out, _ = self.gru(x_seq)
        last_out = out[:, -1, :]
        
        val = self.mlp(last_out)
        if not is_batched:
            val = val.squeeze(0)
        return val


class PyTorchMAPPO:
    """
    Cooperative MAPPO (Multi-Agent PPO) custom implementation.
    Centralized Critic, Decentralized Actors.
    """
    def __init__(self, num_agents=6, obs_dim=19, lr=3e-4, clip_eps=0.2, entropy_coef=0.01, device="cpu"):
        self.num_agents = num_agents
        self.obs_dim = obs_dim
        self.clip_eps = clip_eps
        self.entropy_coef = entropy_coef
        self.device = torch.device(device)
        
        # 6 Decentralized Actors (1 per stock agent)
        self.actors = nn.ModuleList([ActorNet(obs_dim).to(self.device) for _ in range(num_agents)])
        
        # 1 Centralized Critic (joint state space is the same obs_dim since it is already sector-wide)
        self.critic = CentralizedCriticNet(obs_dim).to(self.device)
        
        self.actor_optimizers = [optim.Adam(actor.parameters(), lr=lr) for actor in self.actors]
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=lr)

    def get_actions(self, joint_obs, deterministic=False, std=0.2):
        """
        Calculates action weights for constituent stocks using normal distribution sampling.
        """
        actions = []
        log_probs = []
        entropies = []
        
        with torch.no_grad():
            for i in range(self.num_agents):
                obs_tensor = torch.tensor(joint_obs, dtype=torch.float32).to(self.device)
                logits = self.actors[i](obs_tensor)
                
                # Normal distribution representing exploration around portfolio weights
                std_tensor = torch.tensor([std]).to(self.device)
                dist = torch.distributions.Normal(logits, std_tensor)
                
                if deterministic:
                    action = logits
                else:
                    action = dist.sample()
                    
                actions.append(action.cpu().item())
                log_probs.append(dist.log_prob(action).cpu().item())
                entropies.append(dist.entropy().cpu().item())
            
        # Safe projection: apply Sparsemax to get valid portfolio weights summing to 1 (with exact zeros)
        actions_arr = np.array(actions)
        weights = sparsemax_numpy(actions_arr)
        
        return weights, actions, log_probs, entropies

    def update(self, rollouts):
        """
        Updates networks using collected trajectories with Mini-batch SGD.
        """
        states = torch.tensor(np.array(rollouts['states']), dtype=torch.float32).to(self.device) # Shape: (steps, obs_dim)
        actions = torch.tensor(np.array(rollouts['actions']), dtype=torch.float32).to(self.device) # Shape: (steps, num_agents)
        old_log_probs = torch.tensor(np.array(rollouts['log_probs']), dtype=torch.float32).to(self.device) # Shape: (steps, num_agents)
        rewards = torch.tensor(np.array(rollouts['rewards']), dtype=torch.float32).to(self.device) # Shape: (steps,)
        dones = torch.tensor(np.array(rollouts['dones']), dtype=torch.float32).to(self.device) # Shape: (steps,)
        
        steps = len(states)
        
        # Centralized Critic takes the full sector joint state directly
        joint_states = states # Shape: (steps, obs_dim)
        
        # Calculate Returns and Advantages using centralized critic
        with torch.no_grad():
            values = self.critic(joint_states).squeeze()
            values_np = values.cpu().numpy()
            rewards_np = rewards.cpu().numpy()
            dones_np = dones.cpu().numpy()
            
            returns = []
            gae = 0
            for t in reversed(range(steps)):
                next_val = 0 if t == steps - 1 else values_np[t+1]
                delta = rewards_np[t] + 0.99 * next_val * (1 - dones_np[t]) - values_np[t]
                gae = delta + 0.99 * 0.95 * gae * (1 - dones_np[t])
                returns.insert(0, gae + values_np[t])
            returns = torch.tensor(returns, dtype=torch.float32).to(self.device)
            advantages = returns - values
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
            
        # Mini-batch configuration
        mini_batch_size = 128
        epochs = 5
        
        for epoch in range(epochs):
            # Shuffle indices
            permutation = torch.randperm(steps).to(self.device)
            for start_idx in range(0, steps, mini_batch_size):
                batch_indices = permutation[start_idx : start_idx + mini_batch_size]
                
                b_states = states[batch_indices]
                b_joint_states = joint_states[batch_indices]
                b_actions = actions[batch_indices]
                b_old_log_probs = old_log_probs[batch_indices]
                b_returns = returns[batch_indices]
                b_advantages = advantages[batch_indices]
                
                # 1. Update Centralized Critic
                self.critic_optimizer.zero_grad()
                b_new_values = self.critic(b_joint_states).squeeze()
                if b_new_values.dim() == 0:
                    b_new_values = b_new_values.unsqueeze(0)
                critic_loss = nn.MSELoss()(b_new_values, b_returns)
                critic_loss.backward()
                self.critic_optimizer.step()
                
                # 2. Update Actors (each stock agent)
                for i in range(self.num_agents):
                    self.actor_optimizers[i].zero_grad()
                    b_logits = self.actors[i](b_states)
                    b_dist = torch.distributions.Normal(b_logits, 0.2)
                    
                    b_new_log_probs = b_dist.log_prob(b_actions[:, i].unsqueeze(1)).squeeze()
                    if b_new_log_probs.dim() == 0:
                        b_new_log_probs = b_new_log_probs.unsqueeze(0)
                    b_entropy = b_dist.entropy().mean()
                    
                    ratios = torch.exp(b_new_log_probs - b_old_log_probs[:, i])
                    surr1 = ratios * b_advantages
                    surr2 = torch.clamp(ratios, 1.0 - self.clip_eps, 1.0 + self.clip_eps) * b_advantages
                    
                    actor_loss = -torch.min(surr1, surr2).mean() - self.entropy_coef * b_entropy
                    actor_loss.backward()
                    self.actor_optimizers[i].step()


class PyTorchConservativePPO:
    """
    Risk-averse Actor policy. Focuses on minimizing variance and preserving cash.
    """
    def __init__(self, num_agents=6, obs_dim=19):
        self.num_agents = num_agents
        self.actors = nn.ModuleList([ActorNet(obs_dim) for _ in range(num_agents)])

    def get_actions(self, obs):
        """
        Conservative allocation: maps actions to equal weights, heavily defensive.
        """
        # Equal weights as baseline fallback
        weights = np.ones(self.num_agents, dtype=np.float32) / self.num_agents
        return weights


# --- Regime-Conditional Policy Switched Interface ---

class RegimeConditionalSectorAgent:
    """
    Switches between PyTorch cooperative MAPPO and defensive Conservative PPO based on LLM Debate regime.
    """
    def __init__(self, num_agents=6, obs_dim=19, device="cpu"):
        self.mappo = PyTorchMAPPO(num_agents, obs_dim, device=device)
        self.conservative = PyTorchConservativePPO(num_agents, obs_dim)

    def get_action_weights(self, obs, regime_label, regime_confidence):
        """
        Pha trộn trọng số hành động mượt mà dựa trên độ tự tin (Confidence %) của LLM.
        """
        confidence = float(regime_confidence)
        
        # Section 2: Dynamic Exploration Noise
        # Bear/High-vol -> Narrower exploration (0.05) to avoid wild turnover
        # Bull/Sideways -> Standard exploration (0.20)
        if regime_label.lower() in ["bear", "high_volatility"]:
            exploration_std = 0.05
        else:
            exploration_std = 0.20
            
        # Get outputs
        mappo_weights, _, _, _ = self.mappo.get_actions(obs, std=exploration_std)
        cons_weights = self.conservative.get_actions(obs)
        
        if regime_label.lower() in ["bull", "sideways"]:
            # High confidence matches cooperative MAPPO, low confidence blends in defensive PPO
            blended_weights = confidence * mappo_weights + (1.0 - confidence) * cons_weights
        else:
            # Bear/High-vol: High confidence matches defensive PPO, low confidence blends in MAPPO
            blended_weights = confidence * cons_weights + (1.0 - confidence) * mappo_weights
            
        return sparsemax_numpy(blended_weights)


# --- Training System ---

def train_hierarchical_system(price_df, sentiment_df, regime_df, indicators_df=None, total_timesteps=10000, 
                              sector_columns=None, volume_df=None, feature_set=None,
                              include_momentum=True, include_relative_strength=True, include_volatility=True,
                              include_breadth=True, include_llm_outlook=True, lambda_turnover=0.001):
    """
    Wrapper function to train the full hierarchical system.
    """
    logging.info("Initializing environments for training...")
    
    if sector_columns is None:
        # Default mixed list for backward compatibility
        sector_columns = {
            "Financials": ["VCB", "BID", "CTG", "TCB", "MBB", "VPB", "BBL", "SCB", "KBANK", "KTB", "SHB"],
            "RealEstate": ["VIC", "VHM", "VRE", "BCM", "CPN", "LH", "WHA"],
            "Materials": ["HPG", "GVR", "PLX", "PTTEP", "PTT", "TOP", "BANPU"],
            "Consumer": ["VNM", "MSN", "SAB", "MWG", "CPALL", "MINT", "TU", "CBG"],
            "Tech": ["FPT", "ADVANC", "TRUE", "INTUCH"]
        }
    
    # Generate sector prices & sentiments
    sector_prices = pd.DataFrame(index=price_df.index)
    sector_sentiments = pd.DataFrame(index=sentiment_df.index)
    
    for sector, tickers in sector_columns.items():
        avail_tickers = [t.split(".")[0] for t in price_df.columns if t.split(".")[0] in tickers]
        if avail_tickers:
            sector_prices[sector] = price_df[avail_tickers].mean(axis=1)
            sector_sentiments[sector] = sentiment_df[avail_tickers].mean(axis=1)
        else:
            sector_prices[sector] = 1.0
            sector_sentiments[sector] = 0.0
            
    sector_prices = sector_prices.bfill().ffill()
    sector_sentiments = sector_sentiments.bfill().ffill()
    
    # Precompute Sector Technical Indicators (Momentum, Volatility, Relative Strength, Breadth) (v9.3)
    extended_indicators = indicators_df.copy() if indicators_df is not None else pd.DataFrame(index=price_df.index)
    vn30_close = extended_indicators['Close'] if 'Close' in extended_indicators.columns else price_df.mean(axis=1)
    vn30_ret_20d = vn30_close.pct_change(periods=20).fillna(0.0)
    
    for sector, tickers in sector_columns.items():
        avail_tickers = [t.split(".")[0] for t in price_df.columns if t.split(".")[0] in tickers]
        if avail_tickers:
            sec_p = sector_prices[sector]
            sec_daily_ret = sec_p.pct_change().fillna(0.0)
            
            # Momentum 20d
            extended_indicators[f"{sector.lower()}_mom"] = (sec_p / sec_p.shift(20) - 1.0).fillna(0.0)
            
            # Volatility 20d
            extended_indicators[f"{sector.lower()}_vol"] = sec_daily_ret.rolling(window=20).std().fillna(0.0)
            
            # Relative Strength 20d vs VN30
            sec_ret_20d = sec_p.pct_change(periods=20).fillna(0.0)
            extended_indicators[f"{sector.lower()}_rs"] = sec_ret_20d - vn30_ret_20d
            
            # Sector Breadth (stock-level count ratio)
            stock_rets = price_df[avail_tickers].pct_change().fillna(0.0)
            extended_indicators[f"{sector.lower()}_breadth"] = (stock_rets > 0.0).sum(axis=1) / float(len(avail_tickers))
        else:
            extended_indicators[f"{sector.lower()}_mom"] = 0.0
            extended_indicators[f"{sector.lower()}_vol"] = 0.0
            extended_indicators[f"{sector.lower()}_rs"] = 0.0
            extended_indicators[f"{sector.lower()}_breadth"] = 0.0
            
    # Train High-Level PPO (allocates weights to 5 sectors)
    high_env = HighLevelPortfolioEnv(
        sector_prices, sector_sentiments, regime_df, indicators_data=extended_indicators,
        include_momentum=include_momentum, include_relative_strength=include_relative_strength,
        include_volatility=include_volatility, include_breadth=include_breadth,
        include_llm_outlook=include_llm_outlook, lambda_turnover=lambda_turnover
    )
    logging.info("Training High-Level PPO Agent...")
    high_model = PPO("MlpPolicy", high_env, verbose=1, learning_rate=3e-4, gamma=0.99, device="cpu")
    high_model.learn(total_timesteps=total_timesteps)
    
    # Train Low-Level MAPPO Sector Agents in parallel using ThreadPoolExecutor
    from concurrent.futures import ThreadPoolExecutor
    low_agents = {}
    steps = int(os.environ.get("HYMAF_LOW_STEPS", 5000))
    num_iterations = int(os.environ.get("HYMAF_MAPPO_ITERATIONS", "10"))
    
    # Detect GPUs via torch
    num_gpus = 0
    try:
        if torch.cuda.is_available():
            num_gpus = torch.cuda.device_count()
            logging.info(f"Hierarchical MARL: Detected {num_gpus} GPU(s) for training.")
    except Exception:
        pass
    
    def train_sector_agent(sector, tickers):
        logging.info(f"Training Low-Level MAPPO Sector Agent for: {sector}...")
        selected_tickers = [t.split(".")[0] for t in price_df.columns if t.split(".")[0] in tickers]
        if not selected_tickers:
            return None
            
        num_agents = len(selected_tickers)
        
        # Pull matching columns (retaining full ticker name)
        full_price_cols = [c for c in price_df.columns if c.split(".")[0] in selected_tickers]
        full_sent_cols = [c for c in sentiment_df.columns if c.split(".")[0] in selected_tickers]
        
        low_prices = price_df[full_price_cols]
        low_sentiments = sentiment_df[full_sent_cols]
        
        # Determine target GPU device alternately
        try:
            sec_idx = list(sector_columns.keys()).index(sector)
        except Exception:
            sec_idx = 0
            
        if num_gpus >= 2:
            device = f"cuda:{sec_idx % num_gpus}"
        elif num_gpus == 1:
            device = "cuda:0"
        else:
            device = "cpu"
            
        logging.info(f"Low-Level Agent [{sector}] assigned to device: {device}")
        
        if volume_df is not None:
            full_vol_cols = [c for c in volume_df.columns if c.split(".")[0] in selected_tickers]
            low_volumes = volume_df[full_vol_cols]
        else:
            low_volumes = None
            
        low_env = LowLevelSectorEnv(
            low_prices, 
            low_sentiments, 
            sector_weight=0.2, 
            steps_window=10, 
            volume_data=low_volumes, 
            feature_set=feature_set if feature_set is not None else "extended"
        )
        obs_dim = low_env.observation_space.shape[0]
        agent = RegimeConditionalSectorAgent(num_agents=num_agents, obs_dim=obs_dim, device=device)
        
        logging.info(f"Training MAPPO sector agent {sector} for {num_iterations} iterations...")
        
        # Determine training regime and corresponding exploration std
        regime_row = regime_df.iloc[0]
        r_lbl = regime_row['regime'].lower()
        exploration_std = 0.05 if r_lbl in ["bear", "high_volatility"] else 0.20
        
        for iteration in range(num_iterations):
            obs, _ = low_env.reset()
            rollouts = {'states': [], 'actions': [], 'log_probs': [], 'rewards': [], 'dones': []}
            
            for _ in range(steps):
                weights, raw_act, log_p, _ = agent.mappo.get_actions(obs, std=exploration_std)
                next_obs, reward, terminated, truncated, _ = low_env.step(weights)
                
                rollouts['states'].append(obs)
                rollouts['actions'].append(raw_act)
                rollouts['log_probs'].append(log_p)
                rollouts['rewards'].append(reward)
                rollouts['dones'].append(float(terminated or truncated))
                
                obs = next_obs
                if terminated or truncated:
                    obs, _ = low_env.reset()
                    
            # Perform MAPPO update
            agent.mappo.update(rollouts)
            
        return sector, agent

    with ThreadPoolExecutor(max_workers=len(sector_columns)) as executor:
        futures = {
            executor.submit(train_sector_agent, sector, tickers): sector 
            for sector, tickers in sector_columns.items()
        }
        for future in futures:
            res = future.result()
            if res is not None:
                sec, agent = res
                low_agents[sec] = agent
        
    logging.info("Hierarchical MAPPO training completed successfully.")
    return high_model, low_agents

if __name__ == "__main__":
    dates = pd.date_range(start="2024-01-01", periods=100, freq='D')
    tickers = ["VCB", "BID", "CTG", "TCB", "MBB", "VPB", "VIC", "VHM", "VRE", "BCM", "HPG", "GVR", "PLX", "VNM", "MSN", "SAB", "MWG", "FPT"]
    prices = pd.DataFrame(np.random.uniform(1.0, 1.1, size=(100, len(tickers))), index=dates, columns=tickers)
    sentiments = pd.DataFrame(np.random.uniform(-0.5, 0.5, size=(100, len(tickers))), index=dates, columns=tickers)
    regimes = pd.DataFrame({"regime": ["bull"] * 100, "confidence": [0.8] * 100}, index=dates)
    
    high_model, low_agents = train_hierarchical_system(prices, sentiments, regimes, total_timesteps=200)
