import numpy as np
import logging

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

class PotentialFunctionManager:
    """
    Manages potential function calculation Phi(s) and dynamic weight updates (Bidirectional Feedback).
    """
    def __init__(self, w_sent=0.4, w_regime=0.4, w_risk=0.2, gamma=0.99):
        self.w_sent = w_sent
        self.w_risk = w_risk
        self.w_regime = w_regime
        self.w_mom = 0.3 # Momentum bias weight
        self.gamma = gamma
        self.lambda_turnover = 0.005
        
        # Expected returns per regime used to compute RegimeValue
        self.regime_expected_returns = {
            "bull": 0.05,
            "sideways": 0.0,
            "bear": -0.03,
            "high_volatility": -0.05
        }

    def compute_phi(self, sentiment_score, regime_label, regime_confidence, drawdown, portfolio_weights, money_flow=0.0, volume_spike=1.0, sector_momentums=None):
        """
        Phi(s) = w_sent_dyn * Sentiment(s) + w_regime_dyn * RegimeValue(s) + w_risk_dyn * Risk(s) + w_mom_dyn * Momentum(s)
        """
        # Dynamic Risk Weighting based on market regime
        w_risk_dyn = self.w_risk
        w_sent_dyn = self.w_sent
        w_regime_dyn = self.w_regime
        w_mom_dyn = self.w_mom
        
        reg_lower = regime_label.lower()
        if reg_lower == "bull":
            # Scale down risk dynamically while keeping feedback sensitivity
            w_risk_dyn = 0.5 * self.w_risk
            leftover = 1.0 - w_risk_dyn
            total_other = self.w_sent + self.w_regime + self.w_mom
            if total_other > 0:
                w_sent_dyn = leftover * (self.w_sent / total_other)
                w_regime_dyn = leftover * (self.w_regime / total_other)
                w_mom_dyn = leftover * (self.w_mom / total_other)
            else:
                w_sent_dyn = w_regime_dyn = w_mom_dyn = leftover / 3.0
        elif reg_lower in ["bear", "high_volatility"]:
            # Scale up risk dynamically while keeping feedback sensitivity, scale down momentum bias
            w_risk_dyn = min(0.8, 2.0 * self.w_risk)
            w_mom_dyn = 0.1 * self.w_mom # Minimize momentum dependency in downturns
            leftover = 1.0 - w_risk_dyn - w_mom_dyn
            total_other = self.w_sent + self.w_regime
            if total_other > 0:
                w_sent_dyn = leftover * (self.w_sent / total_other)
                w_regime_dyn = leftover * (self.w_regime / total_other)
            else:
                w_sent_dyn = w_regime_dyn = leftover / 2.0
                
        # 1. Sentiment component (continuous score in [-1, 1] adjusted by volume & money flows)
        sentiment_component = float(sentiment_score)
        
        # Integrate high-frequency volume-price flow indicators
        flow_signal = float(money_flow)
        if float(volume_spike) > 1.5:
            flow_signal *= 1.5  # Amplify when volume is unusually high (spike)
        
        sentiment_component = sentiment_component + 0.3 * flow_signal
        
        # 2. Regime component
        regime_val = self.regime_expected_returns.get(reg_lower, 0.0)
        regime_component = regime_val * float(regime_confidence)
        
        # 3. Risk component: drawdown penalty + concentration penalty (HHI index)
        hhi_index = float(np.sum(np.square(portfolio_weights)))
        concentration_penalty = -hhi_index
        drawdown_penalty = -abs(float(drawdown))
        risk_component = drawdown_penalty + 0.5 * concentration_penalty
        
        # 4. Momentum component: cross-sectional trend bias
        momentum_component = 0.0
        if sector_momentums is not None:
            # Sector momentums aligns with weights (ordered matching financials, materials, tech, realestate, consumer)
            momentum_component = float(np.sum(portfolio_weights * sector_momentums))
        
        # Weighted sum using dynamic weights
        phi = (w_sent_dyn * sentiment_component + 
               w_regime_dyn * regime_component + 
               w_risk_dyn * risk_component +
               w_mom_dyn * momentum_component)
        return phi

    def update_weights_backward_feedback(self, rolling_sharpe):
        """
        Implements the Backward Feedback Loop: RL -> LLM/Shaping weights.
        If RL performance is poor, adjust weights to penalize risk indicators or emphasize regime changes.
        """
        if rolling_sharpe < -0.5:
            # Underperforming: increase emphasis on risk control (w_risk) and reduce sentiment & momentum reliance
            logging.info(f"Backward Feedback Triggered: Low Sharpe ({rolling_sharpe:.2f}). Increasing w_risk, decreasing w_mom and increasing lambda_turnover.")
            self.w_risk = min(0.5, self.w_risk + 0.05)
            self.w_sent = max(0.2, self.w_sent - 0.025)
            self.w_mom = max(0.05, self.w_mom - 0.05)
            self.w_regime = 1.0 - self.w_sent - self.w_risk - self.w_mom
            self.lambda_turnover = min(0.02, self.lambda_turnover + 0.002)
        elif rolling_sharpe > 1.0:
            # Performing well: normalize weights to target configuration
            logging.info(f"Dynamic Feedback: Stable Sharpe ({rolling_sharpe:.2f}). Tuning weights and lambda_turnover to default.")
            self.w_sent = 0.4
            self.w_regime = 0.3
            self.w_risk = 0.1
            self.w_mom = 0.2
            self.lambda_turnover = 0.005
        logging.info(f"Updated potential weights: w_sent={self.w_sent:.3f}, w_regime={self.w_regime:.3f}, w_risk={self.w_risk:.3f}, w_mom={self.w_mom:.3f}, lambda_turnover={self.lambda_turnover:.4f}")

class ShapedRewardCalculator:
    """
    Computes shaped reward following Ng et al. 1999:
    r' = r_env + gamma * Phi(s') - Phi(s) - lambda * turnover_cost
    """
    def __init__(self, potential_manager, lambda_turnover=0.001):
        self.pm = potential_manager
        self.lambda_turnover = lambda_turnover

    def compute_turnover_cost(self, weights, prev_weights):
        """
        Turnover = sum(|w_i - w_{i, prev}|)
        """
        if prev_weights is None:
            return 0.0
        turnover = np.sum(np.abs(weights - prev_weights))
        lambda_to_use = getattr(self.pm, "lambda_turnover", self.lambda_turnover)
        return lambda_to_use * turnover

    def get_shaped_reward(self, r_env, phi_s, phi_s_next, weights, prev_weights):
        """
        Calculates the shaped reward preserving optimal policy.
        """
        turnover_cost = self.compute_turnover_cost(weights, prev_weights)
        shaped_reward = r_env + self.pm.gamma * phi_s_next - phi_s - turnover_cost
        return shaped_reward

if __name__ == "__main__":
    logging.info("Testing reward shaping module...")
    pm = PotentialFunctionManager(gamma=0.99)
    src = ShapedRewardCalculator(pm, lambda_turnover=0.002)
    
    weights = np.array([0.2, 0.3, 0.5])
    prev_weights = np.array([0.3, 0.3, 0.4])
    
    phi_s = pm.compute_phi(0.3, "bull", 0.8, 0.02, weights)
    phi_s_next = pm.compute_phi(0.4, "bull", 0.9, 0.01, weights)
    
    r_env = 0.015
    r_shaped = src.get_shaped_reward(r_env, phi_s, phi_s_next, weights, prev_weights)
    
    print(f"Phi(s): {phi_s:.4f}")
    print(f"Phi(s'): {phi_s_next:.4f}")
    print(f"Original Reward: {r_env:.4f}")
    print(f"Shaped Reward: {r_shaped:.4f}")
