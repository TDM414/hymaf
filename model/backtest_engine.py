import os
import logging
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

class BacktestEngine:
    """
    Simulates portfolio execution with transaction costs and calculates quantitative metrics.
    """
    def __init__(self, price_data, transaction_cost_rate=0.002, initial_capital=1.0):
        self.price_data = price_data
        self.tc_rate = transaction_cost_rate # Transaction fee + tax + slippage
        self.initial_capital = initial_capital
         
    def run_backtest(self, weight_series):
        """
        Runs backtest simulation given a Series/DataFrame of daily weights.
        """
        logging.info("Running backtest simulation...")
        dates = weight_series.index
        portfolio_values = [self.initial_capital]
        current_value = self.initial_capital
        prev_weights = None
        
        # Calculate daily returns from full historical price data to preserve first date return
        full_returns = self.price_data.pct_change()
        daily_returns = full_returns.loc[dates].fillna(0)
        
        for i in range(len(dates)):
            date = dates[i]
            weights = weight_series.loc[date].values
            
            # Apply transaction costs on weight rebalancing
            if prev_weights is not None:
                turnover = np.sum(np.abs(weights - prev_weights))
                tc = current_value * turnover * self.tc_rate
                current_value -= tc
            
            # Simulate daily growth
            price_change = daily_returns.loc[date].values
            step_return = np.sum(weights * (1.0 + price_change))
            current_value *= step_return
            
            portfolio_values.append(current_value)
            prev_weights = weights
            
        # Create output Series
        result_df = pd.DataFrame(index=dates)
        result_df["Portfolio_Value"] = portfolio_values[1:]
        result_df["Daily_Return"] = result_df["Portfolio_Value"].pct_change().fillna(0)
        return result_df

    def compute_metrics(self, backtest_result, weight_series=None):
        """
        Calculates annualized return, volatility, Sharpe, Sortino, MDD, Calmar, and Turnover.
        """
        pv = backtest_result["Portfolio_Value"]
        returns = backtest_result["Daily_Return"]
        
        total_days = len(pv)
        years = total_days / 252.0
        
        # 1. Annualized Return
        final_value = pv.iloc[-1]
        ann_return = (final_value / self.initial_capital) ** (1.0 / (years if years > 0 else 1.0)) - 1.0
        
        # 2. Annualized Volatility
        ann_vol = returns.std() * np.sqrt(252)
        
        # 3. Sharpe Ratio (assuming risk-free rate = 0.0)
        sharpe = (returns.mean() * 252) / (ann_vol if ann_vol > 0 else 1e-6)
        
        # 4. Max Drawdown
        peak = pv.cummax()
        drawdown = (peak - pv) / peak
        max_dd = drawdown.max()
        
        # 5. Calmar Ratio
        calmar = ann_return / (max_dd if max_dd > 0 else 1e-6)
        
        # 6. Average Turnover Cost (if weights are supplied)
        avg_turnover = 0.0
        if weight_series is not None:
            turnovers = []
            prev_w = None
            for idx in weight_series.index:
                w = weight_series.loc[idx].values
                if prev_w is not None:
                    turnovers.append(np.sum(np.abs(w - prev_w)))
                prev_w = w
            if turnovers:
                avg_turnover = np.mean(turnovers)
        
        metrics = {
            "Final_Value": final_value,
            "Annualized_Return": ann_return,
            "Annualized_Volatility": ann_vol,
            "Sharpe_Ratio": sharpe,
            "Max_Drawdown": max_dd,
            "Calmar_Ratio": calmar,
            "Avg_Turnover": avg_turnover
        }
        return metrics

# --- Ablation Study Orchestrator ---

def run_ablation_study(price_df, test_weights_dict, output_excel_path):
    """
    Runs backtests for all ablation configurations and saves comparative metrics.
    - test_weights_dict: dict of configuration name -> daily weights DataFrame
    """
    logging.info("Starting Ablation Studies comparison (A1 to A6)...")
    engine = BacktestEngine(price_df)
    
    all_results = {}
    summary_metrics = []
    
    with pd.ExcelWriter(output_excel_path, engine='openpyxl') as writer:
        for config_name, weights_df in test_weights_dict.items():
            logging.info(f"Backtesting configuration: {config_name}")
            
            # Execute backtest
            result_df = engine.run_backtest(weights_df)
            metrics = engine.compute_metrics(result_df, weights_df)
            
            # Save detail sheet
            result_df.to_excel(writer, sheet_name=config_name)
            
            # Append metrics to summary list
            metrics_row = {
                "Configuration": config_name,
                "Final_Value": metrics["Final_Value"],
                "Ann_Return": metrics["Annualized_Return"] * 100, # Percentage
                "Ann_Vol": metrics["Annualized_Volatility"] * 100,
                "Sharpe": metrics["Sharpe_Ratio"],
                "Max_DD": metrics["Max_Drawdown"] * 100,
                "Calmar": metrics["Calmar_Ratio"],
                "Avg_Turnover": metrics["Avg_Turnover"]
            }
            summary_metrics.append(metrics_row)
            all_results[config_name] = result_df
            
        # Create summary sheet
        df_summary = pd.DataFrame(summary_metrics)
        df_summary.to_excel(writer, sheet_name="Ablation_Summary", index=False)
        
    logging.info(f"Ablation Studies summary Excel saved to: {output_excel_path}")
    return df_summary

def plot_ablation_comparison(results_dict, output_png):
    plt.figure(figsize=(10, 6))
    
    # Modern, vibrant color palette using strictly solid lines and no markers
    styles = {
        "A1_Full_HyMAF": {"color": "#1e88e5", "linewidth": 2.5},
        "A2_No_LLM": {"color": "#e53935", "linewidth": 1.8},
        "A3_Equal_Weight": {"color": "#4caf50", "linewidth": 1.8}
    }
    
    for name, df in results_dict.items():
        # Plot ROI % instead of portfolio values
        roi_series = (df["Portfolio_Value"] - 1.0) * 100
        style = styles.get(name, {"color": "gray", "linewidth": 1.5})
        plt.plot(
            df.index, 
            roi_series.values, 
            label=f"{name} (ROI: {roi_series.iloc[-1]:.1f}%)",
            color=style.get("color"),
            linestyle="-",
            linewidth=style.get("linewidth")
        )
        
    plt.title("Ablation Study: Cumulative ROI Comparison (2024-2025)", fontsize=13, fontweight='bold')
    plt.xlabel("Date", fontsize=11)
    plt.ylabel("Return on Investment (ROI %)", fontsize=11)
    plt.legend(loc="upper left", fontsize=9)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    
    os.makedirs(os.path.dirname(output_png), exist_ok=True)
    plt.savefig(output_png, dpi=300)
    plt.close()
    logging.info(f"Saved ablation comparative chart to {output_png}")

if __name__ == "__main__":
    dates = pd.date_range(start="2024-01-01", periods=100, freq='D')
    assets = ["Asset1", "Asset2", "Asset3"]
    prices = pd.DataFrame(
        np.cumprod(np.random.normal(1.0005, 0.01, size=(100, 3)), axis=0),
        index=dates,
        columns=assets
    )
    
    # Generate mock weights for A1, A2, A3
    w = np.random.uniform(0.1, 0.9, size=(100, 3))
    w = w / w.sum(axis=1, keepdims=True)
    weights_df = pd.DataFrame(w, index=dates, columns=assets)
    
    test_weights = {
        "A1_Full_HyMAF": weights_df,
        "A2_No_LLM": weights_df * 0.9 + 0.1 / 3.0,
        "A3_No_MARL": weights_df * 0.8 + 0.2 / 3.0
    }
    
    summary = run_ablation_study(prices, test_weights, "data/test_ablation_summary.xlsx")
    print(summary)
