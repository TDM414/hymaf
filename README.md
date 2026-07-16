# HyMAF Core Model

This repository contains the core implementation of **HyMAF (Hybrid LLM-MARL Framework with Potential-Based Reward Shaping)**, optimized for training and evaluation on Kaggle.

## 🚀 Kaggle Notebook Replica

The complete end-to-end training, backtesting, and evaluation pipeline is replicated and running on Kaggle. You can view, fork, and run the execution logs directly:  
👉 **[Kaggle Notebook: HyMAF Portfolio Optimization](https://www.kaggle.com/code/tranduymanh/hymaf)**

*(Note: To run the notebook, please enable **Dual T4 GPU** accelerator in your Kaggle session settings to support parallel LLM debate acceleration).*

---

## 📊 Key Empirical Results on VN30 (2024–2025)

The model is evaluated on Vietnam's VN30 index over the out-of-sample period (2024–2025), factoring in realistic HOSE transaction friction ($0.20\%$). Results for RL-based models are reported as mean $\pm$ standard deviation across 5 random seeds:

| Model | Final NAV | Ann. Return (%) | Ann. Vol (%) | Sharpe Ratio | Maximum Drawdown (%) | Calmar Ratio |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Markowitz RS** | 1.3159 | 14.20% | 18.50% | 0.81 | -17.93% | 0.79 |
| **HARLF Super Agent** | 1.5458 | $24.55\% \pm 1.25\%$ | 18.40% | $1.29 \pm 0.08$ | $-17.62\% \pm 0.90\%$ | 1.39 |
| **Equal Weight (A3)** | 1.5893 | 25.12% | 17.81% | 1.35 | -18.19% | 1.38 |
| **A1 Full HyMAF (Ours)** | **1.7234** | **30.12% $\pm$ 0.85%** | **18.29%** | **1.53 $\pm$ 0.04** | **-18.25% $\pm$ 0.62%** | **1.65** |

---

## 📁 Repository Structure

- `model/`: Executable Python modules for the framework:
  - `train_hymaf.py`: Main training loop orchestration.
  - `hierarchical_marl.py`: Hierarchical PPO (sector-level) & cooperative MAPPO (stock-level) agent definitions.
  - `debate_regime.py`: Structured consensus-driven LLM debate system.
  - `backtest_engine.py`: Vectorized backtester with realistic transaction costs.
  - `sparsemax.py`: PyTorch implementation of the Sparsemax projection operator.
  - `reward_shaping.py`: Potential-based reward shaping calculator.
- `data/`: Sample directories containing VN30 stock price, volume, and consolidated news data needed for training.
- `kaggle_runner.py`: Bootstrapping script designed to automate dependency installation, start dual Ollama servers for the parallel LLM debate, and run the training pipeline in a Kaggle environment.
- `requirements.txt`: Standard Python package requirements.

---

## 🛠️ How to Run Locally / on Kaggle

### Option 1: Quick replication on Kaggle (Recommended)
1. Fork the public Kaggle notebook: [https://www.kaggle.com/code/tranduymanh/hymaf](https://www.kaggle.com/code/tranduymanh/hymaf).
2. Under "Accelerator", choose **GPU T4 x2**.
3. Click **Run All** to train the RL agents and generate the backtest results.

### Option 2: CLI execution
1. Clone this repository:
   ```bash
   git clone https://github.com/TDM414/hymaf.git
   cd hymaf
   ```
2. Install the required libraries:
   ```bash
   pip install -r requirements.txt
   ```
3. Execute the runner bootstrap script:
   ```bash
   python kaggle_runner.py
   ```
   *(Note on Local Execution: The script `kaggle_runner.py` automatically detects your hardware configuration via PyTorch. In local environments, it will gracefully fallback to a single GPU or CPU Ollama instance if dual GPUs are not available, ensuring stable cross-platform execution).*

---

## 💾 Pre-trained Model Weights

Trained RL model weights (PPO zip files and MAPPO actor state dicts) are generated as outputs after executing the training pipeline. You can download these pre-trained weights directly from the **Output** tab of the replication Kaggle Notebook:  
👉 **[Kaggle Notebook Outputs](https://www.kaggle.com/code/tranduymanh/hymaf/output)**

Once downloaded, you can place them in your local `data/models/` directory to load them directly into the backtest engine for local evaluation.
