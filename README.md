# HyMAF Core Model

This repository contains the core implementation of **HyMAF (Hybrid LLM-MARL Framework with Potential-Based Reward Shaping)**, optimized for training and evaluation on Kaggle.

## Repository Structure

- `model/`: Contains the executable Python modules for the model:
  - `train_hymaf.py`: Main training loop.
  - `hierarchical_marl.py`: Hierarchical PPO & cooperative MAPPO agent definitions.
  - `debate_regime.py`: Structured consensus-driven LLM debate system.
  - `backtest_engine.py`: Dynamic vector backtester with HOSE transaction costs.
  - `sparsemax.py`: PyTorch implementations of the Sparsemax projection operator.
- `kaggle_runner.py`: Bootstrapping script designed to automate dependency installation, start dual Ollama servers for the parallel LLM debate, and run the training pipeline in a Kaggle environment.
- `requirements.txt`: Standard library requirements.

## How to Run on Kaggle

1. Create a new notebook on Kaggle.
2. Enable **Dual T4 GPU** accelerator in the notebook settings.
3. Import your dataset containing VN30 stock price, volume, and news files.
4. Clone this repository or upload the files.
5. Execute the Kaggle runner:
   ```bash
   python kaggle_runner.py
   ```
