import os
import sys
import subprocess
import logging
import pandas as pd

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def install_dependencies():
    """
    Checks and installs missing packages when running on Kaggle.
    """
    required = ["stable-baselines3", "shimmy", "openpyxl", "pandas", "numpy", "torch"]
    missing = []
    
    for pkg in required:
        try:
            __import__(pkg.replace("-", "_"))
        except ImportError:
            missing.append(pkg)
            
    if missing:
        logging.info(f"Installing missing packages on Kaggle: {missing}...")
        try:
            subprocess.check_call([sys.executable, "-m", "pip", "install", *missing])
            logging.info("Dependencies installed successfully.")
        except Exception as e:
            logging.error(f"Failed to install dependencies: {e}")

def resolve_kaggle_paths(market_name="VN30"):
    """
    Checks if running on Kaggle and updates dataset paths accordingly.
    """
    # Standard local paths
    price_path = f"data/prices/{market_name.lower()}_prices_raw.xlsx"
    volume_path = f"data/prices/{market_name.lower()}_volume_raw.xlsx"
    news_path = f"data/news/{market_name.lower()}_news_full.xlsx"
    
    # Kaggle input dataset paths search
    kaggle_input_dir = "/kaggle/input"
    if os.path.exists(kaggle_input_dir):
        logging.info("Detected Kaggle environment. Searching for dataset files...")
        # Search recursively for the files in the input directory
        found_price, found_volume, found_news = None, None, None
        for root, _, files in os.walk(kaggle_input_dir):
            for file in files:
                file_lower = file.lower()
                if f"{market_name.lower()}_prices_raw" in file_lower and file_lower.endswith(".xlsx"):
                    found_price = os.path.join(root, file)
                elif f"{market_name.lower()}_volume_raw" in file_lower and file_lower.endswith(".xlsx"):
                    found_volume = os.path.join(root, file)
                elif f"{market_name.lower()}_news_full" in file_lower and file_lower.endswith(".xlsx"):
                    found_news = os.path.join(root, file)
                    
        if found_price and found_volume and found_news:
            logging.info(f"Kaggle paths resolved:\nPrice: {found_price}\nVolume: {found_volume}\nNews: {found_news}")
            return found_price, found_volume, found_news
        else:
            logging.warning("Could not find all dataset files in /kaggle/input. Using local fallback.")
            
    return price_path, volume_path, news_path

def start_ollama_on_kaggle():
    """
    Installs Ollama, starts the background server, and pulls the Llama-3 model.
    Only runs if in a Kaggle environment and Ollama is not already running.
    Supports dual GPU configuration by starting two independent Ollama servers.
    """
    if not os.path.exists("/kaggle"):
        return
        
    logging.info("Checking Ollama status on Kaggle...")
    # Check if ollama and lspci (GPU detection tool) are installed
    ollama_installed = subprocess.run(["which", "ollama"], capture_output=True).returncode == 0
    lspci_installed = subprocess.run(["which", "lspci"], capture_output=True).returncode == 0
    
    if not ollama_installed or not lspci_installed:
        logging.info("Installing system dependencies (zstd, pciutils, lshw) on Kaggle...")
        try:
            # Install zstd, pciutils (lspci), and lshw for GPU detection
            subprocess.run("sudo apt-get update && sudo apt-get install -y zstd pciutils lshw", shell=True, check=True)
            logging.info("System dependencies installed successfully.")
        except Exception as e:
            logging.warning(f"Failed to install system dependencies via apt-get: {e}. Ollama GPU detection might fail.")

        logging.info("Installing/Reinstalling Ollama with GPU detection support...")
        try:
            # Run installation script
            subprocess.run("curl -fsSL https://ollama.com/install.sh | sh", shell=True, check=True)
            logging.info("Ollama installed successfully.")
        except Exception as e:
            logging.error(f"Failed to install Ollama: {e}")
            if not ollama_installed:
                return

    # Detect GPUs via torch
    num_gpus = 0
    try:
        import torch
        num_gpus = torch.cuda.device_count()
        logging.info(f"Ollama Startup: Detected {num_gpus} GPU(s) via PyTorch.")
    except Exception as e:
        logging.warning(f"Failed to import torch to detect GPUs: {e}. Defaulting to single-server setup.")
        num_gpus = 1

    # Check and start Server 1 (Port 11434, GPU 0)
    import urllib.request
    import time
    
    server1_running = False
    try:
        urllib.request.urlopen("http://localhost:11434", timeout=2)
        logging.info("Ollama server 1 (port 11434) is already running.")
        server1_running = True
    except Exception:
        logging.info("Starting Ollama server 1 on port 11434 (GPU 0)...")
        env = os.environ.copy()
        if num_gpus >= 2:
            env["CUDA_VISIBLE_DEVICES"] = "0"
        subprocess.Popen(["ollama", "serve"], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for _ in range(10):
            try:
                urllib.request.urlopen("http://localhost:11434", timeout=1)
                logging.info("Ollama server 1 started successfully.")
                server1_running = True
                break
            except Exception:
                time.sleep(1)

    # Check and start Server 2 (Port 11435, GPU 1) if Dual-GPU environment is detected
    server2_running = False
    if num_gpus >= 2:
        try:
            urllib.request.urlopen("http://127.0.0.1:11435", timeout=2)
            logging.info("Ollama server 2 (port 11435) is already running.")
            server2_running = True
        except Exception:
            logging.info("Starting Ollama server 2 on port 11435 (GPU 1)...")
            env = os.environ.copy()
            env["OLLAMA_HOST"] = "127.0.0.1:11435"
            env["CUDA_VISIBLE_DEVICES"] = "1"
            subprocess.Popen(["ollama", "serve"], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            for _ in range(10):
                try:
                    urllib.request.urlopen("http://127.0.0.1:11435", timeout=1)
                    logging.info("Ollama server 2 started successfully.")
                    server2_running = True
                    break
                except Exception:
                    time.sleep(1)

    # Pull and warmup model on Server 1
    model_name = os.environ.get("OLLAMA_MODEL", "qwen2.5:7b")
    if server1_running:
        logging.info(f"Pulling model {model_name} on Server 1 (port 11434)...")
        try:
            subprocess.run(["ollama", "pull", model_name], check=True)
            logging.info(f"Model {model_name} loaded on Server 1.")
            # Warmup
            subprocess.run(["ollama", "run", model_name, "Hello, respond with OK."], timeout=300, capture_output=True)
            logging.info("Server 1 warmup complete.")
        except Exception as e:
            logging.error(f"Failed to pull/warmup model on Server 1: {e}")

    # Pull and warmup model on Server 2
    if server2_running:
        logging.info(f"Pulling model {model_name} on Server 2 (port 11435)...")
        try:
            env = os.environ.copy()
            env["OLLAMA_HOST"] = "127.0.0.1:11435"
            subprocess.run(["ollama", "pull", model_name], env=env, check=True)
            logging.info(f"Model {model_name} loaded on Server 2.")
            # Warmup
            subprocess.run(["ollama", "run", model_name, "Hello, respond with OK."], env=env, timeout=300, capture_output=True)
            logging.info("Server 2 warmup complete.")
        except Exception as e:
            logging.error(f"Failed to pull/warmup model on Server 2: {e}")

def main():
    # 0. Setup Ollama if on Kaggle
    start_ollama_on_kaggle()
    
    # 1. Setup Environment
    install_dependencies()
    
    # Load GEMINI_API_KEY from Kaggle Secrets if available
    try:
        from kaggle_secrets import UserSecretsClient
        user_secrets = UserSecretsClient()
        gemini_key = user_secrets.get_secret("GEMINI_API_KEY")
        if gemini_key:
            os.environ["GEMINI_API_KEY"] = gemini_key
            logging.info("Successfully loaded GEMINI_API_KEY from Kaggle Secrets.")
    except Exception as e:
        logging.info("Kaggle Secrets not set or not running in Kaggle environment. Defaulting to standard environment variables.")
    
    # Add current workspace to python search path
    workspace_path = os.getcwd()
    if workspace_path not in sys.path:
        sys.path.insert(0, workspace_path)
        
    from model.train_hymaf import HyMAFPipeline
    
    # 2. Configure for VN30 and resolve Kaggle dataset directory mapping
    market = "VN30"
    price_f, volume_f, news_f = resolve_kaggle_paths(market)
    
    # Initialize pipeline
    pipeline = HyMAFPipeline(
        market_name=market, 
        lang="vi",
        train_start="2018-01-01",
        train_end="2023-12-31",
        test_start="2024-01-01",
        test_end="2025-12-31"
    )
    
    # Override with resolved paths
    pipeline.price_path = price_f
    pipeline.volume_path = volume_f
    pipeline.news_path = news_f
    
    # 3. Execute training & backtesting pipeline
    logging.info("=== STARTING HYMAF TRAINING PIPELINE ===")
    pipeline.load_data()
    
    # Train (you can increase total_timesteps on Kaggle GPU)
    timesteps = int(os.environ.get("HYMAF_TIMESTEPS", 100000))
    logging.info(f"Training for {timesteps} timesteps...")
    pipeline.run_training_pipeline(total_timesteps=timesteps)
    
    # Ablation Evaluation (A1, A2, A3)
    logging.info("=== STARTING ABLATION EVALUATION ===")
    pipeline.run_ablation_evaluation()
    
    # Summary of results
    summary_path = f"data/results/{market.lower()}_ablation_summary.xlsx"
    if os.path.exists(summary_path):
        df_sum = pd.read_excel(summary_path)
        logging.info("====================================================")
        logging.info("Ablation Study Summary Metrics (Test Period):")
        logging.info(f"\n{df_sum.to_string(index=False)}")
        logging.info("====================================================")
        logging.info(f"All output assets (Excel reports and charts) are saved in data/results/")
    else:
        logging.warning("Execution completed but ablation summary file was not written.")

if __name__ == "__main__":
    main()
