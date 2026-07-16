import os
import logging
import numpy as np
import pandas as pd
import torch
from datetime import datetime
from model.debate_regime import FinDebateSystem
from model.reward_shaping import PotentialFunctionManager, ShapedRewardCalculator
from model.hierarchical_marl import (
    HighLevelPortfolioEnv,
    LowLevelSectorEnv,
    RegimeConditionalSectorAgent,
    train_hierarchical_system
)
from model.sparsemax import sparsemax_numpy

def calculate_mcc_signals(price_df, regime_df, window=40, forward_days=5, kappa=10.0, threshold=0.0):
    """
    Calibrates global confidence and sector-specific confidence in regime_df 
    using rolling correlation with realized future returns, preventing look-ahead bias.
    Naps MCC values directly into 'confidence' and 'sector_outlook' columns.
    """
    import pandas as pd
    import numpy as np
    import json
    from scipy.stats import pearsonr
    
    calib_df = regime_df.copy()
    
    # Sector mapping
    sectors = ["Financials", "RealEstate", "Materials", "Consumer", "Tech"]
    sector_columns = {
        "Financials": ["ACB", "BID", "CTG", "HDB", "MBB", "MSB", "SHB", "SSB", "STB", "TCB", "TPB", "VCB", "VIB", "VPB", "BVH"],
        "RealEstate": ["BCM", "VHM", "VIC", "VRE"],
        "Materials": ["GAS", "GVR", "HPG", "PLX"],
        "Consumer": ["VNM", "MSN", "SAB", "MWG"],
        "Tech": ["FPT"]
    }
    
    # Compute sector prices
    df_sec_prices = pd.DataFrame(index=price_df.index)
    for sector, tickers in sector_columns.items():
        avail = [t for t in tickers if t in price_df.columns]
        df_sec_prices[sector] = price_df[avail].mean(axis=1) if avail else 1.0
    df_sec_prices = df_sec_prices.bfill().ffill()
    
    # Compute market price (average of sectors)
    df_market_price = df_sec_prices.mean(axis=1)
    
    # Compute realized forward returns
    df_fwd_rets = df_sec_prices.pct_change(periods=forward_days).shift(-forward_days)
    df_market_fwd_rets = df_market_price.pct_change(periods=forward_days).shift(-forward_days)
    
    def sigmoid(x):
        return 1.0 / (1.0 + np.exp(-x))
        
    for idx, t in enumerate(calib_df.index):
        if idx < window + forward_days:
            # Fallback to default moderate confidence
            calib_df.loc[t, 'confidence'] = 0.60
            
            # Extract sector_outlook and set sector-specific confidences to fallback
            sector_outlook_val = calib_df.loc[t, 'sector_outlook']
            if isinstance(sector_outlook_val, str):
                try:
                    sector_outlook_dict = json.loads(sector_outlook_val.replace("'", '"'))
                except Exception:
                    sector_outlook_dict = {}
            elif isinstance(sector_outlook_val, dict):
                sector_outlook_dict = sector_outlook_val
            else:
                sector_outlook_dict = {}
                
            updated_outlook = {}
            for s in sectors:
                orig_data = sector_outlook_dict.get(s.lower(), {"regime": "sideways", "confidence": 0.50, "score": 0.0})
                if not isinstance(orig_data, dict):
                    orig_data = {"regime": "sideways", "confidence": 0.50, "score": 0.0}
                orig_data["confidence"] = 0.60
                updated_outlook[s.lower()] = orig_data
            calib_df.at[t, 'sector_outlook'] = updated_outlook
            continue
            
        # Define rolling history window index (strictly backward: up to t - forward_days)
        hist_dates = calib_df.index[idx - window - forward_days : idx - forward_days]
        
        # 1. Global MCC
        regime_vals = []
        for hd in hist_dates:
            reg_str = str(calib_df.loc[hd, 'regime']).lower()
            val = 0.0
            if "bull" in reg_str: val = 1.0
            elif "bear" in reg_str: val = -1.0
            elif "vol" in reg_str or "high" in reg_str: val = -0.5
            regime_vals.append(val)
            
        market_rets = df_market_fwd_rets.loc[hist_dates].values
        
        if np.std(regime_vals) > 1e-6 and np.std(market_rets) > 1e-6:
            r_global, _ = pearsonr(regime_vals, market_rets)
        else:
            r_global = 0.0
            
        global_mcc = 0.15 + (0.85 - 0.15) * sigmoid(kappa * (r_global - threshold))
        calib_df.loc[t, 'confidence'] = global_mcc
        
        # 2. Sector MCCs
        sector_outlook_val = calib_df.loc[t, 'sector_outlook']
        if isinstance(sector_outlook_val, str):
            try:
                sector_outlook_dict = json.loads(sector_outlook_val.replace("'", '"'))
            except Exception:
                sector_outlook_dict = {}
        elif isinstance(sector_outlook_val, dict):
            sector_outlook_dict = sector_outlook_val
        else:
            sector_outlook_dict = {}
            
        updated_outlook = {}
        for s in sectors:
            # Extract outlook scores in history
            outlooks = []
            for hd in hist_dates:
                hd_outlook_val = calib_df.loc[hd, 'sector_outlook']
                if isinstance(hd_outlook_val, str):
                    try:
                        hd_dict = json.loads(hd_outlook_val.replace("'", '"'))
                    except Exception:
                        hd_dict = {}
                elif isinstance(hd_outlook_val, dict):
                    hd_dict = hd_outlook_val
                else:
                    hd_dict = {}
                
                sec_data = hd_dict.get(s.lower(), 0.0)
                if isinstance(sec_data, dict):
                    score_val = float(sec_data.get("score", 0.0))
                else:
                    score_val = float(sec_data) if sec_data is not None else 0.0
                outlooks.append(score_val)
                
            sec_rets = df_fwd_rets.loc[hist_dates, s].values
            
            if np.std(outlooks) > 1e-6 and np.std(sec_rets) > 1e-6:
                r_sec, _ = pearsonr(outlooks, sec_rets)
            else:
                r_sec = 0.0
                
            sec_mcc = 0.15 + (0.85 - 0.15) * sigmoid(kappa * (r_sec - threshold))
            
            # Update sector outlook confidence
            orig_data = sector_outlook_dict.get(s.lower(), {"regime": "sideways", "confidence": 0.50, "score": 0.0})
            if not isinstance(orig_data, dict):
                orig_data = {"regime": "sideways", "confidence": 0.50, "score": 0.0}
            orig_data["confidence"] = sec_mcc
            updated_outlook[s.lower()] = orig_data
            
        calib_df.at[t, 'sector_outlook'] = updated_outlook
        
    return calib_df

def calculate_single_step_mcc(idx, current_date, daily_regimes, daily_outlooks, mcc_fwd_rets, mcc_market_fwd_rets, window=40, forward_days=5, kappa=10.0, threshold=0.0):
    """
    Computes MCC for a single step (current_date) using precalculated returns and pre-filled daily lists.
    Avoids expensive O(T^2) reindexing and limits loop JSON parsing overhead.
    """
    import numpy as np
    import json
    from scipy.stats import pearsonr
    
    # Sector mapping
    sectors = ["Financials", "RealEstate", "Materials", "Consumer", "Tech"]
    
    # Check if we have enough history
    if idx < window + forward_days:
        # Fallback to moderate default confidence
        updated_outlook = {}
        sector_outlook_val = daily_outlooks[idx]
        if isinstance(sector_outlook_val, str):
            try:
                sector_outlook_dict = json.loads(sector_outlook_val.replace("'", '"'))
            except Exception:
                sector_outlook_dict = {}
        elif isinstance(sector_outlook_val, dict):
            sector_outlook_dict = sector_outlook_val
        else:
            sector_outlook_dict = {}
            
        for s in sectors:
            orig_data = sector_outlook_dict.get(s.lower(), {"regime": "sideways", "confidence": 0.50, "score": 0.0})
            if not isinstance(orig_data, dict):
                orig_data = {"regime": "sideways", "confidence": 0.50, "score": 0.0}
            orig_data["confidence"] = 0.60
            updated_outlook[s.lower()] = orig_data
            
        return 0.60, updated_outlook

    # Get index window (strictly backward: up to idx - forward_days)
    start_idx = idx - window - forward_days
    end_idx = idx - forward_days
    
    # 1. Global MCC
    regime_vals = []
    for r in daily_regimes[start_idx : end_idx]:
        r_str = str(r).lower()
        val = 0.0
        if "bull" in r_str: val = 1.0
        elif "bear" in r_str: val = -1.0
        elif "vol" in r_str or "high" in r_str: val = -0.5
        regime_vals.append(val)
        
    market_rets = mcc_market_fwd_rets.values[start_idx : end_idx]
    
    def sigmoid(x):
        return 1.0 / (1.0 + np.exp(-x))
        
    if np.std(regime_vals) > 1e-6 and np.std(market_rets) > 1e-6:
        r_global, _ = pearsonr(regime_vals, market_rets)
    else:
        r_global = 0.0
        
    global_mcc = 0.15 + (0.85 - 0.15) * sigmoid(kappa * (r_global - threshold))
    
    # 2. Sector MCCs
    sector_outlook_val = daily_outlooks[idx]
    if isinstance(sector_outlook_val, str):
        try:
            sector_outlook_dict = json.loads(sector_outlook_val.replace("'", '"'))
        except Exception:
            sector_outlook_dict = {}
    elif isinstance(sector_outlook_val, dict):
        sector_outlook_dict = sector_outlook_val
    else:
        sector_outlook_dict = {}
        
    hist_outlooks = []
    for out in daily_outlooks[start_idx : end_idx]:
        if isinstance(out, str):
            try:
                out_dict = json.loads(out.replace("'", '"'))
            except Exception:
                out_dict = {}
        elif isinstance(out, dict):
            out_dict = out
        else:
            out_dict = {}
        hist_outlooks.append(out_dict)
        
    updated_outlook = {}
    for s in sectors:
        outlooks = []
        for o in hist_outlooks:
            if isinstance(o, dict):
                sec_data = o.get(s.lower(), 0.0)
                if isinstance(sec_data, dict):
                    score_val = float(sec_data.get("score", 0.0))
                else:
                    score_val = float(sec_data) if sec_data is not None else 0.0
            else:
                score_val = 0.0
            outlooks.append(score_val)
        sec_rets = mcc_fwd_rets[s].values[start_idx : end_idx]
        
        if np.std(outlooks) > 1e-6 and np.std(sec_rets) > 1e-6:
            r_sec, _ = pearsonr(outlooks, sec_rets)
        else:
            r_sec = 0.0
            
        sec_mcc = 0.15 + (0.85 - 0.15) * sigmoid(kappa * (r_sec - threshold))
        
        orig_data = sector_outlook_dict.get(s.lower(), {"regime": "sideways", "confidence": 0.50, "score": 0.0})
        if not isinstance(orig_data, dict):
            orig_data = {"regime": "sideways", "confidence": 0.50, "score": 0.0}
        orig_data["confidence"] = sec_mcc
        updated_outlook[s.lower()] = orig_data
        
    return global_mcc, updated_outlook


def compute_multi_factor_momentum(price_df, volume_df, t, tickers):
    """
    Calculates multi-horizon cross-sectional z-score normalized momentum score for tickers in a sector.
    """
    rs_vals = []
    vol_ratio_vals = []
    volatility_vals = []
    
    for tick in tickers:
        price_col = f"{tick}.VN" if f"{tick}.VN" in price_df.columns else tick
        vol_col = f"{tick}.VN" if f"{tick}.VN" in volume_df.columns else tick
        
        # Multi-horizon return calculation (5, 10, 20 steps)
        p_t = float(price_df[price_col].iloc[t])
        p_5 = float(price_df[price_col].iloc[max(0, t-5)])
        p_10 = float(price_df[price_col].iloc[max(0, t-10)])
        p_20 = float(price_df[price_col].iloc[max(0, t-20)])
        
        ret_5 = (p_t - p_5) / (p_5 + 1e-9)
        ret_10 = (p_t - p_10) / (p_10 + 1e-9)
        ret_20 = (p_t - p_20) / (p_20 + 1e-9)
        
        rs = 0.5 * ret_5 + 0.3 * ret_10 + 0.2 * ret_20
        rs_vals.append(rs)
        
        # Volume ratio: Current Vol / Avg 20 Vol
        vol_slice = volume_df[vol_col].iloc[max(0, t-20):t+1].values
        avg_vol = np.mean(vol_slice) if len(vol_slice) > 0 else 1.0
        curr_vol = float(volume_df[vol_col].iloc[t])
        vol_ratio = curr_vol / (avg_vol + 1e-9)
        vol_ratio_vals.append(vol_ratio)
        
        # Volatility: Std of price over last 20 days
        price_slice = price_df[price_col].iloc[max(0, t-20):t+1].values
        std_price = np.std(price_slice) if len(price_slice) > 1 else 0.0
        avg_price = np.mean(price_slice) if len(price_slice) > 0 else 1.0
        coef_volatility = std_price / (avg_price + 1e-9)
        volatility_vals.append(coef_volatility)
        
    rs_vals = np.array(rs_vals, dtype=np.float32)
    vol_ratio_vals = np.array(vol_ratio_vals, dtype=np.float32)
    volatility_vals = np.array(volatility_vals, dtype=np.float32)
    
    def z_score(arr):
        std = np.std(arr)
        if std < 1e-8:
            return np.zeros_like(arr)
        return (arr - np.mean(arr)) / std
        
    z_rs = z_score(rs_vals)
    z_vol_ratio = z_score(vol_ratio_vals)
    z_volatility = z_score(volatility_vals)
    
    # Final Multi-factor Momentum Score
    mom_scores = 0.5 * z_rs + 0.3 * z_vol_ratio - 0.2 * z_volatility
    
    mom_dict = {tickers[i]: float(mom_scores[i]) for i in range(len(tickers))}
    return mom_dict

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# --- Macro Policy Context Almanac (2018-2025) ---
VIETNAM_MACRO_ALMANAC = {
    "2018": "Vietnam GDP growth is strong at 7.08%. Inflation is controlled under 4%. USD/VND exchange rate remains stable. Trade surplus is active.",
    "2019": "GDP growth is high at 7.02%. Strong FDI inflows due to US-China trade diversion. Monetary policy remains stable and accommodative.",
    "2020": "COVID-19 pandemic starts. Vietnam controls the virus effectively, GDP grows 2.91%, one of the few positive in the world. Interest rates are cut to support recovery.",
    "2021": "Delta wave causes lockdowns. GDP grows 2.58%. Cheap money and low interest rates fuel property and stock market booms.",
    "2022": "Post-pandemic reopening, GDP rebounds strongly to 8.02%. Corporate bond tightening and SCB/Vạn Thịnh Phát event cause liquidity squeeze. SBV raises rates.",
    "2023": "Real estate debt crisis continues. SBV cuts interest rates 4 times to support growth. GDP grows 5.05%. Export demands remain weak.",
    "2024-01": "State Bank of Vietnam continues low interest rate policy. Real Estate market freezes but shows signs of policy support preparations.",
    "2024-02": "SBV maintains flexible monetary policy. Positive credit growth targets. Real Estate developers face liquidity challenges but restructuring policies are underway.",
    "2024-03": "SBV absorbs bills to stabilize VND exchange rate. PM urges commercial banks to speed up 120 trillion VND social housing credit package.",
    "2024-04": "Government intensifies legal clearance of real estate projects (Resolution 33/2024). Positive signs in property transactions. Tech sector benefits from stable demand.",
    "2024-05": "CPI inflation remains under control. High interest rate differentials keep VND under pressure. Government pushes public investment in infrastructure, benefiting Materials sector.",
    "2024-06": "GDP Q2 growth exceeds expectations at 6.93%. Strong recovery in manufacturing and exports. Consumer demand showing recovery signs.",
    "2024-07": "Preparation for three key laws (Land Law, Housing Law, Real Estate Business Law) to take official effect in August. Positive outlook for Real Estate sector.",
    "2024-08": "Land Law 2024 officially takes effect on August 1st. Legal gridlock for property projects starts to ease, boosting market confidence. Steel and construction material demand rises.",
    "2024-09": "Exchange rate pressure cools down as Fed cuts rates. Banks report stable credit growth. Tech sector continues steady revenue growth.",
    "2024-10": "Prime Minister demands speed up of credit expansion. Real Estate transactions improve. Consumer retail growth rises.",
    "2024-11": "FDI inflows remain strong. Materials sector experiences strong domestic demand due to public infrastructure projects. Corporate bond market stabilizes.",
    "2024-12": "Vietnam full-year GDP growth reaches 6.5%. Interest rates stable. Banking system reports solid profit growth.",
    "2025-01": "2025 begins with positive macro sentiments. Interest rates remain accommodative. Real estate market shows steady recovery, especially in urban areas.",
    "2025-02": "Credit growth target set at 15%. Industrial production continues expansion. Consumer sentiment is strong.",
    "2025-03": "Stable exchange rates and controlled inflation. Materials and energy sectors show positive performance. Tech sector experiences strong growth in digital transformation services.",
    "2025-04": "Government reviews Q1 growth. Infrastructure investments accelerated. Real estate sector shows healthy transaction volumes.",
    "2025-05": "CPI under target limit. Retail sales show double-digit growth, boosting Consumer sector. Banking liquidity remains abundant.",
    "2025-06": "Q2 GDP growth remains robust. High FDI implementation. Steel and building materials continue recovery.",
    "2025-07": "Monetary policy remains supportive. Real estate legal framework fully operational, accelerating project supply.",
    "2025-08": "Stable macroeconomic indicators. Banking sector benefits from lower non-performing loan pressure. Export sectors thrive.",
    "2025-09": "Exchange rate stability maintained. Public investment targets 95% execution. High demand for industrial real estate.",
    "2025-10": "Q3 growth indicators reflect strong domestic consumption. Tech firms report high contract values.",
    "2025-11": "Favorable global and domestic trade environment. Infrastructure materials demand peaks.",
    "2025-12": "2025 GDP target achieved. Accommodation rates expected to continue. Financial sector records improved margins."
}

def cross_sectional_zscore(df):
    """
    Applies cross-sectional z-score normalization along columns for each date (row-wise).
    Ensures relative strength is scale-invariant and compared only within the sector.
    """
    row_mean = df.mean(axis=1)
    row_std = df.std(axis=1)
    row_std = row_std.replace(0.0, 1e-15)
    normalized_df = df.sub(row_mean, axis=0).div(row_std, axis=0)
    return normalized_df.fillna(0.0)

# --- Technical Indicator Helper Functions ---
def compute_rsi(series, period=14):
    delta = series.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
    rs = gain / (loss + 1e-9)
    return 100 - (100 / (1 + rs))

def compute_macd(series, fast=12, slow=26, signal=9):
    ema_fast = series.ewm(span=fast, adjust=False).mean()
    ema_slow = series.ewm(span=slow, adjust=False).mean()
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    return macd_line, signal_line

def compute_bollinger_bands(series, period=20, num_std=2):
    sma = series.rolling(window=period).mean()
    std = series.rolling(window=period).std()
    upper = sma + num_std * std
    lower = sma - num_std * std
    return sma, upper, lower

def compute_realized_volatility(series, period=20):
    log_returns = np.log(series / series.shift(1))
    return log_returns.rolling(window=period).std() * np.sqrt(252)

# --- Lexicon-Based Sentiment Fallback for Robustness ---
VI_POS = ["tăng", "lãi", "vượt", "kỷ lục", "khả quan", "mua", "tích cực", "hồi phục", "đạt", "thu hút", "phát triển", "cao", "tăng trưởng"]
VI_NEG = ["giảm", "lỗ", "giảm sút", "cảnh báo", "kém", "bán", "tiêu cực", "ảnh hưởng", "sụt giảm", "thấp", "khó khăn", "truy thu"]

EN_POS = ["increase", "profit", "gain", "growth", "positive", "buy", "record", "exceed", "bull", "recover", "upward"]
EN_NEG = ["decrease", "loss", "decline", "negative", "sell", "warn", "drop", "bear", "crisis", "downward", "difficult"]

def calculate_lexicon_sentiment(text, lang="vi"):
    if not isinstance(text, str):
        return 0.0
    text_lower = text.lower()
    pos_words = VI_POS if lang == "vi" else EN_POS
    neg_words = VI_NEG if lang == "vi" else EN_NEG
    
    pos_count = sum(text_lower.count(w) for w in pos_words)
    neg_count = sum(text_lower.count(w) for w in neg_words)
    
    total = pos_count + neg_count
    if total == 0:
        return 0.0
    return (pos_count - neg_count) / total

def process_sentiment_matrix(news_excel_path, dates, tickers, lang="vi"):
    """
    Generates a daily sentiment matrix for all tickers from the merged news Excel workbook.
    """
    logging.info(f"Processing sentiment matrix from {news_excel_path}...")
    sentiment_data = {t: pd.Series(0.0, index=dates) for t in tickers}
    
    if not os.path.exists(news_excel_path):
        logging.warning(f"News Excel {news_excel_path} not found! Using mock zero sentiments.")
        return pd.DataFrame(sentiment_data, index=dates)
        
    try:
        xls = pd.ExcelFile(news_excel_path)
        
        # Build a set of trading days for fast lookup
        trading_days = sorted(dates)
        trading_days_set = set(trading_days)
        
        def get_next_trading_day(d):
            """Map a non-trading day (weekend/holiday) to the next available trading day."""
            if d in trading_days_set:
                return d
            # Search forward for the next trading day
            for offset in range(1, 10):  # Max 10 days forward (covers long holidays like Tet)
                candidate = d + pd.Timedelta(days=offset)
                if candidate in trading_days_set:
                    return candidate
            return None  # No trading day found within 10 days
        
        for ticker in tickers:
            clean_ticker = ticker.split(".")[0]
            if clean_ticker in xls.sheet_names:
                df_sheet = pd.read_excel(xls, sheet_name=clean_ticker)
                if df_sheet.empty or "Text" not in df_sheet.columns or "Date" not in df_sheet.columns:
                    continue
                
                # Compute sentiment for each article
                df_sheet["Score"] = df_sheet["Text"].apply(lambda x: calculate_lexicon_sentiment(x, lang))
                df_sheet["Date"] = pd.to_datetime(df_sheet["Date"])
                
                # Map each article's date to its effective trading day
                # Weekend/holiday articles roll forward to the next trading day
                df_sheet["TradingDate"] = df_sheet["Date"].apply(get_next_trading_day)
                df_sheet = df_sheet.dropna(subset=["TradingDate"])
                
                # Group by effective trading day and calculate mean sentiment
                daily_mean = df_sheet.groupby("TradingDate")["Score"].mean()
                
                # Assign to sentiment matrix
                for d in daily_mean.index:
                    if d in sentiment_data[ticker].index:
                        sentiment_data[ticker].loc[d] = daily_mean.loc[d]
                        
        df_sent = pd.DataFrame(sentiment_data, index=dates)
        # Forward-fill then back-fill to handle days with no news at all
        # (uses the most recent available sentiment as a decay proxy)
        df_sent = df_sent.ffill().bfill()
        df_sent = df_sent.fillna(0.0)
        return df_sent
    except Exception as e:
        logging.error(f"Error processing sentiment matrix: {e}. Defaulting to zero matrix.")
        return pd.DataFrame(0.0, index=dates, columns=tickers)

# --- Full System Orchestrator ---

class HyMAFPipeline:
    def __init__(self, market_name="VN30", lang="vi", train_start="2018-01-01", train_end="2023-12-31", test_start="2024-01-01", test_end="2025-12-31",
                 ema_alpha=0.3, allocation_inertia_beta=0.25, high_level_activation="sparsemax",
                 tilt_budget_max=0.30, rebalance_threshold=0.05, conviction_threshold=0.60, feature_set="extended",
                 obs_include_momentum=True, obs_include_relative_strength=True, obs_include_volatility=True,
                 obs_include_breadth=True, obs_include_llm_outlook=True, lambda_turnover=0.0025):
        self.market_name = market_name
        self.lang = lang
        self.train_start = train_start
        self.train_end = train_end
        self.test_start = test_start
        self.test_end = test_end
        self.ema_alpha = ema_alpha
        self.allocation_inertia_beta = allocation_inertia_beta
        self.inertia_base = allocation_inertia_beta
        self.high_level_activation = high_level_activation
        self.tilt_budget_max = tilt_budget_max
        self.tilt_budget_base = tilt_budget_max
        self.rebalance_threshold = rebalance_threshold
        self.threshold_base = rebalance_threshold
        self.conviction_threshold = conviction_threshold
        self.feature_set = feature_set
        
        self.obs_include_momentum = obs_include_momentum
        self.obs_include_relative_strength = obs_include_relative_strength
        self.obs_include_volatility = obs_include_volatility
        self.obs_include_breadth = obs_include_breadth
        self.obs_include_llm_outlook = obs_include_llm_outlook
        self.lambda_turnover = lambda_turnover
        
        self.price_path = f"data/prices/{market_name.lower()}_prices_raw.xlsx"
        self.volume_path = f"data/prices/{market_name.lower()}_volume_raw.xlsx"
        self.news_path = f"data/news/{market_name.lower()}_news_full.xlsx"
        
        self.debate_system = FinDebateSystem()
        self.pm = PotentialFunctionManager(gamma=0.99)
        self.src = ShapedRewardCalculator(self.pm, lambda_turnover=self.lambda_turnover)
        
        # Centralized sector column definitions based on market to avoid training/testing mismatches
        if self.market_name.upper() == "VN30":
            self.sector_columns = {
                "Financials": ["ACB", "BID", "CTG", "HDB", "MBB", "MSB", "SHB", "SSB", "STB", "TCB", "TPB", "VCB", "VIB", "VPB", "BVH"],
                "RealEstate": ["BCM", "VHM", "VIC", "VRE"],
                "Materials": ["GAS", "GVR", "HPG", "PLX"],
                "Consumer": ["MSN", "MWG", "POW", "SAB", "VJC", "VNM"],
                "Tech": ["FPT"]
            }
        else: # Default/SET50 constituents
            self.sector_columns = {
                "Financials": ["BBL", "KBANK", "SCB", "KTB", "BAY", "TISCO", "KKP", "TMB", "AEONTS", "MTC", "SAWAD", "KTC"],
                "RealEstate": ["CPN", "LH", "WHA", "AP", "SPALI", "AMATA", "QH", "SIRI", "ORI"],
                "Materials": ["PTT", "PTTEP", "TOP", "BANPU", "IVL", "SCC", "GPSC", "EGCO", "GULF", "BGRIM"],
                "Consumer": ["CPALL", "MINT", "TU", "CBG", "BDMS", "BUMRUNGARD", "AOT", "CENTEL", "HMPRO"],
                "Tech": ["ADVANC", "TRUE", "INTUCH"]
            }

    def load_data(self):
        """
        Loads technical prices, volumes, and calculates sentiment matrices.
        """
        logging.info("Loading market price and volume data...")
        if not os.path.exists(self.price_path):
            raise FileNotFoundError(f"Missing price data file: {self.price_path}")
            
        self.price_df = pd.read_excel(self.price_path, index_col=0)
        self.price_df.index = pd.to_datetime(self.price_df.index)
        
        self.volume_df = pd.read_excel(self.volume_path, index_col=0)
        self.volume_df.index = pd.to_datetime(self.volume_df.index)
        
        tickers = self.price_df.columns.tolist()
        dates = self.price_df.index
        
        # Load and compute sentiment scores
        self.sentiment_df = process_sentiment_matrix(self.news_path, dates, tickers, self.lang)
        
        # Compute market index Close proxy
        index_close = self.price_df.mean(axis=1)
        
        # Calculate technical indicators
        ma20, upper_bb, lower_bb = compute_bollinger_bands(index_close, 20)
        ma50 = index_close.rolling(window=50).mean()
        rsi = compute_rsi(index_close, 14)
        macd, signal = compute_macd(index_close, 12, 26, 9)
        volatility = compute_realized_volatility(index_close, 20)
        
        # Calculate Money Flow and Volume Spike proxies
        index_volume = self.volume_df.mean(axis=1)
        rolling_vol_mean = index_volume.rolling(window=20).mean()
        volume_spike = index_volume / (rolling_vol_mean + 1e-9)
        
        price_change = index_close.pct_change()
        vpt = (price_change * index_volume).rolling(window=20).mean()
        money_flow = vpt / (rolling_vol_mean + 1e-9)
        
        self.market_indicators_df = pd.DataFrame({
            "Close": index_close,
            "MA20": ma20,
            "MA50": ma50,
            "RSI": rsi,
            "MACD": macd,
            "Signal": signal,
            "Upper_BB": upper_bb,
            "Lower_BB": lower_bb,
            "Volatility": volatility,
            "Volume_Spike": volume_spike,
            "Money_Flow": money_flow
        }, index=self.price_df.index).bfill().ffill()
        
        # Precompute extended technical indicators for the entire asset universe
        if self.feature_set == "extended":
            logging.info("Precomputing extended technical indicators for the entire universe...")
            rsi_dict = {}
            for col in self.price_df.columns:
                delta = self.price_df[col].diff()
                up = delta.clip(lower=0)
                down = -delta.clip(upper=0)
                ema_up = up.ewm(com=13, adjust=False).mean()
                ema_down = down.ewm(com=13, adjust=False).mean()
                rs = ema_up / (ema_down + 1e-15)
                rsi_dict[col] = 100 - (100 / (1 + rs))
            raw_rsi = pd.DataFrame(rsi_dict, index=self.price_df.index).fillna(50.0)
            
            ma_20 = self.price_df.rolling(window=20, min_periods=1).mean()
            raw_ma_dev = ((self.price_df - ma_20) / (ma_20 + 1e-15)).fillna(0.0)
            
            ret_5 = self.price_df.pct_change(periods=5).fillna(0.0)
            ret_10 = self.price_df.pct_change(periods=10).fillna(0.0)
            ret_20 = self.price_df.pct_change(periods=20).fillna(0.0)
            raw_mom = 0.5 * ret_5 + 0.3 * ret_10 + 0.2 * ret_20
            
            vol_ma20 = self.volume_df.rolling(window=20, min_periods=1).mean()
            raw_vol_spike = (self.volume_df / (vol_ma20 + 1e-15)).fillna(1.0)
            
            # Within-Sector Cross-Sectional Normalization
            self.rsi_df = pd.DataFrame(index=self.price_df.index)
            self.ma_dev_df = pd.DataFrame(index=self.price_df.index)
            self.mom_df = pd.DataFrame(index=self.price_df.index)
            self.vol_spike_df = pd.DataFrame(index=self.price_df.index)
            
            for sector, tickers in self.sector_columns.items():
                selected = [t for t in self.price_df.columns if t.split(".")[0] in tickers]
                if selected:
                    self.rsi_df[selected] = cross_sectional_zscore(raw_rsi[selected])
                    self.ma_dev_df[selected] = cross_sectional_zscore(raw_ma_dev[selected])
                    self.mom_df[selected] = cross_sectional_zscore(raw_mom[selected])
                    self.vol_spike_df[selected] = cross_sectional_zscore(raw_vol_spike[selected])
        
        # Save technical indicators to data directory for inspection
        indicators_path = f"data/prices/{self.market_name.lower()}_technical_indicators.xlsx"
        os.makedirs(os.path.dirname(indicators_path), exist_ok=True)
        self.market_indicators_df.to_excel(indicators_path)
        logging.info(f"Saved processed technical indicators to: {indicators_path}")
        logging.info("Data loaded successfully.")

    def run_training_pipeline(self, total_timesteps=20000):
        """
        Splits data into train/test, pre-runs LLM debates, and trains hierarchical MARL.
        """
        import json
        dates = self.price_df.index
        train_mask = (dates >= self.train_start) & (dates <= self.train_end)
        
        self.train_prices = self.price_df[train_mask]
        self.train_sentiments = self.sentiment_df[train_mask]
        
        # 1. Run LLM debate for train period to establish Regime context
        cache_dir = "data/cache"
        os.makedirs(cache_dir, exist_ok=True)
        cache_path = os.path.join(cache_dir, "llm_debate_cache.json")
        debate_cache = {}
        if os.path.exists(cache_path):
            try:
                with open(cache_path, "r", encoding="utf-8") as f:
                    debate_cache = json.load(f)
                logging.info(f"Loaded LLM Debate Cache with {len(debate_cache)} keys.")
            except Exception as e:
                logging.warning(f"Failed to load debate cache: {e}")

        logging.info("Running LLM Regime Debate System on train period (weekly sampling)...")
        regime_list = []
        regime_dates = []
        
        # Simple sampling rate: every 21 days (monthly)
        for i in range(0, len(self.train_prices), 21):
            d = self.train_prices.index[i]
            date_str = d.strftime('%Y-%m-%d')
            
            # Check cache first
            if date_str in debate_cache:
                debate_result = debate_cache[date_str]
            else:
                ind_row = self.market_indicators_df.loc[d]
                
                # Extract dynamic macro context
                month_key = d.strftime('%Y-%m')
                year_key = d.strftime('%Y')
                macro_info = VIETNAM_MACRO_ALMANAC.get(month_key, VIETNAM_MACRO_ALMANAC.get(year_key, "Vietnam stable macroeconomic indicators, interest rates and GDP steady."))
                macro_prompt = f"Vietnam Macro Policy Context: {macro_info}"
                
                # Extract technical & sentiment lookback history (last 5 days)
                sent_history = []
                tech_history = []
                for hist_idx in range(max(0, i - 4), i + 1):
                    hist_date = self.train_prices.index[hist_idx]
                    hist_ind = self.market_indicators_df.loc[hist_date]
                    hist_sent_avg = float(self.train_sentiments.iloc[hist_idx].mean())
                    
                    sent_history.append(f"- {hist_date.strftime('%Y-%m-%d')}: Avg News Sentiment: {hist_sent_avg:.2f}")
                    tech_history.append(
                        f"- {hist_date.strftime('%Y-%m-%d')}: Close Proxy: {hist_ind['Close']:.2f} | RSI(14): {hist_ind['RSI']:.2f} | MA20: {hist_ind['MA20']:.2f} | Volatility: {hist_ind['Volatility']*100:.2f}%"
                    )
                
                sent_prompt = f"Average News Sentiment History (Last 5 days):\n" + "\n".join(sent_history)
                tech_prompt = f"Price and Technical indicators History (Last 5 days):\n" + "\n".join(tech_history)
                
                # Debate consensus
                debate_result = self.debate_system.run_debate(macro_prompt, sent_prompt, tech_prompt)
                
                # Update cache
                debate_cache[date_str] = debate_result
                with open(cache_path, "w", encoding="utf-8") as f:
                    json.dump(debate_cache, f, ensure_ascii=False, indent=2)
            
            regime_list.append(debate_result)
            regime_dates.append(d)
            
        # Reconstruct daily regime dataframe
        df_debate_raw = pd.DataFrame(regime_list, index=regime_dates)
        self.df_debate_raw_train = df_debate_raw
        self.train_regimes = df_debate_raw.reindex(self.train_prices.index, method='ffill').bfill()
        
        # Calibrate train_regimes using MCC
        logging.info("Calibrating LLM signals in training data using Market-Calibrated Confidence (MCC)...")
        self.train_regimes = calculate_mcc_signals(self.train_prices, self.train_regimes)
        
        # 2. Train hierarchical PPO / MAPPO system
        logging.info("Starting Hierarchical MARL Training...")
        train_indicators = self.market_indicators_df[train_mask]
        train_volumes = self.volume_df[train_mask]
        self.high_model, self.low_agents = train_hierarchical_system(
            self.train_prices,
            self.train_sentiments,
            self.train_regimes,
            indicators_df=train_indicators,
            total_timesteps=total_timesteps,
            sector_columns=self.sector_columns,
            volume_df=train_volumes,
            feature_set=self.feature_set,
            include_momentum=self.obs_include_momentum,
            include_relative_strength=self.obs_include_relative_strength,
            include_volatility=self.obs_include_volatility,
            include_breadth=self.obs_include_breadth,
            include_llm_outlook=self.obs_include_llm_outlook,
            lambda_turnover=self.lambda_turnover
        )
        
        # Save models
        os.makedirs("data/models", exist_ok=True)
        self.high_model.save(f"data/models/{self.market_name.lower()}_high_ppo")
        for sec, agent in self.low_agents.items():
            torch.save(agent.mappo.actors.state_dict(), f"data/models/{self.market_name.lower()}_{sec.lower()}_actor.pt")
        logging.info("All model checkpoints saved successfully.")

    def run_backtest_simulation(self, config="full"):
        """
        Backtests the trained system on testing data.
        Implements dynamic event-triggers and backward feedback loops.
        """
        logging.info(f"Starting walk-forward backtest simulation on test set ({self.test_start} to {self.test_end}) - Config: {config}...")
        dates = self.price_df.index
        test_mask = (dates >= self.test_start) & (dates <= self.test_end)
        
        test_prices = self.price_df[test_mask]
        test_sentiments = self.sentiment_df[test_mask]
        test_indicators = self.market_indicators_df[test_mask]
        
        # Precompute realized future returns on the entire price_df for 100% mathematical accuracy of MCC online
        sector_columns_mcc = {
            "Financials": ["ACB", "BID", "CTG", "HDB", "MBB", "MSB", "SHB", "SSB", "STB", "TCB", "TPB", "VCB", "VIB", "VPB", "BVH"],
            "RealEstate": ["BCM", "VHM", "VIC", "VRE"],
            "Materials": ["GAS", "GVR", "HPG", "PLX"],
            "Consumer": ["VNM", "MSN", "SAB", "MWG"],
            "Tech": ["FPT"]
        }
        df_sec_prices_mcc = pd.DataFrame(index=self.price_df.index)
        for sector, tickers in sector_columns_mcc.items():
            avail = [t for t in tickers if t in self.price_df.columns]
            df_sec_prices_mcc[sector] = self.price_df[avail].mean(axis=1) if avail else 1.0
        df_sec_prices_mcc = df_sec_prices_mcc.bfill().ffill()
        df_market_price_mcc = df_sec_prices_mcc.mean(axis=1)
        
        mcc_fwd_rets = df_sec_prices_mcc.pct_change(periods=5).shift(-5)
        mcc_market_fwd_rets = df_market_price_mcc.pct_change(periods=5).shift(-5)
        
        # --- Precompute Sector Technical Indicators for Test Set (v9.3) ---
        extended_test_indicators = test_indicators.copy() if test_indicators is not None else pd.DataFrame(index=test_prices.index)
        vn30_close = extended_test_indicators['Close'] if 'Close' in extended_test_indicators.columns else test_prices.mean(axis=1)
        vn30_ret_20d = vn30_close.pct_change(periods=20).fillna(0.0)
        
        for sector, tickers in self.sector_columns.items():
            avail_tickers = [t.split(".")[0] for t in test_prices.columns if t.split(".")[0] in tickers]
            if avail_tickers:
                sec_p = test_prices[avail_tickers].mean(axis=1)
                sec_daily_ret = sec_p.pct_change().fillna(0.0)
                
                # Momentum 20d
                extended_test_indicators[f"{sector.lower()}_mom"] = (sec_p / sec_p.shift(20) - 1.0).fillna(0.0)
                # Volatility 20d
                extended_test_indicators[f"{sector.lower()}_vol"] = sec_daily_ret.rolling(window=20).std().fillna(0.0)
                # Relative Strength 20d vs VN30
                sec_ret_20d = sec_p.pct_change(periods=20).fillna(0.0)
                extended_test_indicators[f"{sector.lower()}_rs"] = sec_ret_20d - vn30_ret_20d
                # Sector Breadth (constituent stocks daily count ratio)
                stock_rets = test_prices[avail_tickers].pct_change().fillna(0.0)
                extended_test_indicators[f"{sector.lower()}_breadth"] = (stock_rets > 0.0).sum(axis=1) / float(len(avail_tickers))
            else:
                extended_test_indicators[f"{sector.lower()}_mom"] = 0.0
                extended_test_indicators[f"{sector.lower()}_vol"] = 0.0
                extended_test_indicators[f"{sector.lower()}_rs"] = 0.0
                extended_test_indicators[f"{sector.lower()}_breadth"] = 0.0
        
        import json
        portfolio_value = 1.0
        portfolio_history = [portfolio_value]
        
        # Initial regime values
        current_regime = "sideways"
        current_confidence = 0.60
        current_sector_outlook = {
            "financials": {"regime": "sideways", "confidence": 0.60, "score": 0.0},
            "materials": {"regime": "sideways", "confidence": 0.60, "score": 0.0},
            "tech": {"regime": "sideways", "confidence": 0.60, "score": 0.0},
            "realestate": {"regime": "sideways", "confidence": 0.60, "score": 0.0},
            "consumer": {"regime": "sideways", "confidence": 0.60, "score": 0.0}
        }
        smoothed_sector_outlook = {
            "financials": 0.0,
            "materials": 0.0,
            "tech": 0.0,
            "realestate": 0.0,
            "consumer": 0.0
        }
        telemetry_records = []
        test_regime_history_list = []
        
        # Load Cache
        cache_dir = "data/cache"
        os.makedirs(cache_dir, exist_ok=True)
        cache_path = os.path.join(cache_dir, "llm_debate_cache.json")
        debate_cache = {}
        if os.path.exists(cache_path):
            try:
                with open(cache_path, "r", encoding="utf-8") as f:
                    debate_cache = json.load(f)
                logging.info(f"Loaded LLM Debate Cache with {len(debate_cache)} keys for backtest.")
            except Exception as e:
                logging.warning(f"Failed to load debate cache: {e}")
                
        # Reconstruct df_debate_raw_train from cache if it is missing
        if not hasattr(self, "df_debate_raw_train"):
            logging.info("Reconstructing training debate history from cache...")
            cached_train_list = []
            cached_train_dates = []
            for date_str, val in debate_cache.items():
                d_val = pd.to_datetime(date_str)
                if d_val < pd.to_datetime(self.test_start):
                    cached_train_list.append(val)
                    cached_train_dates.append(d_val)
            if cached_train_list:
                sorted_indices = np.argsort(cached_train_dates)
                sorted_list = [cached_train_list[i] for i in sorted_indices]
                sorted_dates = [cached_train_dates[i] for i in sorted_indices]
                self.df_debate_raw_train = pd.DataFrame(sorted_list, index=sorted_dates)
            else:
                self.df_debate_raw_train = pd.DataFrame(columns=["regime", "confidence", "sector_outlook"])
        
        # Get daily filled training regimes for fast list-based MCC calculations
        train_daily = self.df_debate_raw_train.reindex(self.price_df.loc[:self.train_end].index, method='ffill').bfill()
        daily_regime_history = list(train_daily['regime'].values)
        daily_sector_outlook_history = list(train_daily['sector_outlook'].values)
        
        rolling_returns = []
        rolling_sharpe = 1.0
        rolling_sharpe_history = [1.0]
        peak_value = 1.0
        self.performance_history_queue = []
        
        # Sector divisions matching training
        sector_columns = self.sector_columns
        
        # Calculate Equal-Weight sector weights (Anchor)
        available_tickers = [c.split(".")[0] for c in self.price_df.columns]
        # Align constituent counts to self.sector_columns
        n_total_stocks = sum(len([t for t in tickers if t in available_tickers]) for tickers in sector_columns.values())
        ew_sector_weights = np.array([
            len([t for t in sector_columns[s] if t in available_tickers]) / max(1, n_total_stocks)
            for s in ["Financials", "RealEstate", "Materials", "Consumer", "Tech"]
        ], dtype=np.float32)
        
        # Track actual held weights for Event-driven Threshold rebalancing
        held_sector_weights = ew_sector_weights.copy()
        
        # Track past weights for recursive observations
        last_sector_weights = ew_sector_weights.copy()
        last_stock_weights = {}
        
        # Track sector and stock weights histories for steps_window=10 observations in V3
        sector_weights_history = [last_sector_weights.copy() for _ in range(len(test_prices))]
        stock_weights_history = {}
        for sector, tickers in sector_columns.items():
            selected_tickers = [tc.split(".")[0] for tc in self.price_df.columns if tc.split(".")[0] in tickers]
            if selected_tickers:
                stock_weights_history[sector] = {
                    tick: [1.0 / len(selected_tickers) for _ in range(len(test_prices))] for tick in selected_tickers
                }
        
        weights_history = []
        
        last_debate_step = -100
        portfolio_value_at_last_debate = 1.0
        last_low_rebalance_step = -100
        
        for t in range(len(test_prices) - 1):
            date_t = test_prices.index[t]
            current_stock_beta = 0.25
            current_stock_threshold = 0.015
            
            # --- Load daily market indicators for dynamic parameter mapping (v9.2) ---
            ind_row = self.market_indicators_df.loc[date_t]
            market_volatility = float(ind_row.get('Volatility', 0.15))
            
            # --- Event-Trigger Mechanism (Intraday alerts) ---
            # Check price jump (> 2 sigma volatility check) or drawdown jump
            prev_mean = float(test_prices.iloc[max(0, t-1)].mean())
            current_mean = float(test_prices.iloc[t].mean())
            price_change = (current_mean - prev_mean) / (prev_mean + 1e-9)
            drawdown = (peak_value - portfolio_value) / peak_value
            
            # Drawdown relative to last debate
            drawdown_since_last_debate = (portfolio_value_at_last_debate - portfolio_value) / (portfolio_value_at_last_debate + 1e-9)
            
            # Apply debate cooldown of 10 trading steps (2 weeks) for normal event triggers
            cooldown_satisfied = (t - last_debate_step) >= 10
            
            # Emergency conditions (by-passes cooldown for immediate portfolio defense)
            is_emergency = (abs(price_change) > 0.05) or (drawdown_since_last_debate > 0.07)
            
            trigger_debate = False
            if is_emergency:
                logging.info(f"EMERGENCY EVENT TRIGGERED: Price change {price_change*100:.2f}% or drawdown since last debate {drawdown_since_last_debate*100:.2f}% breached emergency limits. Bypassing cooldown at {date_t.strftime('%Y-%m-%d')}.")
                trigger_debate = True
            elif cooldown_satisfied:
                if abs(price_change) > 0.025: # Normal price jump trigger
                    logging.info(f"Event-Triggered: Price jump {price_change*100:.2f}% detected at {date_t.strftime('%Y-%m-%d')}.")
                    trigger_debate = True
                elif drawdown_since_last_debate > 0.03: # Normal relative drawdown trigger
                    logging.info(f"Event-Triggered: Drawdown since last debate {drawdown_since_last_debate*100:.2f}% (absolute drawdown {drawdown*100:.2f}%) exceeded threshold at {date_t.strftime('%Y-%m-%d')}.")
                    trigger_debate = True
                
            if trigger_debate or t % 21 == 0: # Trigger monthly or upon event
                last_debate_step = t
                portfolio_value_at_last_debate = portfolio_value
                if config == "full":
                    ind_row = self.market_indicators_df.loc[date_t]
                    # Run debate
                    # 1. Dynamic macro prompt from almanac
                    month_key = date_t.strftime('%Y-%m')
                    year_key = date_t.strftime('%Y')
                    macro_info = VIETNAM_MACRO_ALMANAC.get(month_key, VIETNAM_MACRO_ALMANAC.get(year_key, "Vietnam stable macroeconomic indicators, interest rates and GDP steady."))
                    macro_prompt = f"Vietnam Macro Policy Context: {macro_info}"
                    
                    # 2. Lookback windows (last 5 days) for tech and sentiment prompts
                    sent_history = []
                    tech_history = []
                    for hist_idx in range(max(0, t - 4), t + 1):
                        hist_date = test_prices.index[hist_idx]
                        hist_ind = self.market_indicators_df.loc[hist_date]
                        hist_sent_avg = float(test_sentiments.iloc[hist_idx].mean())
                        
                        sent_history.append(f"- {hist_date.strftime('%Y-%m-%d')}: Avg News Sentiment: {hist_sent_avg:.2f}")
                        tech_history.append(
                            f"- {hist_date.strftime('%Y-%m-%d')}: Close Proxy: {hist_ind['Close']:.2f} | RSI(14): {hist_ind['RSI']:.2f} | MA20: {hist_ind['MA20']:.2f} | Volatility: {hist_ind['Volatility']*100:.2f}%"
                        )
                    
                    sent_prompt = f"Average News Sentiment History (Last 5 days):\n" + "\n".join(sent_history)
                    tech_prompt = f"Price and Technical indicators History (Last 5 days):\n" + "\n".join(tech_history)
                    
                    # 1. Calculate roll-back attribution metrics for Risk Auditor Agent
                    recent_window = min(20, t)
                    
                    # Calculate cumulative turnover and fees over the last 20 days
                    recent_turnovers = []
                    for h_idx in range(max(0, t - recent_window), t):
                        if h_idx == 0:
                            recent_turnovers.append(0.0)
                        else:
                            # Reconstruct weights row
                            w_curr = np.array([weights_history[h_idx].get(col, 0.0) for col in self.price_df.columns])
                            w_prev = np.array([weights_history[h_idx - 1].get(col, 0.0) for col in self.price_df.columns])
                            recent_turnovers.append(np.sum(np.abs(w_curr - w_prev)))
                    
                    recent_fees = float(np.sum(recent_turnovers) * 0.002)
                    
                    # Calculate sector-level returns over the last 20 days
                    sector_recent_returns = {}
                    t_start = max(0, t - recent_window)
                    for sector, tickers in sector_columns.items():
                        avail = [tc for tc in test_prices.columns if tc.split(".")[0] in tickers]
                        if avail:
                            price_start = float(test_prices[avail].iloc[t_start].mean())
                            price_end = float(test_prices[avail].iloc[t].mean())
                            sector_recent_returns[sector] = (price_end / (price_start + 1e-15)) - 1.0
                        else:
                            sector_recent_returns[sector] = 0.0

                    # 2. Calculate metrics since the last debate rebalance
                    days_since_last = t - last_debate_step if last_debate_step >= 0 else t
                    step_start = max(0, last_debate_step)
                    
                    turnovers_since_last = []
                    for h_idx in range(step_start + 1, t):
                        w_curr = np.array([weights_history[h_idx].get(col, 0.0) for col in self.price_df.columns])
                        w_prev = np.array([weights_history[h_idx - 1].get(col, 0.0) for col in self.price_df.columns])
                        turnovers_since_last.append(np.sum(np.abs(w_curr - w_prev)))
                    fees_since_last = float(np.sum(turnovers_since_last) * 0.002)
                    
                    sector_returns_since_last = {}
                    for sector, tickers in sector_columns.items():
                        avail = [tc for tc in test_prices.columns if tc.split(".")[0] in tickers]
                        if avail:
                            price_start = float(test_prices[avail].iloc[step_start].mean())
                            price_end = float(test_prices[avail].iloc[t].mean())
                            sector_returns_since_last[sector] = (price_end / (price_start + 1e-15)) - 1.0
                        else:
                            sector_returns_since_last[sector] = 0.0
                    
                    # 3. Build Daily Time-Series Performance History (Dynamic lookback based on days since last debate)
                    history_lines = []
                    lookback_len = min(max(10, days_since_last), 30)
                    lookback_len = min(lookback_len, t)
                    recent_fees_list = []
                    for i_back in range(lookback_len):
                        hist_idx = t - lookback_len + i_back
                        if hist_idx == 0:
                            recent_fees_list.append(0.0)
                        else:
                            w_curr = np.array([weights_history[hist_idx].get(col, 0.0) for col in self.price_df.columns])
                            w_prev = np.array([weights_history[hist_idx - 1].get(col, 0.0) for col in self.price_df.columns])
                            recent_fees_list.append(np.sum(np.abs(w_curr - w_prev)) * 0.002)
                            
                    for i_back in range(lookback_len):
                        hist_t = t - lookback_len + i_back
                        hist_date = test_prices.index[hist_t]
                        nav_val = portfolio_history[hist_t]
                        fee_val = recent_fees_list[i_back]
                        sharpe_val = rolling_sharpe_history[hist_t] if hist_t < len(rolling_sharpe_history) else 1.0
                        
                        history_lines.append(
                            f"- {hist_date.strftime('%Y-%m-%d')}: NAV: {nav_val:.4f} | Daily Rebalance Fee: {fee_val*100:.3f}% of NAV | Rolling Sharpe Ratio: {sharpe_val:.2f}"
                        )
                    recent_metrics_str = "\n".join(history_lines)
                    
                    # Format raw risk data context with both daily time-series and causal metrics
                    sector_perf_20d_str = ", ".join([f"{sec}: {val*100:.2f}%" for sec, val in sector_recent_returns.items()])
                    sector_perf_since_last_str = ", ".join([f"{sec}: {val*100:.2f}%" for sec, val in sector_returns_since_last.items()])
                    
                    risk_data_context = (
                        f"Portfolio Performance Auditor Metrics:\n"
                        f"1. Daily Performance Time-Series History (Last 10 days):\n"
                        f"{recent_metrics_str}\n\n"
                        f"2. Sector-Level Returns (Rolling last 20 days):\n"
                        f"- Sector returns (20d): {sector_perf_20d_str}\n\n"
                        f"3. Causal Impact (Since Last Debate Rebalance {days_since_last} days ago):\n"
                        f"- Portfolio Drawdown since rebalance: {drawdown_since_last_debate*100:.2f}%\n"
                        f"- Cumulative fees paid since rebalance: {fees_since_last*100:.3f}% of NAV\n"
                        f"- Sector returns since rebalance: {sector_perf_since_last_str}"
                    )
                    
                    # Format rolling performance history queue for the Judge prompt
                    perf_history_str = ""
                    if len(self.performance_history_queue) > 0:
                        perf_history_str = "\n".join([
                            f"- Date: {r['Date']} | Predicted Regime: {r['Predicted_Regime']} | Daily Return: {r['Daily_Return']} | Sharpe: {r['Rolling_Sharpe']}"
                            for r in self.performance_history_queue
                        ])
                    
                    # Check cache for backtest simulation date
                    date_str_t = date_t.strftime('%Y-%m-%d')
                    if date_str_t in debate_cache:
                        debate_res = debate_cache[date_str_t]
                    else:
                        debate_res = self.debate_system.run_debate(
                            macro_prompt, 
                            sent_prompt, 
                            tech_prompt, 
                            risk_data_context=risk_data_context,
                            performance_history=perf_history_str
                        )
                        debate_cache[date_str_t] = debate_res
                        os.makedirs("data/cache", exist_ok=True)
                        with open(cache_path, "w", encoding="utf-8") as f:
                            json.dump(debate_cache, f, ensure_ascii=False, indent=2)
                            
                    current_regime = debate_res["regime"]
                    current_confidence = debate_res["confidence"]
                    current_sector_outlook = debate_res.get("sector_outlook", {
                        "financials": {"regime": "sideways", "confidence": 0.50, "score": 0.0},
                        "materials": {"regime": "sideways", "confidence": 0.50, "score": 0.0},
                        "tech": {"regime": "sideways", "confidence": 0.50, "score": 0.0},
                        "realestate": {"regime": "sideways", "confidence": 0.50, "score": 0.0},
                        "consumer": {"regime": "sideways", "confidence": 0.50, "score": 0.0}
                    })
                elif config == "no_llm":
                    ind_row = self.market_indicators_df.loc[date_t]
                    tech_prompt = f"rsi: {ind_row['RSI']}, price_change: {price_change}, volatility: {ind_row['Volatility']}"
                    mock_res_str = self.debate_system.client._rule_based_fallback(tech_prompt)
                    import json
                    mock_res = json.loads(mock_res_str)
                    current_regime = mock_res["regime"]
                    current_confidence = mock_res["confidence"]
                    current_sector_outlook = mock_res.get("sector_outlook", {
                        "financials": {"regime": "sideways", "confidence": 0.50, "score": 0.0},
                        "materials": {"regime": "sideways", "confidence": 0.50, "score": 0.0},
                        "tech": {"regime": "sideways", "confidence": 0.50, "score": 0.0},
                        "realestate": {"regime": "sideways", "confidence": 0.50, "score": 0.0},
                        "consumer": {"regime": "sideways", "confidence": 0.50, "score": 0.0}
                    })
                else: # equal_weight
                    current_regime = "sideways"
                    current_confidence = 0.50
                    current_sector_outlook = {
                        "financials": 0.0,
                        "materials": 0.0,
                        "tech": 0.0,
                        "realestate": 0.0,
                        "consumer": 0.0
                    }
                
            # --- Dynamic MCC calibration online ---
            daily_regime_history.append(current_regime)
            daily_sector_outlook_history.append(current_sector_outlook)
            
            # Use highly optimized list-based single-step MCC calculation
            idx_t = len(daily_regime_history) - 1
            current_confidence_calib, current_sector_outlook_calib = calculate_single_step_mcc(
                idx=idx_t,
                current_date=date_t,
                daily_regimes=daily_regime_history,
                daily_outlooks=daily_sector_outlook_history,
                mcc_fwd_rets=mcc_fwd_rets,
                mcc_market_fwd_rets=mcc_market_fwd_rets
            )
            
            # --- Forward capital allocation ---
            # 1. High-level sector allocation using trained PPO model
            if config == "equal_weight":
                sector_weights = np.ones(5, dtype=np.float32) / 5.0
            else:
                # Compute daily sector average prices & sentiments
                day_sec_prices = []
                day_sec_sents = []
                for sector, tickers in sector_columns.items():
                    avail_tickers = [tc.split(".")[0] for tc in test_prices.columns if tc.split(".")[0] in tickers]
                    full_price_cols = [c for c in test_prices.columns if c.split(".")[0] in avail_tickers]
                    full_sent_cols = [c for c in test_sentiments.columns if c.split(".")[0] in avail_tickers]
                    
                    if avail_tickers:
                        day_sec_prices.append(float(test_prices[full_price_cols].iloc[t].mean()))
                        day_sec_sents.append(float(test_sentiments[full_sent_cols].iloc[t].mean()))
                    else:
                        day_sec_prices.append(1.0)
                        day_sec_sents.append(0.0)
                
                day_sec_prices = np.array(day_sec_prices, dtype=np.float32)
                day_sec_sents = np.array(day_sec_sents, dtype=np.float32)
                
                # Apply EMA smoothing on sector outlook scores first (v9.3)
                for sector in ["financials", "materials", "tech", "realestate", "consumer"]:
                    sector_data = current_sector_outlook_calib.get(sector, {"score": 0.0})
                    raw_val = sector_data.get("score", 0.0) if isinstance(sector_data, dict) else float(sector_data)
                    smoothed_sector_outlook[sector] = self.ema_alpha * raw_val + (1.0 - self.ema_alpha) * smoothed_sector_outlook[sector]
                
                # --- Dynamic Tilt Budget calculation (v9.3) ---
                scores = [smoothed_sector_outlook.get(s.lower(), 0.0) for s in ["Financials", "RealEstate", "Materials", "Consumer", "Tech"]]
                max_score = max(scores)
                min_score = min(scores)
                conf_t = float(current_confidence_calib)
                self.tilt_budget_max = np.clip(self.tilt_budget_base + 0.3 * (max_score - min_score) * conf_t, 0.15, 0.50)
                
                # Build dynamic high_obs observation vector matching the environment (v9.4: khôi phục mỏ neo vĩ mô toàn cục)
                regime_val = 0.0
                if current_regime == 'bull': regime_val = 1.0
                elif current_regime == 'bear': regime_val = -1.0
                elif current_regime == 'high_volatility': regime_val = -0.5
                regime_info = np.array([regime_val, float(current_confidence_calib)], dtype=np.float32)
                
                high_obs_parts = [day_sec_prices, day_sec_sents, regime_info, last_sector_weights]
                ind_row = extended_test_indicators.iloc[t]
                
                if self.obs_include_momentum:
                    moms = np.array([float(ind_row.get(f"{s.lower()}_mom", 0.0)) for s in ["Financials", "RealEstate", "Materials", "Consumer", "Tech"]], dtype=np.float32)
                    high_obs_parts.append(moms)
                if self.obs_include_relative_strength:
                    rss = np.array([float(ind_row.get(f"{s.lower()}_rs", 0.0)) for s in ["Financials", "RealEstate", "Materials", "Consumer", "Tech"]], dtype=np.float32)
                    high_obs_parts.append(rss)
                if self.obs_include_volatility:
                    vols = np.array([float(ind_row.get(f"{s.lower()}_vol", 0.0)) for s in ["Financials", "RealEstate", "Materials", "Consumer", "Tech"]], dtype=np.float32)
                    high_obs_parts.append(vols)
                if self.obs_include_breadth:
                    breadths = np.array([float(ind_row.get(f"{s.lower()}_breadth", 0.0)) for s in ["Financials", "RealEstate", "Materials", "Consumer", "Tech"]], dtype=np.float32)
                    high_obs_parts.append(breadths)
                    
                if self.obs_include_llm_outlook:
                    llm_scores = []
                    llm_confs = []
                    for s in ["Financials", "RealEstate", "Materials", "Consumer", "Tech"]:
                        sec_data = current_sector_outlook_calib.get(s.lower(), {"regime": "sideways", "confidence": 0.50, "score": 0.0})
                        if not isinstance(sec_data, dict):
                            sec_data = {"regime": "sideways", "confidence": 0.50, "score": 0.0}
                        
                        llm_scores.append(float(sec_data.get("score", 0.0)))
                        llm_confs.append(float(sec_data.get("confidence", 0.50)))
                    high_obs_parts.extend([
                        np.array(llm_scores, dtype=np.float32),
                        np.array(llm_confs, dtype=np.float32)
                    ])
                    
                high_obs = np.concatenate(high_obs_parts)
                raw_sec_action, _ = self.high_model.predict(high_obs, deterministic=True)

                # Compute Shannon entropy of logits to get RL certainty score
                # raw_sec_action shape is (5,)
                logits_normalized = raw_sec_action.astype(np.float64) - np.max(raw_sec_action.astype(np.float64))
                exp_a = np.exp(logits_normalized)
                probs = exp_a / np.sum(exp_a)
                entropy = -np.sum(probs * np.log(probs + 1e-15))
                rl_certainty = 1.0 - (entropy / np.log(5.0))
                
                # Conviction = avg(RL certainty, MCC calibrated confidence)
                conviction_score = 0.5 * rl_certainty + 0.5 * float(current_confidence_calib)
                
                # Conviction scalar alpha
                alpha = conviction_score if conviction_score > 0.4 else 0.0
                
                # Compute Bounded Tilts relative to EW Anchor
                # First, zero-mean the logits to represent raw tilts
                tilts = raw_sec_action.astype(np.float32) - np.mean(raw_sec_action.astype(np.float32))
                sum_abs_tilts = np.sum(np.abs(tilts))
                if sum_abs_tilts > 1e-8:
                    # Clip tilts to self.tilt_budget_max
                    tilts = tilts * (self.tilt_budget_max / max(sum_abs_tilts, self.tilt_budget_max))
                else:
                    tilts = np.zeros_like(tilts)
                
                # --- LLM-Driven Dynamic Gating Bounds (v9.2) ---
                # Adjust the Equal-Weight anchor dynamically based on LLM macro outlooks using exponential scale
                # CRITICAL: Ordered matching the keys Financials, RealEstate, Materials, Consumer, Tech
                adj_factors = []
                for s_idx, sector in enumerate(["Financials", "RealEstate", "Materials", "Consumer", "Tech"]):
                    score = smoothed_sector_outlook.get(sector.lower(), 0.0)
                    # Exponential scaling (e^(0.5 * score))
                    adj_factors.append(np.exp(0.5 * score))
                adj_factors = np.array(adj_factors, dtype=np.float32)
                
                ew_sector_weights_dynamic = ew_sector_weights * adj_factors
                sum_ew_dyn = np.sum(ew_sector_weights_dynamic)
                if sum_ew_dyn > 1e-8:
                    ew_sector_weights_dynamic = ew_sector_weights_dynamic / sum_ew_dyn
                else:
                    ew_sector_weights_dynamic = ew_sector_weights.copy()
                
                # Apply conviction scalar to tilts and add to Dynamic EW anchor
                raw_weights = ew_sector_weights_dynamic + alpha * tilts
                raw_weights = np.clip(raw_weights, 0.0, 1.0)
                sum_rw = np.sum(raw_weights)
                if sum_rw > 1e-8:
                    raw_weights = raw_weights / sum_rw
                else:
                    raw_weights = ew_sector_weights_dynamic.copy()
                
                # Compute Symmetric Amplifier Gating Mask using smoothed_sector_outlook (v9.1)
                masks = []
                for sector in ["Financials", "RealEstate", "Materials", "Consumer", "Tech"]:
                    score = smoothed_sector_outlook.get(sector.lower(), 0.0)
                    mask_val = 2.0 / (1.0 + np.exp(-5.0 * score))
                    masks.append(mask_val)
                masks = np.array(masks, dtype=np.float32)
                
                # Apply mask to sector weights and re-normalize
                target_weights = raw_weights * masks
                    
                total_sw = np.sum(target_weights)
                if total_sw > 1e-8:
                    target_weights = target_weights / total_sw
                else:
                    target_weights = ew_sector_weights_dynamic.copy()
                
                # --- Dynamic Rebalance parameters (v9.2) ---
                # Continuous adaptive functions based on Market Volatility and MCC Calibrated Confidence
                vol_t = market_volatility
                conf_t = float(current_confidence_calib)
                
                # Dynamic sector/stock inertia: higher volatility -> locks more; higher LLM confidence -> responsive.
                sec_beta = np.clip(self.inertia_base + 2.0 * (vol_t - 0.15) - 0.2 * (conf_t - 0.5), 0.15, 0.70)
                stock_beta = sec_beta
                
                # Dynamic rebalance threshold: higher volatility -> wider threshold to suppress trading noise.
                sec_threshold = np.clip(self.threshold_base * (1.0 + 3.0 * (vol_t - 0.15)), 0.015, 0.08)
                stock_threshold = sec_threshold * 0.3
                
                # Store stock dynamic params in local context
                current_stock_beta = stock_beta
                current_stock_threshold = stock_threshold
                
                # Event-driven Threshold Rebalancing Trigger Check
                trigger_rebalance = False
                if t == 0:
                    trigger_rebalance = True
                else:
                    weight_diff = np.sum(np.abs(target_weights - held_sector_weights))
                    if weight_diff > sec_threshold:
                        trigger_rebalance = True
                    elif conviction_score > self.conviction_threshold:
                        trigger_rebalance = True
                    elif drawdown > 0.07: # Emergency drawdown bypass
                        trigger_rebalance = True
                        
                if trigger_rebalance:
                    # Execute rebalance using Dynamic Allocation Inertia
                    sector_weights = sec_beta * target_weights + (1.0 - sec_beta) * held_sector_weights
                    held_sector_weights = sector_weights.copy()
                else:
                    # Hold current weights (turnover = 0)
                    sector_weights = held_sector_weights.copy()
                    
            last_sector_weights = sector_weights.copy()
            
            # Telemetry collection for analysis
            if config != "equal_weight":
                # Ordered matching the keys of sector_columns: Financials (0), RealEstate (1), Materials (2), Consumer (3), Tech (4)
                outlooks_raw = []
                for s in ["Financials", "RealEstate", "Materials", "Consumer", "Tech"]:
                    s_data = current_sector_outlook_calib.get(s.lower(), {"score": 0.0})
                    score_val = s_data.get("score", 0.0) if isinstance(s_data, dict) else float(s_data)
                    outlooks_raw.append(score_val)
                outlooks_ema = [smoothed_sector_outlook.get(s.lower(), 0.0) for s in ["Financials", "RealEstate", "Materials", "Consumer", "Tech"]]
                raw_logits = raw_sec_action if 'raw_sec_action' in locals() else np.zeros(5)
                curr_masks = masks if 'masks' in locals() else np.ones(5)
                
                if t == 0:
                    sec_turnover = 0.0
                else:
                    sec_turnover = float(np.sum(np.abs(sector_weights - sector_weights_history[t-1])))
                    
                record = {
                    "Date": date_t.strftime('%Y-%m-%d'),
                    "Regime": current_regime,
                    "Confidence": float(current_confidence_calib),
                    "Global_MCC": float(current_confidence_calib),
                    "MCC_Financials": float(current_sector_outlook_calib.get("financials", {}).get("confidence", 0.50)),
                    "MCC_RealEstate": float(current_sector_outlook_calib.get("realestate", {}).get("confidence", 0.50)),
                    "MCC_Materials": float(current_sector_outlook_calib.get("materials", {}).get("confidence", 0.50)),
                    "MCC_Consumer": float(current_sector_outlook_calib.get("consumer", {}).get("confidence", 0.50)),
                    "MCC_Tech": float(current_sector_outlook_calib.get("tech", {}).get("confidence", 0.50)),
                    "Outlook_Raw_Financials": float(outlooks_raw[0]),
                    "Outlook_Raw_RealEstate": float(outlooks_raw[1]),
                    "Outlook_Raw_Materials": float(outlooks_raw[2]),
                    "Outlook_Raw_Consumer": float(outlooks_raw[3]),
                    "Outlook_Raw_Tech": float(outlooks_raw[4]),
                    "Outlook_EMA_Financials": float(outlooks_ema[0]),
                    "Outlook_EMA_RealEstate": float(outlooks_ema[1]),
                    "Outlook_EMA_Materials": float(outlooks_ema[2]),
                    "Outlook_EMA_Consumer": float(outlooks_ema[3]),
                    "Outlook_EMA_Tech": float(outlooks_ema[4]),
                    "Mask_Financials": float(curr_masks[0]),
                    "Mask_RealEstate": float(curr_masks[1]),
                    "Mask_Materials": float(curr_masks[2]),
                    "Mask_Consumer": float(curr_masks[3]),
                    "Mask_Tech": float(curr_masks[4]),
                    "Logits_Financials": float(raw_logits[0]),
                    "Logits_RealEstate": float(raw_logits[1]),
                    "Logits_Materials": float(raw_logits[2]),
                    "Logits_Consumer": float(raw_logits[3]),
                    "Logits_Tech": float(raw_logits[4]),
                    "Weight_Before_Constraint_Financials": float(target_weights[0]),
                    "Weight_Before_Constraint_RealEstate": float(target_weights[1]),
                    "Weight_Before_Constraint_Materials": float(target_weights[2]),
                    "Weight_Before_Constraint_Consumer": float(target_weights[3]),
                    "Weight_Before_Constraint_Tech": float(target_weights[4]),
                    "Weight_After_Constraint_Financials": float(sector_weights[0]),
                    "Weight_After_Constraint_RealEstate": float(sector_weights[1]),
                    "Weight_After_Constraint_Materials": float(sector_weights[2]),
                    "Weight_After_Constraint_Consumer": float(sector_weights[3]),
                    "Weight_After_Constraint_Tech": float(sector_weights[4]),
                    "Sector_Turnover": sec_turnover
                }
                telemetry_records.append(record)
            
            # Record sector weights for step t and initialize stock weights history with previous step
            sector_weights_history[t] = sector_weights.copy()
            if t > 0:
                for sector_name, tick_dict in stock_weights_history.items():
                    for tick in tick_dict:
                        stock_weights_history[sector_name][tick][t] = stock_weights_history[sector_name][tick][t-1]

            # --- Check Emergency Sector Price Volatility (v9.1) ---
            sector_emergency = False
            if t > 0:
                for sector_name, tickers in sector_columns.items():
                    selected_tickers = [tc.split(".")[0] for tc in self.price_df.columns if tc.split(".")[0] in tickers]
                    if selected_tickers:
                        full_price_cols = [c for c in test_prices.columns if c.split(".")[0] in selected_tickers]
                        price_prev = float(test_prices[full_price_cols].iloc[t-1].mean())
                        price_curr = float(test_prices[full_price_cols].iloc[t].mean())
                        sec_ret = (price_curr - price_prev) / (price_prev + 1e-9)
                        if abs(sec_ret) > 0.03:
                            logging.info(f"EMERGENCY EVENT: Sector {sector_name} experienced a jump of {sec_ret*100:.2f}% at {date_t.strftime('%Y-%m-%d')}.")
                            sector_emergency = True
                            
            low_rebalance_required = (t == 0) or (t - last_low_rebalance_step >= 5) or trigger_debate or sector_emergency
            
            if low_rebalance_required:
                last_low_rebalance_step = t
                
            # 2. Low-level stock allocations within sectors using trained MAPPO models
            final_portfolio_weights = {}
            for sec_idx, (sector, tickers) in enumerate(sector_columns.items()):
                selected_tickers = [tc.split(".")[0] for tc in self.price_df.columns if tc.split(".")[0] in tickers]
                if not selected_tickers:
                    continue
                num_agents = len(selected_tickers)
                
                if config == "equal_weight":
                    stock_weights = np.ones(num_agents, dtype=np.float32) / float(num_agents)
                else:
                    agent = self.low_agents.get(sector)
                    if agent:
                        if low_rebalance_required:
                            # Construct real state observation from actual test data with window size W=10
                            full_price_cols = [c for c in test_prices.columns if c.split(".")[0] in selected_tickers]
                            full_sent_cols = [c for c in test_sentiments.columns if c.split(".")[0] in selected_tickers]
                            
                            obs_list = []
                            for i in range(10):
                                hist_t = max(0, t - 10 + 1 + i)
                                hist_prices = test_prices[full_price_cols].iloc[hist_t].values.astype(np.float32)
                                hist_sents = test_sentiments[full_sent_cols].iloc[hist_t].values.astype(np.float32)
                                hist_sec_w = np.array([sector_weights_history[hist_t][sec_idx]], dtype=np.float32)
                                
                                # Calculate historical tc paid for this sector
                                w_curr = []
                                w_prev = []
                                for tick in selected_tickers:
                                    w_curr.append(stock_weights_history[sector][tick][hist_t])
                                    w_prev.append(stock_weights_history[sector][tick][max(0, hist_t - 1)])
                                w_curr = np.array(w_curr, dtype=np.float32)
                                w_prev = np.array(w_prev, dtype=np.float32)
                                hist_turnover = np.sum(np.abs(w_curr - w_prev))
                                hist_tc = hist_turnover * 0.002
                                
                                hist_w = w_curr
                                
                                if self.feature_set == "extended":
                                    # Extract matching stock-level indicators
                                    hist_rsi = self.rsi_df[selected_tickers].iloc[hist_t].values.astype(np.float32)
                                    hist_ma_dev = self.ma_dev_df[selected_tickers].iloc[hist_t].values.astype(np.float32)
                                    hist_mom = self.mom_df[selected_tickers].iloc[hist_t].values.astype(np.float32)
                                    hist_vol_spike = self.vol_spike_df[selected_tickers].iloc[hist_t].values.astype(np.float32)
                                    
                                    obs_step = np.concatenate([
                                        hist_prices, 
                                        hist_sents, 
                                        hist_rsi,
                                        hist_ma_dev,
                                        hist_mom,
                                        hist_vol_spike,
                                        hist_sec_w, 
                                        np.array([hist_tc], dtype=np.float32), 
                                        np.array([0.002], dtype=np.float32), 
                                        hist_w
                                    ])
                                else:
                                    obs_step = np.concatenate([
                                        hist_prices, 
                                        hist_sents, 
                                        hist_sec_w, 
                                        np.array([hist_tc], dtype=np.float32), 
                                        np.array([0.002], dtype=np.float32), 
                                        hist_w
                                    ])
                                obs_list.append(obs_step)
                                
                            real_obs = np.concatenate(obs_list)
                            # Extract sector-specific regime and confidence
                            sector_data = current_sector_outlook.get(sector.lower(), {"regime": "sideways", "confidence": 0.50, "score": 0.0})
                            sec_regime = sector_data.get("regime", "sideways") if isinstance(sector_data, dict) else "sideways"
                            sec_confidence = sector_data.get("confidence", 0.50) if isinstance(sector_data, dict) else 0.50
                            
                            stock_weights = agent.get_action_weights(real_obs, sec_regime, sec_confidence)
                            
                            # Store current weights for next step and update stock weights history
                            if sector not in last_stock_weights:
                                last_stock_weights[sector] = {}
                            for idx, tick in enumerate(selected_tickers):
                                last_stock_weights[sector][tick] = stock_weights[idx]
                                stock_weights_history[sector][tick][t] = stock_weights[idx]
                        else:
                            # Use cached weights
                            if sector in last_stock_weights:
                                stock_weights = np.array([last_stock_weights[sector].get(tick, 1.0 / num_agents) for tick in selected_tickers], dtype=np.float32)
                            else:
                                stock_weights = np.ones(num_agents, dtype=np.float32) / float(num_agents)
                                # Save to cache
                                last_stock_weights[sector] = {tick: stock_weights[idx] for idx, tick in enumerate(selected_tickers)}
                            
                            # Log current step in history
                            for tick in selected_tickers:
                                stock_weights_history[sector][tick][t] = last_stock_weights[sector][tick]
                    else:
                        stock_weights = np.ones(num_agents, dtype=np.float32) / float(num_agents)
                
                # Distribute sector allocation weight to constituents
                sec_capital = sector_weights[sec_idx]
                for i, ticker_name in enumerate(selected_tickers):
                    final_portfolio_weights[ticker_name] = final_portfolio_weights.get(ticker_name, 0.0) + sec_capital * stock_weights[i]
            
            # --- Allocation Inertia (v9.2) ---
            if t > 0 and config != "equal_weight":
                beta = current_stock_beta
                prev_w_dict = weights_history[-1]
                for col in self.price_df.columns:
                    raw_w = final_portfolio_weights.get(col, 0.0)
                    prev_w = prev_w_dict.get(col, 0.0)
                    final_portfolio_weights[col] = beta * prev_w + (1.0 - beta) * raw_w
                    
            # Normalize final weights
            total_w = sum(final_portfolio_weights.values())
            if total_w > 0:
                for ticker_name in final_portfolio_weights:
                    final_portfolio_weights[ticker_name] /= total_w
            else:
                for col in self.price_df.columns:
                    final_portfolio_weights[col] = 1.0 / len(self.price_df.columns)
            
            # --- Transaction Threshold Filter (v9.2) ---
            if t > 0:
                prev_w_dict = weights_history[-1]
                adjusted_weights = {}
                threshold_val = current_stock_threshold if config != "equal_weight" else 0.015
                for col in self.price_df.columns:
                    w_new = final_portfolio_weights.get(col, 0.0)
                    w_old = prev_w_dict.get(col, 0.0)
                    if abs(w_new - w_old) < threshold_val:
                        adjusted_weights[col] = w_old
                    else:
                        adjusted_weights[col] = w_new
                
                # Renormalize to ensure sum to 1.0
                sum_adj = sum(adjusted_weights.values())
                if sum_adj > 0:
                    final_portfolio_weights = {k: v / sum_adj for k, v in adjusted_weights.items()}
                else:
                    final_portfolio_weights = prev_w_dict.copy()
            
            # Save daily weights for all assets in self.price_df
            full_weights_row = {col: final_portfolio_weights.get(col, 0.0) for col in self.price_df.columns}
            weights_history.append(full_weights_row)
            
            # --- Apply Transaction Costs to NAV (v5.7) ---
            current_weights = np.array([final_portfolio_weights.get(col, 0.0) for col in self.price_df.columns])
            if t == 0:
                prev_weights = current_weights.copy()
            else:
                prev_w = weights_history[-2]
                prev_weights = np.array([prev_w.get(col, 0.0) for col in self.price_df.columns])
                
            turnover = np.sum(np.abs(current_weights - prev_weights))
            tc = portfolio_value * turnover * 0.002
            portfolio_value -= tc
            
            # --- Simulate Return execution ---
            weighted_return = 0.0
            for ticker_name, w in final_portfolio_weights.items():
                if ticker_name in test_prices.columns:
                    p_ratio = test_prices[ticker_name].iloc[t+1] / test_prices[ticker_name].iloc[t]
                    weighted_return += w * p_ratio
                    
            portfolio_value *= weighted_return
            portfolio_history.append(portfolio_value)
            peak_value = max(peak_value, portfolio_value)
            
            # --- Update rolling returns (actual growth after tc) ---
            actual_growth = (1.0 - turnover * 0.002) * weighted_return
            rolling_returns.append(np.log(max(1e-6, actual_growth)))
            if len(rolling_returns) > 20:
                ret_arr = np.array(rolling_returns[-20:])
                std_ret = np.std(ret_arr)
                rolling_sharpe = np.mean(ret_arr) / (std_ret if std_ret > 0 else 1e-8) * np.sqrt(252)
                
            rolling_sharpe_history.append(rolling_sharpe)
                
            # --- Backward Feedback weight adjustments & queue recording ---
            if config == "full":
                self.pm.update_weights_backward_feedback(rolling_sharpe)
                
                # Append current step's stats to the history queue
                record = {
                    "Date": date_t.strftime('%Y-%m-%d'),
                    "Predicted_Regime": current_regime.upper(),
                    "Daily_Return": f"{weighted_return - 1.0:.2%}",
                    "Rolling_Sharpe": f"{rolling_sharpe:.2f}"
                }
                self.performance_history_queue.append(record)
                if len(self.performance_history_queue) > 3:
                    self.performance_history_queue.pop(0)
            
        # Export backtest summary
        test_dates = test_prices.index
        df_backtest = pd.DataFrame({
            "Date": test_dates,
            "Portfolio_Value": portfolio_history
        })
        
        df_weights = pd.DataFrame(weights_history, index=test_dates[:-1])
        
        os.makedirs("data/results", exist_ok=True)
        df_backtest.to_excel(f"data/results/{self.market_name.lower()}_{config}_backtest_results.xlsx", index=False)
        logging.info(f"Backtest completed ({config}). Saved to data/results/{self.market_name.lower()}_{config}_backtest_results.xlsx")
        logging.info(f"Final portfolio value ({config}): {portfolio_value:.4f}")
        
        if config == "full" and hasattr(self, "test_regimes_dict"):
            regimes_list = []
            for d in test_dates[:-1]:
                reg = self.test_regimes_dict.get(d, "sideways")
                regimes_list.append({"Date": d.strftime('%Y-%m-%d'), "Regime": reg})
            df_reg_out = pd.DataFrame(regimes_list)
            df_reg_out.to_excel(f"data/results/{self.market_name.lower()}_predicted_regimes.xlsx", index=False)
            logging.info(f"Saved predicted regimes to data/results/{self.market_name.lower()}_predicted_regimes.xlsx")
        # Save detailed daily telemetry for error analysis (v7.0)
        if config != "equal_weight" and len(telemetry_records) > 0:
            df_tel = pd.DataFrame(telemetry_records)
            telemetry_path = f"data/results/{self.market_name.lower()}_{config}_telemetry.csv"
            df_tel.to_csv(telemetry_path, index=False)
            logging.info(f"Saved detailed backtest telemetry to {telemetry_path}")
            
        return df_weights, df_backtest

    def run_ablation_evaluation(self):
        """
        Runs backtests for A1 (Full HyMAF), A2 (Rule-Based / No LLM), and A3 (Equal Weight baseline)
        and calls the BacktestEngine to compile metrics and generate comparison plot.
        """
        logging.info("Starting Ablation Evaluation for A1, A2, A3...")
        
        # 1. Run A1 (Full HyMAF)
        weights_a1, df_backtest_a1 = self.run_backtest_simulation(config="full")
        
        # 2. Run A2 (No LLM - Rule-based regime)
        weights_a2, df_backtest_a2 = self.run_backtest_simulation(config="no_llm")
        
        # 3. Run A3 (Equal Weight baseline)
        weights_a3, df_backtest_a3 = self.run_backtest_simulation(config="equal_weight")
        
        # Collect results
        test_prices = self.price_df[(self.price_df.index >= self.test_start) & (self.price_df.index <= self.test_end)]
        
        test_weights_dict = {
            "A1_Full_HyMAF": weights_a1,
            "A2_No_LLM": weights_a2,
            "A3_Equal_Weight": weights_a3
        }
        
        from model.backtest_engine import run_ablation_study, plot_ablation_comparison
        
        # Compile ablation summary Excel
        os.makedirs("data/results", exist_ok=True)
        summary_excel = f"data/results/{self.market_name.lower()}_ablation_summary.xlsx"
        summary_df = run_ablation_study(test_prices, test_weights_dict, summary_excel)
        
        # Generate chart
        chart_png = f"data/results/{self.market_name.lower()}_ablation_chart.png"
        results_dict = {
            "A1_Full_HyMAF": df_backtest_a1,
            "A2_No_LLM": df_backtest_a2,
            "A3_Equal_Weight": df_backtest_a3
        }
        
        # Format results dict for plotting
        plot_dict = {}
        for k, df in results_dict.items():
            df_plot = df.copy()
            df_plot["Date"] = pd.to_datetime(df_plot["Date"])
            df_plot = df_plot.set_index("Date")
            plot_dict[k] = df_plot
            
        plot_ablation_comparison(plot_dict, chart_png)
        logging.info("=== ABLATION STUDY COMPLETE ===")
        logging.info(f"Summary metrics saved at: {summary_excel}")
        logging.info(f"Comparative chart saved at: {chart_png}")

if __name__ == "__main__":
    pipeline = HyMAFPipeline(market_name="VN30", lang="vi")
    pipeline.load_data()
    pipeline.run_training_pipeline(total_timesteps=100)
    pipeline.run_ablation_evaluation()
