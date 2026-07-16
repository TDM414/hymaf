import os
import json
import logging
import urllib.request
import urllib.parse
import time
import re
import threading
import contextlib

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def append_fallback_log(event_type, agent_name, detail, context=""):
    """
    Appends detailed fallback and failure events to data/results/debate_fallback_debug.log.
    """
    try:
        os.makedirs("data/results", exist_ok=True)
        log_file = "data/results/debate_fallback_debug.log"
        timestamp = time.strftime('%Y-%m-%d %H:%M:%S')
        
        cleaned_context = str(context).replace('\n', ' ').strip()
        cleaned_detail = str(detail).replace('\n', ' ').strip()
        
        with open(log_file, "a", encoding="utf-8") as f:
            f.write(f"[{timestamp}] EVENT: {event_type} | AGENT: {agent_name}\n")
            f.write(f"DETAIL: {cleaned_detail}\n")
            if cleaned_context:
                f.write(f"CONTEXT: {cleaned_context}\n")
            f.write("-" * 80 + "\n")
        logging.info(f"Fallback event ({event_type}) logged to: {log_file}")
    except Exception as log_err:
        logging.error(f"Failed to write to fallback log file: {log_err}")

import contextlib

class OllamaServerPool:
    """
    Thread-safe connection pool manager for multiple Ollama server instances.
    Dynamically leases the first available server port to requesting threads.
    """
    def __init__(self, ports=[11434, 11435]):
        self.servers = [{"port": p, "busy": False} for p in ports]
        self.lock = threading.Lock()
        self.condition = threading.Condition(self.lock)
        logging.info(f"OllamaServerPool: Initialized with ports: {ports}")

    @contextlib.contextmanager
    def lease_server(self):
        target_port = None
        with self.condition:
            while True:
                for server in self.servers:
                    if not server["busy"]:
                        server["busy"] = True
                        target_port = server["port"]
                        break
                if target_port is not None:
                    break
                self.condition.wait()  # Block until notified
                
        try:
            yield target_port
        finally:
            with self.condition:
                for server in self.servers:
                    if server["port"] == target_port:
                        server["busy"] = False
                        break
                self.condition.notify_all()


class LLMClient:
    """
    Client to communicate with local Ollama (Llama-3).
    Supports port failover, retry mechanism, and dynamic pool leasing.
    """
    def __init__(self, port=11434, failover_port=11435, server_pool=None, model_name=None):
        self.port = port
        self.failover_port = failover_port
        self.server_pool = server_pool
        self.ollama_url = f"http://localhost:{port}/api/chat"
        self.model_name = model_name if model_name is not None else os.environ.get("OLLAMA_MODEL", "qwen2.5:7b")
        logging.info(f"LLMClient: Configured with port: {self.port}, failover port: {self.failover_port}, model: {self.model_name}, pool: {server_pool is not None}")
 
    def toggle_failover(self):
        # Swap port and failover_port
        self.port, self.failover_port = self.failover_port, self.port
        self.ollama_url = f"http://localhost:{self.port}/api/chat"
        logging.warning(f"LLMClient: Failover triggered! Swapped to active port: {self.port}")

    def call_llm(self, system_prompt, user_prompt):
        """
        Calls local Ollama with retry, failover, and dynamic pool leasing.
        """
        payload = {
            "model": self.model_name,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            "stream": False,
            "options": {"temperature": 0.2}
        }
        data_bytes = json.dumps(payload).encode('utf-8')
        
        last_exception = None
        for attempt in range(3):
            if self.server_pool is not None:
                # Dynamic lease mode
                with self.server_pool.lease_server() as leased_port:
                    url = f"http://localhost:{leased_port}/api/chat"
                    try:
                        req = urllib.request.Request(url, data=data_bytes, headers={'Content-Type': 'application/json'})
                        with urllib.request.urlopen(req, timeout=120) as response:
                            result = json.loads(response.read().decode('utf-8'))
                            content = result["message"]["content"]
                            if not content or len(content.strip()) == 0:
                                raise ValueError("Received empty content from Ollama.")
                            return content
                    except Exception as e:
                        last_exception = e
                        logging.warning(f"LLM API call failed on leased port {leased_port} (Attempt {attempt+1}/3): {e}")
                        if attempt < 2:
                            time.sleep(1.0 * (attempt + 1))
            else:
                # Static port mode with manual failover
                try:
                    req = urllib.request.Request(self.ollama_url, data=data_bytes, headers={'Content-Type': 'application/json'})
                    with urllib.request.urlopen(req, timeout=120) as response:
                        result = json.loads(response.read().decode('utf-8'))
                        content = result["message"]["content"]
                        if not content or len(content.strip()) == 0:
                            raise ValueError("Received empty content from Ollama.")
                        return content
                except Exception as e:
                    last_exception = e
                    logging.warning(f"LLM API call failed on port {self.port} (Attempt {attempt+1}/3): {e}")
                    if attempt < 2:
                        self.toggle_failover()
                        time.sleep(1.0 * (attempt + 1))
                        
        if last_exception is not None:
            raise last_exception
        raise RuntimeError("LLM API call failed after max retries with no exception caught.")

    def _rule_based_fallback(self, user_prompt):
        """
        Rule-based heuristic fallback if LLM is offline/fails.
        Ensures the RL environment always gets a valid response format.
        """
        append_fallback_log("OFFLINE_RULE_BASED_FALLBACK", "LLMClient", "Triggered ablation or offline fallback", user_prompt)
        regime = "sideways"
        confidence = 0.50
        reasoning = "LLM offline fallback. Technical indicators suggest range-bound movement."
        
        prompt_lower = user_prompt.lower()
        if "rsi > 70" in prompt_lower or "price_change > 0.04" in prompt_lower:
            regime = "bull"
            confidence = 0.70
            reasoning = "Technical breakout showing strong upward price momentum."
        elif "rsi < 30" in prompt_lower or "price_change < -0.04" in prompt_lower:
            regime = "bear"
            confidence = 0.75
            reasoning = "Technical breakdown showing strong downward price pressure."
        elif "volatility > 0.03" in prompt_lower or "volatility > 3%" in prompt_lower:
            regime = "high_volatility"
            confidence = 0.65
            reasoning = "High volatility regime triggered by market dispersion."
            
        mock_response = {
            "regime": regime,
            "confidence": confidence,
            "reasoning": reasoning,
            "initial_regime": regime,
            "initial_confidence": confidence,
            "analysis_report": reasoning,
            "final_regime": regime,
            "final_confidence": confidence,
            "rebuttal_or_concession_statement": reasoning,
            "key_evidence": ["Moving average indicators", "Price volatility thresholds"]
        }
        return json.dumps(mock_response)


def escape_json_string_literals(json_str):
    """
    Scans a raw JSON-like string and escapes raw control characters (newlines, tabs) 
    inside string literals, making it parseable by json.loads.
    """
    output = []
    in_string = False
    escape = False
    
    i = 0
    while i < len(json_str):
        char = json_str[i]
        
        if in_string:
            if escape:
                output.append(char)
                escape = False
            elif char == '\\':
                output.append(char)
                escape = True
            elif char == '"':
                output.append(char)
                in_string = False
            elif char == '\n':
                output.append('\\n')
            elif char == '\r':
                output.append('\\r')
            elif char == '\t':
                output.append('\\t')
            else:
                output.append(char)
        else:
            if char == '"':
                in_string = True
            output.append(char)
        i += 1
    return "".join(output)


def fix_missing_commas(json_str):
    """
    Scans a raw JSON-like string and automatically heals missing commas between fields.
    """
    pattern = r'([0-9\.]+|"[^"\\]*(?:\\.[^"\\]*)*"|true|false|null|\]|\})(\s+)("[a-zA-Z0-9_\-]+"\s*\:)'
    return re.sub(pattern, r'\1,\2\3', json_str)


class FinAgent:
    def __init__(self, role_name, system_prompt, client):
        self.role_name = role_name
        self.system_prompt = system_prompt
        self.client = client

    def analyze(self, data_context, feedback_context=""):
        user_prompt = f"Please analyze the following market data context: {data_context}."
        if feedback_context:
            user_prompt += f"\n\n[Backward Performance Feedback]: {feedback_context}"
        user_prompt += (
            "\nOutput a JSON response. Format your output as a markdown code block: ```json\n{\n  \"initial_regime\": \"bull/bear/sideways/high_volatility\",\n  \"initial_confidence\": 0.73,\n  \"analysis_report\": \"your detailed analysis\"\n}\n```\n"
            "CRITICAL REQUIREMENT: Do NOT copy-paste the example confidence score (0.73). You must determine a dynamic confidence score reflecting your actual certainty based on the data. "
            "The value for 'initial_regime' MUST be exactly one of: 'bull', 'bear', 'sideways', or 'high_volatility'. "
            "Do NOT use hybrid or modified names (e.g., do NOT output 'bullish', 'bearish', 'bullish_sideway'). "
            "Do NOT use negative phrasing (e.g., do NOT output 'not bull', 'not bear', 'not sideways')."
        )
        return self.client.call_llm(self.system_prompt, user_prompt)

    def audit_portfolio_risk(self, risk_data_context):
        user_prompt = (
            f"Please analyze the following portfolio performance metrics over the last 20 days:\n"
            f"{risk_data_context}\n\n"
            "Identify the main source of drawdown or low performance (e.g., overtrading due to high transaction costs, or wrong sector allocations). "
            "Formulate specific warnings and actionable recommendations for the CIO and the expert analysts. "
            "Write a concise audit report (max 150 words) focused on risk management."
        )
        return self.client.call_llm(self.system_prompt, user_prompt)

    def attack(self, own_report_v1, other_reports_v1, audit_report=""):
        user_prompt = (
            f"Your previous analysis report was: {own_report_v1}\n\n"
            f"Other analysts in the committee suggested the following:\n{other_reports_v1}\n\n"
        )
        if audit_report:
            user_prompt += f"[Risk Auditor Report]:\n{audit_report}\n\n"
            
        user_prompt += (
            "Identify any logical flaws, ignored variables, or risks in their reports under your domain expertise. "
            "Write a direct, constructive critique (max 100 words) pointing out these specific weaknesses, comparing their suggestions with the Risk Auditor Report."
        )
        return self.client.call_llm(self.system_prompt, user_prompt)

    def rebut_and_defend(self, own_parsed_v1, critiques_against_me, audit_report=""):
        initial_regime = own_parsed_v1.get("initial_regime", own_parsed_v1.get("regime", "sideways"))
        initial_confidence = own_parsed_v1.get("initial_confidence", own_parsed_v1.get("confidence", 0.50))
        analysis_report = own_parsed_v1.get("analysis_report", own_parsed_v1.get("reasoning", ""))

        user_prompt = (
            f"Your initial analysis was:\n"
            f"- Regime: {initial_regime}\n"
            f"- Confidence: {initial_confidence}\n"
            f"- Report: {analysis_report}\n\n"
            f"Critiques from other analysts targeting you directly:\n{critiques_against_me}\n\n"
        )
        if audit_report:
            user_prompt += f"[Risk Auditor Report]:\n{audit_report}\n\n"
            
        user_prompt += (
            "Review the critiques and the Risk Auditor Report. Defend your view (why they are wrong) or concede (acknowledge your flaw) and adjust your stance. "
            "Return a JSON response. Format your output as a markdown code block: ```json\n{\n  \"final_regime\": \"bull/bear/sideways/high_volatility\",\n  \"final_confidence\": 0.69,\n  \"rebuttal_or_concession_statement\": \"your statement\"\n}\n```\n"
            "CRITICAL REQUIREMENT: Do NOT copy-paste the example confidence score (0.69). You must determine a dynamic confidence score reflecting your actual certainty based on the data. "
            "The value for 'final_regime' MUST be exactly one of: 'bull', 'bear', 'sideways', or 'high_volatility'. "
            "Do NOT use hybrid or modified names (e.g., do NOT output 'bullish', 'bearish', 'bullish_sideway'). "
            "Do NOT use negative phrasing (e.g., do NOT output 'not bull', 'not bear', 'not sideways')."
        )
        return self.client.call_llm(self.system_prompt, user_prompt)


class FinDebateSystem:
    """
    Manages the committee debate protocol between Macro, Sentiment, and Technical agents,
    concluding with a final Judge Agent verdict.
    """
    def __init__(self):
        # Configure shared server pool for dynamic load balancing over both GPUs.
        # This allows multiple agents in parallel rounds (e.g. Macro & Sentiment) to run 
        # simultaneously on both GPU 0 (11434) and GPU 1 (11435) when idle.
        self.server_pool = OllamaServerPool(ports=[11434, 11435])
        
        # Use single model (qwen2.5:7b) for all agents (Analysts & Judge) to prevent model swapping latency and OOM.
        default_model = os.environ.get("OLLAMA_MODEL", "qwen2.5:7b")
        debate_model = os.environ.get("OLLAMA_DEBATE_MODEL", default_model)
        judge_model = os.environ.get("OLLAMA_JUDGE_MODEL", default_model)
        
        self.client_gpu0 = LLMClient(port=11434, failover_port=11435, server_pool=self.server_pool, model_name=debate_model)
        self.client_gpu1 = LLMClient(port=11435, failover_port=11434, server_pool=self.server_pool, model_name=judge_model)
        self.client = self.client_gpu0
        
        macro_prompt = (
            "You are a Senior Macroeconomic Analyst specializing in the Vietnamese economy and the VN30 market. "
            "Your role is to analyze macroeconomic indicators (e.g., GDP growth, CPI inflation, SBV policy rates, exchange rate pressures USD/VND, credit growth) and government policies (decrees, circulars). "
            "You MUST evaluate the macro impact on EACH of the 5 VN30 sectors individually: Financials (Banking/Securities), Materials (Steel/Construction), Tech, Real Estate, and Consumer (Retail/FMCG). "
            "Your output must focus purely on macroeconomic perspectives and policy transmission channels. "
            "CRITICAL CONSTRAINT: Focus exclusively on Vietnam. Do NOT reference Thailand or foreign markets. "
            "Use Chain-of-Thought reasoning: break down your analysis step-by-step before arriving at the final categorical regime. "
            "Always assign a dynamic confidence score reflecting the consistency of the macroeconomic signals (do NOT copy example numbers)."
        )
        
        sentiment_prompt = (
            "You are a Lead Quantitative Sentiment Strategist specializing in the Vietnamese stock market (VN30). "
            "Your role is to analyze investor sentiment indices, news headlines, retail investor psychology, and foreign investor net buy/sell flows. "
            "You MUST evaluate sentiment and market flows for EACH of the 5 VN30 sectors individually: Financials, Materials, Tech, Real Estate, and Consumer. "
            "Your output must focus purely on news sentiment and flow dynamics. "
            "CRITICAL CONSTRAINT: Focus exclusively on the Vietnamese market. Do not mention Thailand. "
            "Use Chain-of-Thought reasoning: analyze news sentiment contagion and cash flow indicators step-by-step before determining the regime. "
            "Always assign a dynamic confidence score reflecting the clarity and alignment of sentiment signals (do NOT copy example numbers)."
        )
        
        technical_prompt = (
            "You are a Chief Technical Analyst specializing in VN30 price charts and quantitative indicators. "
            "Your role is to analyze asset price action, moving averages (MA20, MA50), RSI, MACD, Bollinger Bands, and realized volatility. "
            "You MUST evaluate technical structures for EACH of the 5 VN30 sectors individually: Financials, Materials, Tech, Real Estate, and Consumer. "
            "Your output must focus purely on chart patterns, trend momentum, and volatility dynamics. "
            "CRITICAL CONSTRAINT: Focus exclusively on the Vietnamese stock market (VN30). Do not mention Thailand. "
            "Use Chain-of-Thought reasoning: assess support/resistance levels, trend alignment, and momentum dynamics step-by-step before outputting the regime. "
            "Always assign a dynamic confidence score reflecting the alignment of technical indicators across timeframes (do NOT copy example numbers)."
        )
 
        judge_prompt = (
            "You are the Chief Investment Officer (CIO) and Chairman of the VN30 Investment Committee. "
            "Your role is to synthesize the 3 expert analyses (Macro, Sentiment, Tech), check their claims for logical or quantitative consistency, and resolve any conflicts. "
            "Verify their claims against technical reality (e.g. if RSI is 50, reject claims of extreme oversold or overbought). "
            "Incorporate the Risk Auditor's warnings and recent portfolio performance to tilt the final allocation (e.g., reduce exposures or select defensive regimes if drawdown or transaction costs are high). "
            "CRITICAL CONSTRAINT: You must make a VN30-specific regime allocation and determine dynamic outlook scores and confidences for the 5 sectors: Financials, Materials, Tech, Real Estate, and Consumer. "
            "Do NOT reference Thailand. Focus exclusively on Vietnam. "
            "Always perform a deliberate, structured synthesis of the arguments before producing the final JSON. "
            "CRITICAL REQUIREMENT: Do NOT copy-paste the example confidence scores. Calculate dynamic, realistic confidence scores reflecting the degree of consensus and clarity of evidence."
        )
 
        auditor_prompt = (
            "You are a Chief Risk Officer (CRO) and Senior Risk Auditor of the VN30 Fund. "
            "Your sole responsibility is to monitor portfolio risk metrics (daily drawdown, transaction costs from turnover, concentration risk, and Rolling Sharpe ratio). "
            "You must identify potential structural failures, overtrading issues (high transaction fees), or wrong sector exposure. "
            "Identify the main source of risk and draft a critical warning report (max 150 words) to guide the experts and the CIO. "
            "Focus strictly on the VN30 portfolio and Vietnamese market conditions."
        )
        
        self.agents = {
            "macro": FinAgent("MacroAgent", macro_prompt, self.client_gpu0),
            "sentiment": FinAgent("SentimentAgent", sentiment_prompt, self.client_gpu1),
            "technical": FinAgent("TechnicalAgent", technical_prompt, self.client_gpu0),
            "judge": FinAgent("JudgeAgent", judge_prompt, self.client_gpu1),
            "auditor": FinAgent("RiskAuditorAgent", auditor_prompt, self.client_gpu0)
        }

    def validate_agent_response(self, parsed, round_type):
        """
        Ensures LLM response contains mandatory keys, correct values,
        and substantial content text. Raises ValueError if validation fails.
        """
        valid_regimes = ["bull", "bear", "sideways", "high_volatility"]
        
        if round_type == 1:
            for key in ["initial_regime", "initial_confidence", "analysis_report"]:
                if key not in parsed:
                    raise ValueError(f"Missing mandatory key: {key}")
            
            regime = str(parsed["initial_regime"]).strip().lower()
            if regime not in valid_regimes:
                raise ValueError(f"Invalid initial_regime value: '{regime}'")
                
            conf = float(parsed["initial_confidence"])
            if not (0.0 <= conf <= 1.0):
                raise ValueError(f"initial_confidence out of bounds: {conf}")
                
            report = str(parsed["analysis_report"]).strip()
            if len(report) < 20:
                raise ValueError(f"analysis_report content too short ({len(report)} chars)")
                
        elif round_type == 3:
            for key in ["final_regime", "final_confidence", "rebuttal_or_concession_statement"]:
                if key not in parsed:
                    raise ValueError(f"Missing mandatory key: {key}")
                    
            regime = str(parsed["final_regime"]).strip().lower()
            if regime not in valid_regimes:
                raise ValueError(f"Invalid final_regime value: '{regime}'")
                
            conf = float(parsed["final_confidence"])
            if not (0.0 <= conf <= 1.0):
                raise ValueError(f"final_confidence out of bounds: {conf}")
                
            rebuttal = str(parsed["rebuttal_or_concession_statement"]).strip()
            if len(rebuttal) < 20:
                raise ValueError(f"rebuttal content too short ({len(rebuttal)} chars)")
                
        elif round_type == 4:
            for key in ["regime", "confidence", "reasoning", "sector_outlook"]:
                if key not in parsed:
                    raise ValueError(f"Missing mandatory key: {key}")
                    
            regime = str(parsed["regime"]).strip().lower()
            if regime not in valid_regimes:
                raise ValueError(f"Invalid judge regime value: '{regime}'")
                
            conf = float(parsed["confidence"])
            if not (0.0 <= conf <= 1.0):
                raise ValueError(f"judge confidence out of bounds: {conf}")
                
            reasoning = str(parsed["reasoning"]).strip()
            if len(reasoning) < 20:
                raise ValueError(f"judge reasoning content too short ({len(reasoning)} chars)")
                
            outlook = parsed["sector_outlook"]
            if not isinstance(outlook, dict):
                raise ValueError("sector_outlook must be a dictionary")
            for sec in ["financials", "materials", "tech", "realestate", "consumer"]:
                if sec not in outlook:
                    raise ValueError(f"Missing sector in sector_outlook: {sec}")
                sec_data = outlook[sec]
                if not isinstance(sec_data, dict):
                    raise ValueError(f"Sector data for {sec} must be a dictionary containing score, regime, confidence")
                for sub_key in ["regime", "confidence", "score"]:
                    if sub_key not in sec_data:
                        raise ValueError(f"Missing {sub_key} in sector {sec} data")
                sec_reg = str(sec_data["regime"]).strip().lower()
                if sec_reg not in valid_regimes:
                    raise ValueError(f"Invalid regime '{sec_reg}' for sector {sec}")
                sec_conf = float(sec_data["confidence"])
                if not (0.0 <= sec_conf <= 1.0):
                    raise ValueError(f"confidence out of bounds for sector {sec}: {sec_conf}")
                sec_score = float(sec_data["score"])
                if not (-1.0 <= sec_score <= 1.0):
                    raise ValueError(f"score out of bounds for sector {sec}: {sec_score}")

    def generate_heuristic_fallback(self, role_name, round_type, data_context):
        """
        Rule-based heuristic fallback generator if LLM fails after retries.
        Generates realistic structured text analysis reports containing numerical data
        extracted from the context to prevent Judge decision pollution.
        """
        # Parse data context for key metrics
        rsi = 50.0
        price_change = 0.0
        volatility = 0.015
        
        if isinstance(data_context, dict):
            data_context = str(data_context)
            
        try:
            # Extract RSI (handles RSI(14): 58.2 or RSI: 58)
            rsi_match = re.search(r'RSI(?:\(14\))?\s*(?:at|is|>|<|=|\:)?\s*(\d+(?:\.\d+)?)', data_context, re.IGNORECASE)
            if rsi_match:
                rsi = float(rsi_match.group(1))
            # Extract price change
            pc_match = re.search(r'price_change\s*(?:at|is|>|<|=|\:)?\s*(-?\d+(?:\.\d+)?%?)', data_context, re.IGNORECASE)
            if pc_match:
                pc_str = pc_match.group(1).replace('%', '')
                price_change = float(pc_str) / 100.0 if '%' in pc_match.group(1) else float(pc_str)
            # Extract volatility (handles Volatility (20d): 2.50% or volatility: 0.03)
            vol_match = re.search(r'volatility(?:\(20d\))?\s*(?:at|is|>|<|=|\:)?\s*(-?\d+(?:\.\d+)?%?)', data_context, re.IGNORECASE)
            if vol_match:
                vol_str = vol_match.group(1).replace('%', '')
                volatility = float(vol_str) / 100.0 if '%' in vol_match.group(1) else float(vol_str)
        except Exception as e:
            logging.warning(f"Error parsing data_context for heuristic: {e}")

        # Classify regime based on metrics
        if rsi > 70 or price_change > 0.03:
            regime = "bull"
            confidence = 0.82
            report = f"Technical indicators show strongly bullish trend. VN30 Index exhibits upward breakout momentum with RSI at {rsi:.1f}. Moving averages are fully aligned upward."
            critique = f"Expert committee reports show overall bullish consensus. RSI at {rsi:.1f} strongly supports long positions."
            rebuttal = f"Our stance remains firmly Bullish. Market momentum is verified by RSI at {rsi:.1f} and volume spikes. High confidence of 82%."
        elif rsi < 30 or price_change < -0.03:
            regime = "bear"
            confidence = 0.85
            report = f"Technical indicators show severe bearish trend. VN30 Index exhibits downward breakdown with RSI at {rsi:.1f}. Major support levels breached."
            critique = f"Committee arguments ignore macro breakdown. Bearish pressures are dominant. Volatility is rising."
            rebuttal = f"We maintain a defensive Bearish allocation. Downward price action is confirmed by RSI at {rsi:.1f}. Protecting assets is key."
        elif volatility > 0.025:
            regime = "high_volatility"
            confidence = 0.75
            report = f"Market experiencing a high volatility regime. Bollinger Bands are expanding with daily price change of {price_change*100:.1f}%. Realized volatility sits at {volatility*100:.1f}%."
            critique = f"Other members overlook the elevated volatility of {volatility*100:.1f}%. Standard trend models will fail."
            rebuttal = f"A defensive minimum-variance strategy is required. Volatility remains high at {volatility*100:.1f}%. Lowering sector allocations."
        else:
            regime = "sideways"
            confidence = 0.58
            report = f"Market indicators show sideways consolidation. RSI sits neutrally at {rsi:.1f}. Daily returns are flat around {price_change*100:.1f}%. Moving averages are crossing horizontally."
            critique = f"No clear breakout signal. Sticking to trend following is risky here. Neutral posture is advised."
            rebuttal = f"We maintain a neutral sideways outlook. Rebalancing inside a range is the optimal choice. Conf: 58%."

        if round_type == 1:
            mock_dict = {
                "initial_regime": regime,
                "initial_confidence": confidence,
                "analysis_report": f"[{role_name} Fallback] {report}"
            }
        elif round_type == 2:
            return f"[{role_name} Fallback Critique] {critique}"
        elif round_type == 3:
            mock_dict = {
                "final_regime": regime,
                "final_confidence": confidence,
                "rebuttal_or_concession_statement": f"[{role_name} Fallback Rebuttal] {rebuttal}"
            }
        else:
            mock_dict = {
                "regime": regime,
                "confidence": confidence,
                "reasoning": f"[{role_name} Fallback Verdict] CIO Judge resolved conflicts. Selected {regime} due to RSI={rsi:.1f} and volatility={volatility*100:.1f}%.",
                "sector_outlook": {
                    "financials": {"regime": regime, "confidence": confidence, "score": 0.0},
                    "materials": {"regime": regime, "confidence": confidence, "score": 0.0},
                    "tech": {"regime": regime, "confidence": confidence, "score": 0.0},
                    "realestate": {"regime": regime, "confidence": confidence, "score": 0.0},
                    "consumer": {"regime": regime, "confidence": confidence, "score": 0.0}
                }
            }
            
        return json.dumps(mock_dict)

    def log_debate_failure(self, agent_name, round_name, exception, data_context):
        """
        Appends debug logs to data/results/debate_fallback_debug.log on failure.
        """
        append_fallback_log("DEBATE_ROUND_FAILURE", agent_name, f"Round {round_name} failed: {exception}", data_context)

    def execute_agent_with_safety(self, agent, func, *args, round_type=1):
        """
        Wraps LLM call with Quality Gate checks, 3 retries, and cross-port failover.
        Falls back to Heuristic if all retries fail.
        """
        last_exception = None
        for attempt in range(3):
            try:
                raw_res = func(*args)
                
                # Round 2 returns plain text critique
                if round_type == 2:
                    content = str(raw_res).strip()
                    if len(content) < 30:
                        raise ValueError(f"Critique content too short ({len(content)} chars)")
                    return raw_res, {"critique": content}
                
                parsed = self.parse_json_response(raw_res)
                self.validate_agent_response(parsed, round_type)
                return raw_res, parsed
                
            except Exception as e:
                last_exception = e
                logging.warning(f"Quality Check failed for {agent.role_name} in Round {round_type} (Attempt {attempt+1}/3): {e}")
                if attempt < 2:
                    # Trigger failover to alternate port
                    agent.client.toggle_failover()
                    time.sleep(1.0 * (attempt + 1))
                    
        # Max retries exceeded -> Log failure
        self.log_debate_failure(agent.role_name, f"Round {round_type}", last_exception, args[0])
        # Generate Heuristic Fallback
        fallback_res = self.generate_heuristic_fallback(agent.role_name, round_type, args[0])
        if round_type == 2:
            return fallback_res, {"critique": fallback_res}
        return fallback_res, self.parse_json_response(fallback_res)

    def parse_json_response(self, text_response):
        """
        Defensively extracts and parses JSON from LLM output.
        Splits response by code block delimiters and iterates in reverse order
        to automatically recover the last valid JSON block if the LLM restarted generation.
        Returns a self-healing dictionary with all expected keys to prevent downstream AttributeError.
        """
        fallback_dict = {
            "regime": "sideways", "confidence": 0.50, "reasoning": "Parse failure fallback.",
            "initial_regime": "sideways", "initial_confidence": 0.50, "analysis_report": "Parse failure fallback.",
            "final_regime": "sideways", "final_confidence": 0.50, "rebuttal_or_concession_statement": "Parse failure fallback."
        }
        if not text_response:
            return fallback_dict
            
        # Split response by markdown code block indicators
        parts = re.split(r'```(?:json)?', text_response)
        
        exceptions = []
        for part in reversed(parts):
            cleaned = part.strip()
            
            # Remove thinking blocks if present in this part
            if "<think>" in cleaned and "</think>" in cleaned:
                subparts = cleaned.split("</think>", 1)
                if len(subparts) > 1:
                    cleaned = subparts[1]
            elif "<think>" in cleaned:
                subparts = cleaned.split("<think>", 1)
                if len(subparts) > 1:
                    cleaned = subparts[1]
                    
            cleaned = cleaned.strip()
            if "{" not in cleaned:
                continue
                
            # Escape raw control characters inside string literals before parsing
            cleaned = escape_json_string_literals(cleaned)
            cleaned = fix_missing_commas(cleaned)
            
            # 1. Try standard json.loads
            try:
                parsed = json.loads(cleaned)
                return {**fallback_dict, **parsed}
            except Exception as e:
                exceptions.append(f"json.loads: {str(e)}")
                
            # 2. Try ast.literal_eval (handles single quotes)
            try:
                import ast
                parsed = ast.literal_eval(cleaned)
                if isinstance(parsed, dict):
                    return {**fallback_dict, **parsed}
            except Exception as e:
                exceptions.append(f"ast.literal_eval: {str(e)}")
                
            # 3. Try to search for the first '{' and last '}' inside this part
            try:
                match = re.search(r'\{.*\}', cleaned, re.DOTALL)
                if match:
                    json_str = match.group(0)
                    try:
                        parsed = json.loads(json_str)
                        return {**fallback_dict, **parsed}
                    except Exception as e:
                        exceptions.append(f"regex+json: {str(e)}")
                    try:
                        import ast
                        parsed = ast.literal_eval(json_str)
                        if isinstance(parsed, dict):
                            return {**fallback_dict, **parsed}
                    except Exception as e:
                        exceptions.append(f"regex+ast: {str(e)}")
            except Exception as e:
                exceptions.append(f"regex_search: {str(e)}")
                
        # Log the failure with the raw response snippet for troubleshooting
        snippet = str(text_response).replace('\n', ' ')
        err_msg = f"Failed to parse LLM JSON response. Errors: {'; '.join(exceptions)}"
        logging.warning(f"{err_msg}. Raw: {snippet}... Using fallback.")
        append_fallback_log("JSON_PARSE_FAILURE", "FinDebateSystem", err_msg, text_response)
        return fallback_dict

    def run_debate(self, macro_data, sentiment_data, technical_data, risk_data_context="", performance_history=""):
        """
        Coordinates the 4-round debate protocol with a final Judge verdict.
        Guarantees complete transcript structure to the Judge.
        Runs Risk Auditor Agent if risk data is provided.
        """
        logging.info("Starting committee debate protocol...")
        from concurrent.futures import ThreadPoolExecutor
        
        # --- Run Risk Auditor Agent ---
        audit_report = ""
        if risk_data_context and len(risk_data_context.strip()) > 5:
            logging.info("Running Risk Auditor Agent...")
            try:
                audit_report = self.agents["auditor"].audit_portfolio_risk(risk_data_context)
                logging.info(f"Risk Audit Report generated:\n{audit_report}")
            except Exception as e:
                logging.warning(f"Risk Auditor Agent failed: {e}. Defaulting to empty feedback.")
                audit_report = f"[Audit Warning] Portfolio underperformance detected. Focus on capital preservation and minimizing turnover."
        
        # --- Round 1: Independent Construction ---
        with ThreadPoolExecutor(max_workers=3) as executor:
            future_macro_r1 = executor.submit(self.execute_agent_with_safety, self.agents["macro"], self.agents["macro"].analyze, macro_data, audit_report, round_type=1)
            future_sent_r1 = executor.submit(self.execute_agent_with_safety, self.agents["sentiment"], self.agents["sentiment"].analyze, sentiment_data, audit_report, round_type=1)
            future_tech_r1 = executor.submit(self.execute_agent_with_safety, self.agents["technical"], self.agents["technical"].analyze, technical_data, audit_report, round_type=1)
            
            macro_r1_raw, macro_parsed1 = future_macro_r1.result()
            sent_r1_raw, sent_parsed1 = future_sent_r1.result()
            tech_r1_raw, tech_parsed1 = future_tech_r1.result()
            
        # Extract clean text analysis report
        macro_report = macro_parsed1.get("analysis_report")
        sent_report = sent_parsed1.get("analysis_report")
        tech_report = tech_parsed1.get("analysis_report")
        
        # --- Round 2: Cross-Examination/Attack ---
        other_than_macro = f"Sentiment Analyst: {sent_report}\nTechnical Analyst: {tech_report}"
        other_than_sent = f"Macro Analyst: {macro_report}\nTechnical Analyst: {tech_report}"
        other_than_tech = f"Macro Analyst: {macro_report}\nSentiment Analyst: {sent_report}"
        
        with ThreadPoolExecutor(max_workers=3) as executor:
            future_macro_r2 = executor.submit(self.execute_agent_with_safety, self.agents["macro"], self.agents["macro"].attack, macro_report, other_than_macro, audit_report, round_type=2)
            future_sent_r2 = executor.submit(self.execute_agent_with_safety, self.agents["sentiment"], self.agents["sentiment"].attack, sent_report, other_than_sent, audit_report, round_type=2)
            future_tech_r2 = executor.submit(self.execute_agent_with_safety, self.agents["technical"], self.agents["technical"].attack, tech_report, other_than_tech, audit_report, round_type=2)
            
            macro_r2_raw, macro_parsed2 = future_macro_r2.result()
            sent_r2_raw, sent_parsed2 = future_sent_r2.result()
            tech_r2_raw, tech_parsed2 = future_tech_r2.result()
            
        macro_critique = macro_parsed2.get("critique")
        sent_critique = sent_parsed2.get("critique")
        tech_critique = tech_parsed2.get("critique")
        
        # --- Round 3: Rebuttal & Defense ---
        critique_to_macro = f"Sentiment Analyst critique: {sent_critique}\nTechnical Analyst critique: {tech_critique}"
        critique_to_sent = f"Macro Analyst critique: {macro_critique}\nTechnical Analyst critique: {tech_critique}"
        critique_to_tech = f"Macro Analyst critique: {macro_critique}\nSentiment Analyst critique: {sent_critique}"
        
        with ThreadPoolExecutor(max_workers=3) as executor:
            future_macro_r3 = executor.submit(self.execute_agent_with_safety, self.agents["macro"], self.agents["macro"].rebut_and_defend, macro_parsed1, critique_to_macro, audit_report, round_type=3)
            future_sent_r3 = executor.submit(self.execute_agent_with_safety, self.agents["sentiment"], self.agents["sentiment"].rebut_and_defend, sent_parsed1, critique_to_sent, audit_report, round_type=3)
            future_tech_r3 = executor.submit(self.execute_agent_with_safety, self.agents["technical"], self.agents["technical"].rebut_and_defend, tech_parsed1, critique_to_tech, audit_report, round_type=3)
            
            macro_r3_raw, macro_parsed3 = future_macro_r3.result()
            sent_r3_raw, sent_parsed3 = future_sent_r3.result()
            tech_r3_raw, tech_parsed3 = future_tech_r3.result()
            
        macro_rebuttal = macro_parsed3.get("rebuttal_or_concession_statement")
        sent_rebuttal = sent_parsed3.get("rebuttal_or_concession_statement")
        tech_rebuttal = tech_parsed3.get("rebuttal_or_concession_statement")
        
        # --- Build clean, validated transcript for Judge ---
        full_debate_transcript = (
            f"=== ROUND 1: INDEPENDENT ANALYSIS ===\n"
            f"Macro Analyst Report:\n{macro_report}\n\n"
            f"Sentiment Analyst Report:\n{sent_report}\n\n"
            f"Technical Analyst Report:\n{tech_report}\n\n"
            f"=== ROUND 2: CRITIQUES & ATTACKS ===\n"
            f"Macro Analyst critique of others:\n{macro_critique}\n\n"
            f"Sentiment Analyst critique of others:\n{sent_critique}\n\n"
            f"Technical Analyst critique of others:\n{tech_critique}\n\n"
            f"=== ROUND 3: REBUTTALS & DEFENSE ===\n"
            f"Macro Analyst response:\n{macro_rebuttal}\n\n"
            f"Sentiment Analyst response:\n{sent_rebuttal}\n\n"
            f"Technical Analyst response:\n{tech_rebuttal}\n"
        )
        
        # Ensure transcript is fully populated and valid before transferring to Judge CIO
        for check_name, content in [
            ("macro_report", macro_report), ("sent_report", sent_report), ("tech_report", tech_report),
            ("macro_critique", macro_critique), ("sent_critique", sent_critique), ("tech_critique", tech_critique),
            ("macro_rebuttal", macro_rebuttal), ("sent_rebuttal", sent_rebuttal), ("tech_rebuttal", tech_rebuttal)
        ]:
            if not content or len(str(content).strip()) < 10:
                msg = f"Transcript integrity validation failed! Field '{check_name}' is corrupted or empty."
                logging.error(msg)
                append_fallback_log("TRANSCRIPT_CORRUPTION", "FinDebateSystem", msg, full_debate_transcript)
                # Force emergency heuristic replace to guarantee Judge works
                full_debate_transcript = full_debate_transcript.replace(str(content), f"[Emergency Heuristic Correction] Technical data dictates range-bound market with neutral sentiment.")
        
        user_prompt = ""
        if audit_report:
            user_prompt += (
                f"Below is the Risk Audit Report from the Senior Risk Auditor:\n"
                f"---------------------\n"
                f"{audit_report}\n"
                f"---------------------\n\n"
            )
        if performance_history:
            user_prompt += (
                f"Below is the recent portfolio performance history (last few trading steps):\n"
                f"---------------------\n"
                f"{performance_history}\n"
                f"---------------------\n\n"
            )
            
        user_prompt += (
            "Below is the complete 3-round debate transcript of the expert committee:\n"
            "---------------------\n"
            f"DEBATE TRANSCRIPT:\n{full_debate_transcript}\n"
            "---------------------\n\n"
            "Evaluate the quality of each party's arguments:\n"
            "1. Check if any expert made unrealistic data claims (e.g., RSI 80 is oversold, or 5% daily volatility is Sideways) to reject or correct them.\n"
            "2. Assess which side presented more convincing data-driven arguments through cross-examination.\n"
            "3. Take into account the recent portfolio performance (Sharpe Ratio and returns) to weight the experts' arguments (e.g., if the portfolio has been suffering drawdowns under specific regimes, weight the opinions of experts who advocate that regime more critically).\n"
            "4. Formulate an outlook score (float -1.0 to 1.0), regime ('bull', 'bear', 'sideways', 'high_volatility'), and confidence (float 0.0-1.0) for each of the 5 sectors (financials, materials, tech, realestate, consumer).\n\n"
            "Provide your final verdict as a clean JSON block containing: "
            "'regime' (general market), 'confidence' (float 0.0-1.0), 'reasoning' (string explanation), "
            "and 'sector_outlook' (a dictionary mapping each of the 5 lowercase sector names to their dictionary containing regime, confidence, and score).\n"
            "Format your output as a markdown code block: ```json\n{\n  \"regime\": \"bull/bear/sideways/high_volatility\",\n  \"confidence\": 0.76,\n  \"reasoning\": \"your detailed explanation\",\n  \"sector_outlook\": {\n    \"financials\": {\"regime\": \"sideways\", \"confidence\": 0.63, \"score\": 0.15},\n    \"materials\": {\"regime\": \"bear\", \"confidence\": 0.68, \"score\": -0.35},\n    \"tech\": {\"regime\": \"bull\", \"confidence\": 0.79, \"score\": 0.65},\n    \"realestate\": {\"regime\": \"bull\", \"confidence\": 0.72, \"score\": 0.50},\n    \"consumer\": {\"regime\": \"sideways\", \"confidence\": 0.54, \"score\": 0.05}\n  }\n}\n```\n"
            "CRITICAL REQUIREMENT: Do NOT copy-paste the example confidence values (0.76, 0.63, 0.68, etc.). You must evaluate the debate arguments and the data dynamically to calculate unique and realistic confidence scores for the general market and each individual sector. "
            "The value for 'regime' MUST be exactly one of: 'bull', 'bear', 'sideways', or 'high_volatility'. "
            "Do NOT use hybrid or modified names (e.g., do NOT output 'bullish', 'bearish', 'bullish_sideway'). "
            "Do NOT use negative phrasing (e.g., do NOT output 'not bull', 'not bear', 'not sideways')."
        )
        
        # --- Round 4: Judge Verdict & AI Verification ---
        # Execute Judge call with standard safety parameters, incorporating the audit_report as feedback
        judge_raw, judge_parsed = self.execute_agent_with_safety(self.agents["judge"], self.agents["judge"].client.call_llm, self.agents["judge"].system_prompt, user_prompt, round_type=4)
        
        raw_regime = judge_parsed.get("regime", "sideways").strip().lower()
        winning_regime = "sideways"
        
        # Clean potential punctuation/separators
        normalized = raw_regime.replace("_", "").replace("-", "")
        
        if normalized in ["bull", "bear", "sideways", "high_volatility"]:
            winning_regime = normalized
        else:
            # Fallback to substring matching if the agent didn't return a clean string
            if "highvolatility" in normalized or "volatil" in normalized:
                winning_regime = "high_volatility"
            elif "bear" in normalized:
                winning_regime = "bear"
            elif "bull" in normalized:
                winning_regime = "bull"
            elif "sideway" in normalized:
                winning_regime = "sideways"
            else:
                winning_regime = "sideways"
            
        avg_confidence = float(judge_parsed.get("confidence", 0.50))
        reasoning = judge_parsed.get("reasoning", "Consensus by Judge.")
        
        final_result = {
            "regime": winning_regime,
            "confidence": avg_confidence,
            "reasoning": reasoning,
            "sector_outlook": judge_parsed.get("sector_outlook", {
                "financials": 0.0,
                "materials": 0.0,
                "tech": 0.0,
                "realestate": 0.0,
                "consumer": 0.0
            })
        }
        
        logging.info(f"Debate complete. Final consensus: {winning_regime.upper()} (Confidence: {avg_confidence:.2f})")
        return final_result

if __name__ == "__main__":
    debate_sys = FinDebateSystem()
    result = debate_sys.run_debate(
        macro_data="GDP growth 6.5%, inflation 3.2%, stable SBV interest rates.",
        sentiment_data="News sentiment score is +0.42. Strong domestic retail investment.",
        technical_data="VN30 Index is crossing above the 50-day moving average. RSI at 58."
    )
    print("Test Result:", result)
