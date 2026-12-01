"""
Central configuration for Hybrid ML + SMC Trading System
"""

from pathlib import Path
import os
from typing import List

# ==================== PATHS ====================
BASE_DIR = Path(__file__).parent
DATA_DIR = Path(os.getenv("HYBRID_DATA_DIR", BASE_DIR / "data")).expanduser()
MODELS_DIR = Path(os.getenv("HYBRID_MODELS_DIR", BASE_DIR / "models")).expanduser()
LOGS_DIR = Path(os.getenv("HYBRID_LOGS_DIR", BASE_DIR / "logs")).expanduser()

for d in [DATA_DIR, MODELS_DIR, LOGS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# ==================== SERVER ====================
SERVER_HOST = os.getenv("HYBRID_SERVER_HOST", "0.0.0.0")
SERVER_PORT = int(os.getenv("PORT", os.getenv("HYBRID_SERVER_PORT", "8000")))
API_KEY = os.getenv("HYBRID_API_KEY", "")
REQUEST_TIMEOUT = 2.5                               # seconds
SESSION_TIMEZONE = "UTC"
MIN_CANDLES = 50
MAX_CANDLES = 5000

# ==================== TRADING DEFAULTS ====================
DEFAULT_SYMBOL = "EURUSD"
DEFAULT_TIMEFRAME = "M1"
MAX_POSITIONS = 4
DEFAULT_LOT = 0.01
RISK_PERCENT = 0.25
MIN_CONFIDENCE = 0.62
MAX_SPREAD_POINTS = 35.0

# Scalping bias (more active)
SCALP_ENABLED = True
SCALP_TP_ATR = 0.85
SCALP_SL_ATR = 0.65
SCALP_MIN_RR = 1.15
MAX_HOLD_BARS_SCALP = 12

# Structure / swing
SWING_STRENGTH = 3
STRUCTURE_LOOKBACK = 120
OB_LOOKBACK = 60
FVG_LOOKBACK = 50
ZONE_EXTEND_BARS = 30

# Indicators
EMA_FAST = 8
EMA_MID = 20
EMA_SLOW = 50
RSI_PERIOD = 14
ATR_PERIOD = 14
MACD_FAST = 12
MACD_SLOW = 26
MACD_SIGNAL = 9

# Multi-timeframe
HTF1 = "M15"
HTF2 = "H1"

# ML
ML_MODEL_PATH = MODELS_DIR / "xgb_signal_model.json"
FEATURE_HISTORY_PATH = DATA_DIR / "feature_history.parquet"
TRADE_LOG_PATH = DATA_DIR / "trade_outcomes.csv"
MIN_SAMPLES_TRAIN = 80
RETRAIN_EVERY_N_TRADES = 25
ONLINE_LEARNING = True

# Risk
DAILY_LOSS_PERCENT = 2.0
DAILY_PROFIT_LOCK = 3.5
USE_BREAK_EVEN = True
BE_TRIGGER_ATR = 0.8
TRAIL_START_ATR = 1.2
TRAIL_ATR_MULT = 0.7

# Feature weights (initial – ML will adapt)
INITIAL_WEIGHTS = {
    "ema_alignment": 1.0,
    "rsi_momentum": 0.9,
    "macd_hist": 0.85,
    "pattern_strength": 1.1,
    "bos_choch": 1.3,
    "liquidity_sweep": 1.25,
    "order_block_prox": 1.15,
    "fvg_prox": 1.05,
    "mtf_confluence": 1.2,
    "volatility_regime": 0.7,
}

# Allowed symbols for training / inference
ALLOWED_SYMBOLS: List[str] = [
    "EURUSD", "GBPUSD", "USDJPY", "AUDUSD", "USDCAD",
    "XAUUSD", "BTCUSD", "NAS100", "US30"
]