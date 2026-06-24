"""
DeepSeek Quant — Configuration
幻方量化基因注入：严格的风控参数、凯利公式仓位管理
"""
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
REPORTS_DIR = ROOT / "reports"

# ============ 数据配置 ============
CRYPTO_SYMBOLS = ["BTC/USDT", "ETH/USDT", "SOL/USDT", "BNB/USDT", "DOGE/USDT"]
CRYPTO_LOOKBACK_DAYS = 365 * 2

STOCK_SYMBOLS = ["SPY", "QQQ", "AAPL", "NVDA", "TSLA"]

# ============ 策略配置 ============
@dataclass
class MomentumConfig:
    name: str = "dual_momentum"
    fast_window: int = 20
    slow_window: int = 50
    signal_window: int = 200
    volatility_filter: bool = True


@dataclass
class MeanReversionConfig:
    name: str = "bollinger_bands"
    bb_window: int = 20
    bb_std: float = 2.0
    rsi_window: int = 14
    rsi_oversold: int = 30
    rsi_overbought: int = 70


@dataclass
class GridConfig:
    name: str = "grid"
    grid_levels: int = 10
    upper_price: float | None = None
    lower_price: float | None = None


@dataclass
class StatArbConfig:
    name: str = "stat_arb"
    z_score_entry: float = 2.0
    z_score_exit: float = 0.5
    half_life_window: int = 20
    hedge_ratio_window: int = 60


# ============ 回测 & 风控 ============
INITIAL_CAPITAL = 100_000.0
COMMISSION = 0.001
SLIPPAGE = 0.0005
RISK_FREE_RATE = 0.03
POSITION_SIZE_PCT = 0.20
MAX_DRAWDOWN_LIMIT = 0.25
KELLY_FRACTION = 0.5
STOP_LOSS_PCT = 0.05
TAKE_PROFIT_PCT = 0.15
VAR_CONFIDENCE = 0.95
MAX_LEVERAGE = 1.0
