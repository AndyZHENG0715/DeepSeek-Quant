"""
动量策略 — 趋势是你的朋友
实现：
  1. 双重动量 (绝对 + 相对)
  2. MACD 金叉死叉
  3. 移动平均线交叉 + 波动率过滤器
"""
import pandas as pd
import numpy as np
from src.strategies.base import Strategy
from src.config import MomentumConfig


class DualMomentumStrategy(Strategy):
    """
    双重动量 — Gary Antonacci 经典策略
    - 绝对动量: 价格 > 200日均线才入场
    - 相对动量: 选过去N天表现最强的资产
    """

    def __init__(self, config: MomentumConfig | None = None):
        super().__init__(name="dual_momentum")
        self.cfg = config or MomentumConfig()

    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        close = data["close"]
        fast_ma = close.rolling(self.cfg.fast_window).mean()
        slow_ma = close.rolling(self.cfg.slow_window).mean()
        signal_ma = close.rolling(self.cfg.signal_window).mean()

        signals = pd.Series(0, index=data.index)

        # 绝对动量过滤: 价格必须在200日均线上方
        absolute_ok = close > signal_ma

        # 相对动量: 短期均线 > 长期均线
        relative_ok = fast_ma > slow_ma

        signals[absolute_ok & relative_ok] = 1

        # 波动率过滤：波动太大时不交易
        if self.cfg.volatility_filter:
            vol = close.pct_change().rolling(self.cfg.fast_window).std()
            vol_median = vol.rolling(self.cfg.slow_window).median()
            signals[vol > vol_median * 1.5] = 0

        return signals


class MACDStrategy(Strategy):
    """
    MACD 策略
    MACD线 = EMA12 - EMA26
    信号线 = EMA9(MACD)
    金叉买入，死叉卖出
    """

    def __init__(self, fast: int = 12, slow: int = 26, signal: int = 9):
        super().__init__(name="macd")
        self.fast = fast
        self.slow = slow
        self.signal = signal

    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        close = data["close"]
        ema_fast = close.ewm(span=self.fast, adjust=False).mean()
        ema_slow = close.ewm(span=self.slow, adjust=False).mean()
        macd_line = ema_fast - ema_slow
        signal_line = macd_line.ewm(span=self.signal, adjust=False).mean()

        signals = pd.Series(0, index=data.index)
        # 金叉
        crossover = (macd_line > signal_line) & (macd_line.shift(1) <= signal_line.shift(1))
        signals[crossover] = 1
        # 死叉
        crossunder = (macd_line < signal_line) & (macd_line.shift(1) >= signal_line.shift(1))
        signals[crossunder] = -1

        # 持仓维持
        position = signals.replace(0, np.nan).ffill().fillna(0)
        return position


class MACrossStrategy(Strategy):
    """均线交叉策略 — 经典双均线"""

    def __init__(self, fast: int = 20, slow: int = 50):
        super().__init__(name=f"ma_cross_{fast}_{slow}")
        self.fast = fast
        self.slow = slow

    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        close = data["close"]
        ma_fast = close.rolling(self.fast).mean()
        ma_slow = close.rolling(self.slow).mean()

        signals = pd.Series(0, index=data.index)
        signals[ma_fast > ma_slow] = 1
        signals[ma_fast < ma_slow] = -1
        return signals
