"""
均值回归策略 — 价格总会回归均值
实现：
  1. 布林带 — 触碰下轨买入，上轨卖出
  2. RSI — 超卖买入，超买卖出
  3. 结合信号 — 布林带 + RSI 双重确认
"""
import pandas as pd
import numpy as np
from src.strategies.base import Strategy
from src.config import MeanReversionConfig


class BollingerBandsStrategy(Strategy):
    """
    布林带均值回归
    - 价格跌破下轨 → 超卖 → 买入
    - 价格突破上轨 → 超买 → 卖出
    - 回到中轨 → 平仓
    """

    def __init__(self, config: MeanReversionConfig | None = None):
        super().__init__(name="bollinger_bands")
        self.cfg = config or MeanReversionConfig()

    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        close = data["close"]
        ma = close.rolling(self.cfg.bb_window).mean()
        std = close.rolling(self.cfg.bb_window).std()
        upper = ma + self.cfg.bb_std * std
        lower = ma - self.cfg.bb_std * std

        signals = pd.Series(0, index=data.index)

        # 入场：价格跌破下轨
        signals[close < lower] = 1
        # 出场/做空：价格突破上轨
        signals[close > upper] = -1
        # 回归中轨：平仓
        crossed_up = (close > ma) & (close.shift(1) <= ma)
        crossed_down = (close < ma) & (close.shift(1) >= ma)
        signals[crossed_up] = 0  # 如果持空仓则平仓
        signals[crossed_down] = 0

        # 实现持仓持续
        position = pd.Series(0.0, index=data.index)
        current = 0.0
        for i in range(1, len(signals)):
            if signals.iloc[i] == 1:
                current = 1.0
            elif signals.iloc[i] == -1:
                current = -1.0
            # 否则保持
            position.iloc[i] = current

        return position


class RSIStrategy(Strategy):
    """
    RSI 均值回归
    - RSI < 30 → 超卖 → 买入
    - RSI > 70 → 超买 → 卖出
    - RSI 回到 50 → 平仓
    """

    def __init__(self, config: MeanReversionConfig | None = None):
        super().__init__(name="rsi")
        self.cfg = config or MeanReversionConfig()

    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        close = data["close"]
        delta = close.diff()
        gain = delta.clip(lower=0)
        loss = -delta.clip(upper=0)
        avg_gain = gain.ewm(alpha=1 / self.cfg.rsi_window, adjust=False).mean()
        avg_loss = loss.ewm(alpha=1 / self.cfg.rsi_window, adjust=False).mean()
        rs = avg_gain / avg_loss.replace(0, np.nan)
        rsi = 100 - (100 / (1 + rs))

        signals = pd.Series(0, index=data.index)
        signals[rsi < self.cfg.rsi_oversold] = 1
        signals[rsi > self.cfg.rsi_overbought] = -1

        # 持仓持续
        position = pd.Series(0.0, index=data.index)
        current = 0.0
        for i in range(1, len(signals)):
            if signals.iloc[i] == 1:
                current = 1.0
            elif signals.iloc[i] == -1:
                current = -1.0
            elif (rsi.iloc[i] > 45) and (rsi.iloc[i] < 55):
                current = 0.0
            position.iloc[i] = current

        return position


class BBRSICombinedStrategy(Strategy):
    """布林带 + RSI 双重确认 — 减少假信号"""

    def __init__(self, config: MeanReversionConfig | None = None):
        super().__init__(name="bb_rsi_combo")
        self.bb = BollingerBandsStrategy(config)
        self.rsi = RSIStrategy(config)

    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        bb_sig = self.bb.generate_signals(data)
        rsi_sig = self.rsi.generate_signals(data)

        combined = pd.Series(0, index=data.index)
        # 两者都看多才做多
        combined[(bb_sig == 1) & (rsi_sig == 1)] = 1
        # 两者都看空才做空
        combined[(bb_sig == -1) & (rsi_sig == -1)] = -1
        return combined
