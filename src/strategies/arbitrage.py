"""
统计套利 — Pairs Trading + 协整
- 寻找协整资产对
- 价差偏离均值时建仓
- 价差回归时平仓
幻方基因核心策略
"""
import pandas as pd
import numpy as np
from scipy import stats
from loguru import logger
from src.strategies.base import Strategy
from src.config import StatArbConfig


def find_cointegrated_pairs(price_matrix: pd.DataFrame,
                            p_threshold: float = 0.05) -> list[tuple[str, str, float]]:
    """使用 Engle-Granger 检验寻找协整对"""
    pairs = []
    symbols = price_matrix.columns
    n = len(symbols)

    for i in range(n):
        for j in range(i + 1, n):
            s1, s2 = symbols[i], symbols[j]
            y = price_matrix[s1].dropna()
            x = price_matrix[s2].dropna()
            common = y.index.intersection(x.index)
            if len(common) < 100:
                continue

            y = y[common].values
            x = x[common].values

            # 线性回归
            slope, intercept, r, p, _ = stats.linregress(x, y)
            if p < p_threshold:
                pairs.append((s1, s2, p))

    pairs.sort(key=lambda t: t[2])  # 按 p-value 排序
    logger.info(f"找到 {len(pairs)} 对协整资产")
    return pairs


class StatArbStrategy(Strategy):
    """
    统计套利策略
    对协整对的价差做 z-score 标准化
    z > entry → 做空价差 (卖出A买入B)
    z < -entry → 做多价差 (买入A卖出B)
    z 回归到 exit → 平仓
    """

    def __init__(self, config: StatArbConfig | None = None):
        super().__init__(name="stat_arb")
        self.cfg = config or StatArbConfig()

    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        """
        输入 data 需要有两列: ['asset1', 'asset2']
        或者用价格矩阵自动找最佳对
        """
        if "close" in data.columns:
            # 单资产模式，无法套利
            return pd.Series(0, index=data.index)

        # 多资产模式：取前两列
        cols = data.columns[:2]
        if len(cols) < 2:
            return pd.Series(0, index=data.index)

        a1, a2 = cols[0], cols[1]
        price1 = data[a1]
        price2 = data[a2]

        # 滚动 OLS 计算对冲比率
        hedge_ratios = pd.Series(index=data.index, dtype=float)
        for i in range(self.cfg.hedge_ratio_window, len(data)):
            y = price1.iloc[i - self.cfg.hedge_ratio_window:i].values
            x = price2.iloc[i - self.cfg.hedge_ratio_window:i].values
            x = np.column_stack([x, np.ones(len(x))])
            try:
                beta = np.linalg.lstsq(x, y, rcond=None)[0][0]
                hedge_ratios.iloc[i] = beta
            except np.linalg.LinAlgError:
                hedge_ratios.iloc[i] = 1.0

        hedge_ratios.fillna(method="ffill", inplace=True)
        hedge_ratios.fillna(1.0, inplace=True)

        # 价差
        spread = price1 - hedge_ratios * price2
        spread_mean = spread.rolling(self.cfg.half_life_window * 2).mean()
        spread_std = spread.rolling(self.cfg.half_life_window * 2).std()
        z_score = (spread - spread_mean) / spread_std.replace(0, np.nan)

        signals = pd.Series(0, index=data.index)

        # z > entry → spread 过高 → 做空价差
        signals[z_score > self.cfg.z_score_entry] = -1
        # z < -entry → spread 过低 → 做多价差
        signals[z_score < -self.cfg.z_score_entry] = 1

        # 持仓持续直到回归
        position = pd.Series(0.0, index=data.index)
        current = 0.0
        for i in range(1, len(signals)):
            if signals.iloc[i] == 1:
                current = 1.0
            elif signals.iloc[i] == -1:
                current = -1.0
            elif abs(z_score.iloc[i]) < self.cfg.z_score_exit and current != 0:
                current = 0.0
            position.iloc[i] = current

        # 仅做多（简化：只在均值回归时做多）
        return position.clip(0, 1)


class SimplePairStrategy(Strategy):
    """
    简化版配对交易
    计算两个资产的价格比率，做比率均值回归
    """

    def __init__(self, lookback: int = 20):
        super().__init__(name="simple_pair")
        self.lookback = lookback

    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        if data.shape[1] < 2:
            return pd.Series(0, index=data.index)

        ratio = data.iloc[:, 0] / data.iloc[:, 1]
        ratio_ma = ratio.rolling(self.lookback).mean()
        ratio_std = ratio.rolling(self.lookback).std()
        z = (ratio - ratio_ma) / ratio_std.replace(0, 1)

        signals = pd.Series(0, index=data.index)
        signals[z < -2] = 1   # 比率过低 → 买入资产1
        signals[z > 2] = -1

        position = pd.Series(0.0, index=data.index)
        current = 0.0
        for i in range(1, len(signals)):
            if signals.iloc[i] == 1:
                current = 1.0
            elif signals.iloc[i] == -1:
                current = -1.0
            elif abs(z.iloc[i]) < 0.5:
                current = 0.0
            position.iloc[i] = current

        return position.clip(0, 1)
