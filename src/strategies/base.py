"""
策略基类 — 所有策略的统一接口
"""
from abc import ABC, abstractmethod
import pandas as pd
import numpy as np


class Strategy(ABC):
    """策略抽象基类"""

    def __init__(self, name: str = "base"):
        self.name = name

    @abstractmethod
    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        """
        生成交易信号
        返回: pd.Series, index=data.index
              1 = 做多, -1 = 做空, 0 = 空仓
        """
        ...

    def get_position(self, data: pd.DataFrame) -> pd.Series:
        """转为持仓序列 (0~1)"""
        signals = self.generate_signals(data)
        return signals.clip(0, 1)  # 默认只做多


class MultiStrategy(Strategy):
    """多策略组合 — 等权投票"""

    def __init__(self, strategies: list[Strategy], weights: list[float] | None = None):
        super().__init__(name="multi_strategy")
        self.strategies = strategies
        n = len(strategies) if strategies else 1
        self.weights = weights or [1.0 / n] * n

    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        if not self.strategies:
            return pd.Series(0, index=data.index)

        weighted = pd.DataFrame(index=data.index)
        for s, w in zip(self.strategies, self.weights):
            sig = s.generate_signals(data)
            weighted[s.name] = sig * w

        combined = weighted.sum(axis=1)
        combined[combined > 0.5] = 1
        combined[combined < -0.5] = -1
        combined[(combined >= -0.5) & (combined <= 0.5)] = 0
        return combined
