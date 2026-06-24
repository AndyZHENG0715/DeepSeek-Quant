"""
网格交易策略
- 在设定价格区间内等距布单
- 价格触及网格线时成交
- 适合震荡市 — 低买高卖自动化
"""
import pandas as pd
import numpy as np
from src.strategies.base import Strategy
from src.config import GridConfig


class GridStrategy(Strategy):
    """
    网格交易
    在 [lower, upper] 之间均匀放置 grid_levels 个网格
    价格穿过网格线触发交易
    """

    def __init__(self, config: GridConfig | None = None):
        super().__init__(name="grid")
        self.cfg = config or GridConfig()

    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        close = data["close"]

        # 自动探测价格区间
        if self.cfg.lower_price is None:
            low = close.min() * 0.85
        else:
            low = self.cfg.lower_price
        if self.cfg.upper_price is None:
            high = close.max() * 1.15
        else:
            high = self.cfg.upper_price

        grid_lines = np.linspace(low, high, self.cfg.grid_levels + 2)[1:-1]

        signals = pd.Series(0, index=data.index)
        position = pd.Series(0.0, index=data.index)

        current_pos = 0.0
        last_grid = 0

        for i in range(1, len(close)):
            prev_price = close.iloc[i - 1]
            curr_price = close.iloc[i]

            for j, g in enumerate(grid_lines):
                # 价格向下穿网格线 → 买入
                if prev_price > g >= curr_price and j > last_grid:
                    current_pos = min(1.0, current_pos + 1.0 / self.cfg.grid_levels)
                    last_grid = j
                # 价格向上穿网格线 → 卖出
                elif prev_price < g <= curr_price and j < last_grid:
                    current_pos = max(0.0, current_pos - 1.0 / self.cfg.grid_levels)
                    last_grid = j

            position.iloc[i] = current_pos

        return position
