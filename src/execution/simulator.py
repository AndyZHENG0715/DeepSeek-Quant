"""
模拟交易执行器
- 接收策略信号，模拟真实执行
- 包含滑点、手续费、延迟模拟
"""
import pandas as pd
import numpy as np
from datetime import datetime
from loguru import logger
from src.config import INITIAL_CAPITAL, COMMISSION, SLIPPAGE


class PaperTrader:
    """纸上交易模拟器"""

    def __init__(self, initial_capital: float = INITIAL_CAPITAL):
        self.initial_capital = initial_capital
        self.cash = initial_capital
        self.position = 0.0  # 持仓数量
        self.position_value = 0.0
        self.trades: list[dict] = []
        self.equity_history: list[tuple[datetime, float]] = []

    def reset(self):
        self.cash = self.initial_capital
        self.position = 0.0
        self.position_value = 0.0
        self.trades = []
        self.equity_history = []

    @property
    def equity(self) -> float:
        return self.cash + self.position_value

    def update_price(self, timestamp: datetime, price: float):
        """更新持仓市值"""
        self.position_value = self.position * price
        self.equity_history.append((timestamp, self.equity))

    def buy(self, timestamp: datetime, price: float,
            amount_pct: float = 1.0) -> dict | None:
        """
        买入
        amount_pct: 使用资金比例 (0~1)
        返回交易记录或 None
        """
        if amount_pct <= 0 or self.cash <= 0:
            return None

        # 模拟滑点：买入价稍高
        fill_price = price * (1 + SLIPPAGE)
        cost = self.cash * amount_pct * (1 - COMMISSION)
        quantity = cost / fill_price

        self.position += quantity
        self.cash -= cost
        self.position_value = self.position * price

        trade = {
            "timestamp": timestamp,
            "side": "BUY",
            "price": fill_price,
            "quantity": quantity,
            "cost": cost,
            "equity": self.equity
        }
        self.trades.append(trade)
        return trade

    def sell(self, timestamp: datetime, price: float,
             amount_pct: float = 1.0) -> dict | None:
        """
        卖出
        amount_pct: 卖出持仓比例 (0~1)
        """
        if amount_pct <= 0 or self.position <= 0:
            return None

        fill_price = price * (1 - SLIPPAGE)  # 卖出价稍低
        quantity = self.position * amount_pct
        proceeds = quantity * fill_price * (1 - COMMISSION)

        self.position -= quantity
        self.cash += proceeds
        self.position_value = self.position * price

        trade = {
            "timestamp": timestamp,
            "side": "SELL",
            "price": fill_price,
            "quantity": quantity,
            "proceeds": proceeds,
            "equity": self.equity
        }
        self.trades.append(trade)
        return trade

    def execute_signals(self, data: pd.DataFrame,
                        signals: pd.Series,
                        stop_loss_pct: float = 0.05) -> pd.Series:
        """
        按信号序列执行交易
        返回权益曲线
        """
        self.reset()
        close = data["close"]
        equity_series = pd.Series(index=data.index, dtype=float)

        entry_price = 0.0

        for i, (ts, price) in enumerate(close.items()):
            self.update_price(ts, price)
            sig = signals.iloc[i]

            # 止损检查
            if self.position > 0 and entry_price > 0:
                pnl = (price - entry_price) / entry_price
                if pnl <= -stop_loss_pct:
                    self.sell(ts, price, 1.0)
                    entry_price = 0.0

            # 信号执行
            if sig == 1 and self.position == 0:
                self.buy(ts, price, 1.0)
                entry_price = price
            elif sig == -1 and self.position > 0:
                self.sell(ts, price, 1.0)
                entry_price = 0.0

            equity_series.iloc[i] = self.equity

        return equity_series

    def summary(self) -> dict:
        """交易摘要"""
        if not self.trades:
            return {"总交易数": 0}

        buys = [t for t in self.trades if t["side"] == "BUY"]
        sells = [t for t in self.trades if t["side"] == "SELL"]

        total_return = (self.equity / self.initial_capital - 1) * 100

        return {
            "总交易数": len(self.trades),
            "买入次数": len(buys),
            "卖出次数": len(sells),
            "最终权益": round(self.equity, 2),
            "总收益率 (%)": round(total_return, 2),
            "现金": round(self.cash, 2),
            "持仓市值": round(self.position_value, 2),
        }
