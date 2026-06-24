"""
回测引擎 — 向量化执行
支持：佣金、滑点、止损止盈、仓位管理
"""
import pandas as pd
import numpy as np
from loguru import logger
from src.config import (
    INITIAL_CAPITAL, COMMISSION, SLIPPAGE,
    MAX_DRAWDOWN_LIMIT, STOP_LOSS_PCT, TAKE_PROFIT_PCT
)
from src.backtest.metrics import compute_all_metrics, benchmark_compare
from src.strategies.base import Strategy


def run_backtest(data: pd.DataFrame, strategy: Strategy,
                 initial_capital: float = INITIAL_CAPITAL,
                 use_stop_loss: bool = True) -> dict:
    """
    回测主函数
    返回: dict with keys:
        - metrics: 绩效指标
        - equity_curve: 权益曲线
        - returns: 日收益率
        - trades: 交易记录
    """
    close = data["close"]

    # 策略信号
    signals = strategy.generate_signals(data)
    if isinstance(signals, pd.Series) and signals.abs().max() < 0.01:
        logger.warning(f"{strategy.name}: 无有效信号")
        signals = pd.Series(0, index=data.index)

    # 限制为多头 (signal > 0 → hold, signal <= 0 → cash)
    position = signals.clip(0, 1)

    # 计算收益率 (含滑点和佣金)
    price_returns = close.pct_change().fillna(0)
    # 滑点: 入场多付slippage, 出场少收slippage
    strategy_returns = position.shift(1).fillna(0) * price_returns

    # 交易成本
    trades = position.diff().abs().fillna(0)
    transaction_cost = trades * (COMMISSION + SLIPPAGE)
    strategy_returns = strategy_returns - transaction_cost

    # 止损止盈 (简化实现：日频)
    if use_stop_loss:
        cum_ret = (1 + strategy_returns).cumprod()
        peak = cum_ret.expanding().max()
        drawdown = (cum_ret - peak) / peak
        strategy_returns[drawdown < -STOP_LOSS_PCT] = 0  # 止损日平仓

    # 权益曲线
    equity_curve = initial_capital * (1 + strategy_returns).cumprod()

    # 计算指标
    metrics = compute_all_metrics(strategy_returns, equity_curve)

    # 交易统计
    trade_signals = position.diff().fillna(0)
    entry_dates = trade_signals[trade_signals > 0].index
    exit_dates = trade_signals[trade_signals < 0].index

    trade_list = []
    for i, entry in enumerate(entry_dates):
        exits = exit_dates[exit_dates > entry]
        if len(exits) > 0:
            exit_dt = exits[0]
            entry_px = close.loc[entry]
            exit_px = close.loc[exit_dt]
            pnl_pct = (exit_px / entry_px - 1) * 100
            trade_list.append({
                "entry_date": entry,
                "exit_date": exit_dt,
                "entry_price": round(entry_px, 4),
                "exit_price": round(exit_px, 4),
                "pnl_pct": round(pnl_pct, 2),
                "holding_days": (exit_dt - entry).days
            })

    trades_df = pd.DataFrame(trade_list)

    return {
        "strategy": strategy.name,
        "metrics": metrics,
        "equity_curve": equity_curve,
        "returns": strategy_returns,
        "trades": trades_df,
    }


def run_multi_backtest(data: pd.DataFrame,
                       strategies: list[Strategy]) -> list[dict]:
    """对多个策略并行回测"""
    results = []
    for s in strategies:
        try:
            r = run_backtest(data, s)
            results.append(r)
        except Exception as e:
            logger.error(f"{s.name} 回测失败: {e}")
    return results


def run_walk_forward(data: pd.DataFrame, strategy: Strategy,
                     train_window: int = 365, test_window: int = 90) -> dict:
    """
    滚动窗口回测（Walk-Forward Analysis）
    避免过拟合的金标准
    """
    close = data["close"]
    all_returns_list = []
    current_capital = INITIAL_CAPITAL

    start = train_window
    while start + test_window < len(data):
        train_data = data.iloc[start - train_window:start]
        test_data = data.iloc[start:start + test_window]

        result = run_backtest(
            pd.concat([train_data, test_data]),
            strategy,
            initial_capital=current_capital,
            use_stop_loss=True
        )

        test_returns = result["returns"].iloc[-test_window:]
        all_returns_list.append(test_returns)
        current_capital = current_capital * (1 + test_returns).prod()

        start += test_window

    all_returns = pd.concat(all_returns_list) if all_returns_list else pd.Series(dtype=float)

    equity = INITIAL_CAPITAL * (1 + all_returns).cumprod()
    metrics = compute_all_metrics(all_returns, equity)

    return {"metrics": metrics, "equity_curve": equity, "returns": all_returns}
