"""
回测指标计算
幻方核心关注：夏普比率、最大回撤、卡玛比率、盈亏比
"""
import numpy as np
import pandas as pd
from loguru import logger
from src.utils.helpers import (
    annualized_return, annualized_volatility,
    sharpe_ratio, sortino_ratio, max_drawdown,
    calmar_ratio, win_rate, profit_factor,
    value_at_risk, cvar
)
from src.config import RISK_FREE_RATE


def compute_all_metrics(returns: pd.Series, equity_curve: pd.Series,
                        periods_per_year: int = 365) -> dict:
    """一键计算所有回测指标"""
    returns_clean = returns.dropna()

    if len(returns_clean) < 10:
        return {"error": "数据不足"}

    ann_ret = annualized_return(returns_clean, periods_per_year)
    ann_vol = annualized_volatility(returns_clean, periods_per_year)
    sharpe = sharpe_ratio(returns_clean, RISK_FREE_RATE, periods_per_year)
    sortino = sortino_ratio(returns_clean, RISK_FREE_RATE, periods_per_year)
    max_dd, dd_start, dd_end = max_drawdown(equity_curve)
    calmar = calmar_ratio(returns_clean, equity_curve, periods_per_year)
    wr = win_rate(returns_clean)
    pf = profit_factor(returns_clean)
    var95 = value_at_risk(returns_clean, 0.95)
    var99 = value_at_risk(returns_clean, 0.99)
    cvar95 = cvar(returns_clean, 0.95)

    # 额外统计
    total_return = (equity_curve.iloc[-1] / equity_curve.iloc[0] - 1) * 100
    n_trades = (returns_clean != 0).sum()
    avg_win = returns_clean[returns_clean > 0].mean() * 100 if len(returns_clean[returns_clean > 0]) > 0 else 0
    avg_loss = returns_clean[returns_clean < 0].mean() * 100 if len(returns_clean[returns_clean < 0]) > 0 else 0

    metrics = {
        "总收益率 (%)": round(total_return, 2),
        "年化收益率 (%)": round(ann_ret * 100, 2),
        "年化波动率 (%)": round(ann_vol * 100, 2),
        "夏普比率": round(sharpe, 3),
        "索提诺比率": round(sortino, 3),
        "卡玛比率": round(calmar, 3),
        "最大回撤 (%)": round(max_dd * 100, 2),
        "回撤开始": dd_start.strftime("%Y-%m-%d") if hasattr(dd_start, "strftime") else str(dd_start),
        "回撤结束": dd_end.strftime("%Y-%m-%d") if hasattr(dd_end, "strftime") else str(dd_end),
        "胜率 (%)": round(wr * 100, 2),
        "盈亏比": round(pf, 3),
        "VaR 95% (%)": round(var95 * 100, 2),
        "VaR 99% (%)": round(var99 * 100, 2),
        "CVaR 95% (%)": round(cvar95 * 100, 2),
        "交易次数": int(n_trades),
        "平均盈利 (%)": round(avg_win, 3),
        "平均亏损 (%)": round(avg_loss, 3),
    }

    return metrics


def benchmark_compare(strategy_returns: pd.Series,
                      benchmark_returns: pd.Series) -> dict:
    """与基准对比"""
    common = strategy_returns.index.intersection(benchmark_returns.index)
    sr = strategy_returns[common]
    br = benchmark_returns[common]

    excess = sr - br
    tracking_error = excess.std() * np.sqrt(365)
    information_ratio = (excess.mean() / excess.std() * np.sqrt(365)) if excess.std() > 0 else 0

    return {
        "超额收益 (%)": round(excess.sum() * 100, 2),
        "跟踪误差 (%)": round(tracking_error * 100, 2),
        "信息比率": round(information_ratio, 3),
    }
