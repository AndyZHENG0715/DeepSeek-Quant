"""
风控模块 — 幻方量化核心
- 凯利公式仓位管理
- VaR / CVaR 尾部风险控制
- 最大回撤硬止损
- 相关性限制
"""
import pandas as pd
import numpy as np
from loguru import logger
from src.config import (
    MAX_DRAWDOWN_LIMIT, STOP_LOSS_PCT, TAKE_PROFIT_PCT,
    VAR_CONFIDENCE, KELLY_FRACTION, POSITION_SIZE_PCT, MAX_LEVERAGE
)
from src.utils.helpers import kelly_criterion, value_at_risk, cvar


def kelly_position_size(win_rate: float, avg_win: float,
                        avg_loss: float) -> float:
    """
    凯利公式计算最优仓位
    f* = p - (1-p) / (W/L)
    使用半凯利以降低波动
    """
    if avg_loss == 0:
        return POSITION_SIZE_PCT
    win_loss_ratio = abs(avg_win / avg_loss) if avg_loss != 0 else 1.0
    kelly = kelly_criterion(win_rate, win_loss_ratio)
    return min(kelly * KELLY_FRACTION, POSITION_SIZE_PCT)


def compute_var_limits(returns: pd.Series) -> dict:
    """计算 VaR 和 CVaR 风险限额"""
    return {
        "var_95": value_at_risk(returns, 0.95),
        "var_99": value_at_risk(returns, 0.99),
        "cvar_95": cvar(returns, 0.95),
        "max_single_loss": float(returns.min()),
    }


def risk_check(position: pd.Series, returns: pd.Series,
               current_equity: float, peak_equity: float) -> dict:
    """实时风控检查"""
    checks = {}

    # 1. 最大回撤止损
    current_dd = (current_equity - peak_equity) / peak_equity
    checks["drawdown_breach"] = current_dd < -MAX_DRAWDOWN_LIMIT

    # 2. VaR 限制
    recent_var = value_at_risk(returns.tail(60), VAR_CONFIDENCE)
    checks["var_breach"] = abs(recent_var) > 0.05  # 日 VaR 超过 5%

    # 3. 仓位检查
    checks["over_position"] = position.abs().max() > POSITION_SIZE_PCT

    # 4. 连续亏损
    recent_neg = (returns.tail(5) < 0).sum()
    checks["consecutive_losses"] = recent_neg >= 5

    any_breach = any(checks.values())
    return {"breaches": checks, "should_stop": any_breach}


def stop_loss_check(entry_price: float, current_price: float,
                    position_type: str = "long") -> bool:
    """止损止盈检查"""
    pnl_pct = (current_price - entry_price) / entry_price
    if position_type == "long":
        if pnl_pct <= -STOP_LOSS_PCT:
            return True  # 止损
        if pnl_pct >= TAKE_PROFIT_PCT:
            return True  # 止盈
    return False


def portfolio_risk_budget(assets_returns: pd.DataFrame) -> pd.DataFrame:
    """
    组合风险预算
    基于波动率平价分配风险
    """
    vols = assets_returns.std()
    inv_vols = 1 / vols.replace(0, 1)
    weights = inv_vols / inv_vols.sum()
    return weights


def correlation_matrix(returns_df: pd.DataFrame) -> pd.DataFrame:
    """相关性矩阵 — 避免过度集中于高相关资产"""
    return returns_df.corr()


def diversification_score(corr_matrix: pd.DataFrame) -> float:
    """分散化评分 — 平均相关性越低越好"""
    n = len(corr_matrix)
    if n <= 1:
        return 1.0
    off_diag = corr_matrix.values[np.triu_indices(n, k=1)]
    return float(1 - np.mean(np.abs(off_diag)))
