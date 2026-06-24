"""工具函数 — 幻方风格：向量化优先"""
import numpy as np
import pandas as pd
from loguru import logger
from src.config import DATA_DIR


def annualized_return(returns: pd.Series, periods_per_year: int = 365) -> float:
    total = (1 + returns).prod()
    n_years = len(returns) / periods_per_year
    return float(total ** (1 / n_years) - 1) if total > 0 else 0.0


def annualized_volatility(returns: pd.Series, periods_per_year: int = 365) -> float:
    return float(returns.std() * np.sqrt(periods_per_year))


def sharpe_ratio(returns: pd.Series, risk_free: float = 0.03,
                 periods_per_year: int = 365) -> float:
    excess = returns - risk_free / periods_per_year
    vol = excess.std()
    if vol < 1e-15 or len(excess.dropna()) < 2:
        return 0.0
    return float(excess.mean() / vol * np.sqrt(periods_per_year))


def sortino_ratio(returns: pd.Series, risk_free: float = 0.03,
                  periods_per_year: int = 365) -> float:
    excess = returns - risk_free / periods_per_year
    downside = excess[excess < 0].std()
    if downside == 0 or np.isnan(downside):
        return 0.0
    return float(excess.mean() / downside * np.sqrt(periods_per_year))


def max_drawdown(equity_curve: pd.Series):
    peak = equity_curve.expanding().max()
    drawdown = (equity_curve - peak) / peak
    max_dd = float(drawdown.min())
    end = drawdown.idxmin()
    start = equity_curve[:end].idxmax()
    return max_dd, start, end


def calmar_ratio(returns: pd.Series, equity_curve: pd.Series,
                 periods_per_year: int = 365) -> float:
    ann_ret = annualized_return(returns, periods_per_year)
    try:
        max_dd, _, _ = max_drawdown(equity_curve)
    except (ValueError, IndexError):
        return 0.0
    if max_dd == 0 or abs(max_dd) < 1e-15:
        return float("inf") if ann_ret > 0 else 0.0
    return ann_ret / abs(max_dd)


def win_rate(returns: pd.Series) -> float:
    return float((returns > 0).mean())


def profit_factor(returns: pd.Series) -> float:
    gains = returns[returns > 0].sum()
    losses = abs(returns[returns < 0].sum())
    return float(gains / losses) if losses != 0 else float("inf")


def value_at_risk(returns: pd.Series, confidence: float = 0.95) -> float:
    return float(np.percentile(returns, (1 - confidence) * 100))


def cvar(returns: pd.Series, confidence: float = 0.95) -> float:
    var = value_at_risk(returns, confidence)
    return float(returns[returns <= var].mean())


def kelly_criterion(win_prob: float, win_loss_ratio: float) -> float:
    if win_loss_ratio <= 0:
        return 0.0
    return win_prob - (1 - win_prob) / win_loss_ratio


def save_dataframe(df: pd.DataFrame, name: str):
    path = DATA_DIR / f"{name}.parquet"
    df.to_parquet(path)


def load_dataframe(name: str) -> pd.DataFrame | None:
    path = DATA_DIR / f"{name}.parquet"
    if path.exists():
        return pd.read_parquet(path)
    return None
