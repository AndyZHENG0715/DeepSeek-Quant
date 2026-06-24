"""Tests: math utilities — Sharpe, Sortino, Calmar, VaR, Kelly"""
import numpy as np
import pandas as pd
import pytest
from src.utils.helpers import (
    annualized_return, annualized_volatility,
    sharpe_ratio, sortino_ratio, max_drawdown,
    calmar_ratio, win_rate, profit_factor,
    value_at_risk, cvar, kelly_criterion,
    save_dataframe, load_dataframe,
)


class TestAnnualizedReturn:
    def test_flat_returns(self):
        r = pd.Series([0.0] * 365)
        assert annualized_return(r) == 0.0

    def test_positive_returns(self):
        r = pd.Series([0.001] * 365)
        result = annualized_return(r)
        assert result > 0.3
        assert result < 0.5

    def test_negative_returns(self):
        r = pd.Series([-0.001] * 365)
        result = annualized_return(r)
        assert result <= 0  # negative total → non-positive annualized


class TestSharpeRatio:
    def test_sharpe_zero(self):
        r = pd.Series([0.0] * 365)
        assert sharpe_ratio(r) == 0.0

    def test_sharpe_positive(self):
        np.random.seed(1)
        r = pd.Series(np.random.randn(365) * 0.01 + 0.001)
        assert sharpe_ratio(r) > 0

    def test_sharpe_risk_free(self):
        r = pd.Series([0.0001] * 365)  # exactly rf/365
        s = sharpe_ratio(r, risk_free=0.0365)
        assert abs(s) < 1.0


class TestMaxDrawdown:
    def test_no_drawdown(self):
        eq = pd.Series([100, 110, 120, 130], index=pd.date_range("2024-01-01", periods=4))
        dd, start, end = max_drawdown(eq)
        assert dd == 0.0

    def test_with_drawdown(self):
        eq = pd.Series([100, 80, 90, 110], index=pd.date_range("2024-01-01", periods=4))
        dd, start, end = max_drawdown(eq)
        assert dd == -0.2

    def test_deep_drawdown(self):
        eq = pd.Series([100, 50, 60, 110], index=pd.date_range("2024-01-01", periods=4))
        dd, _, _ = max_drawdown(eq)
        assert dd == -0.5


class TestValueAtRisk:
    def test_var_95(self):
        np.random.seed(42)
        r = pd.Series(np.random.randn(1000) * 0.02)
        var = value_at_risk(r, 0.95)
        assert var < 0

    def test_cvar(self):
        np.random.seed(42)
        r = pd.Series(np.random.randn(1000) * 0.02)
        c = cvar(r, 0.95)
        assert c < value_at_risk(r, 0.95)


class TestWinRate:
    def test_all_wins(self):
        assert win_rate(pd.Series([0.01, 0.02, 0.03])) == 1.0

    def test_all_losses(self):
        assert win_rate(pd.Series([-0.01, -0.02])) == 0.0

    def test_mixed(self):
        assert win_rate(pd.Series([0.01, -0.01, 0.02])) == 2 / 3


class TestProfitFactor:
    def test_good(self):
        assert profit_factor(pd.Series([0.1, -0.05, 0.2, -0.03])) > 1.0

    def test_bad(self):
        assert profit_factor(pd.Series([-0.1, -0.1, 0.01])) < 1.0

    def test_no_losses(self):
        assert profit_factor(pd.Series([0.1, 0.2])) == float("inf")


class TestKelly:
    def test_good_bet(self):
        k = kelly_criterion(0.6, 1.0)
        assert abs(k - 0.2) < 1e-9

    def test_certain_win(self):
        k = kelly_criterion(1.0, 0.5)
        assert k > 0.9

    def test_bad_bet(self):
        k = kelly_criterion(0.4, 0.5)
        assert k < 0


class TestCalmarRatio:
    def test_flat(self):
        r = pd.Series([0.0] * 365)
        eq = pd.Series([100.0] * 365, index=pd.date_range("2023-01-01", periods=365))
        c = calmar_ratio(r, eq, 365)
        # flat equity: max_dd=0, ann_ret=0 → returns 0 (no risk, no reward)
        assert c >= 0

    def test_with_drawdown(self):
        idx = pd.date_range("2023-01-01", periods=365)
        r = pd.Series(np.random.randn(365) * 0.01 + 0.0005, index=idx)
        eq = pd.Series(100 * np.cumprod(1 + r.values), index=idx)
        c = calmar_ratio(r, eq, 365)
        assert isinstance(c, float)
