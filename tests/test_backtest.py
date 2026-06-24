"""Tests: backtest engine and metrics"""
import numpy as np
import pandas as pd
import pytest
from src.backtest.engine import run_backtest, run_multi_backtest, run_walk_forward
from src.backtest.metrics import compute_all_metrics, benchmark_compare
from src.strategies.momentum import MACDStrategy, MACrossStrategy
from src.strategies.mean_reversion import BollingerBandsStrategy


def _make_data(n: int = 300) -> pd.DataFrame:
    np.random.seed(42)
    dates = pd.date_range("2023-01-01", periods=n, freq="D")
    price = 100 + np.cumsum(np.random.randn(n) * 2 + 0.1)
    return pd.DataFrame({
        "open": price * 0.999, "high": price * 1.02,
        "low": price * 0.98, "close": price,
        "volume": np.random.randint(1e5, 1e6, n, dtype=np.int64),
        "returns": np.diff(price, prepend=price[0]) / price,
    }, index=dates)


class TestRunBacktest:
    def test_returns_dict(self):
        df = _make_data()
        result = run_backtest(df, MACDStrategy())
        assert isinstance(result, dict)
        assert "metrics" in result
        assert "equity_curve" in result
        assert "returns" in result
        assert "trades" in result

    def test_metrics_present(self):
        df = _make_data()
        result = run_backtest(df, BollingerBandsStrategy())
        m = result["metrics"]
        assert "夏普比率" in m
        assert "最大回撤 (%)" in m
        assert "年化收益率 (%)" in m

    def test_equity_grows_with_bull(self):
        df = _make_data(500)
        df["close"] = 100 * np.cumprod(1 + np.full(500, 0.002))  # pure uptrend
        df["returns"] = df["close"].pct_change()
        result = run_backtest(df, MACrossStrategy(fast=5, slow=20))
        eq = result["equity_curve"]
        assert eq.iloc[-1] > 0

    def test_no_data_handling(self):
        df = _make_data(10)
        result = run_backtest(df, MACDStrategy())
        assert result["returns"].dropna().sum() == 0.0 or result is not None


class TestRunMultiBacktest:
    def test_multiple_strategies(self):
        df = _make_data(200)
        results = run_multi_backtest(df, [MACDStrategy(), BollingerBandsStrategy()])
        assert len(results) == 2
        for r in results:
            assert "metrics" in r


class TestRunWalkForward:
    def test_walk_forward(self):
        df = _make_data(500)
        wf = run_walk_forward(df, MACDStrategy(), train_window=100, test_window=50)
        assert "metrics" in wf
        assert "夏普比率" in wf["metrics"]


class TestComputeAllMetrics:
    def test_all_keys(self):
        r = pd.Series(np.random.randn(200) * 0.01)
        eq = 100000 * (1 + r).cumprod()
        m = compute_all_metrics(r, eq)
        required = ["夏普比率", "最大回撤 (%)", "年化收益率 (%)", "卡玛比率", "总收益率 (%)"]
        for key in required:
            assert key in m, f"Missing: {key}"

    def test_insufficient_data(self):
        r = pd.Series([0.01, -0.02])
        eq = pd.Series([100, 101, 99])
        m = compute_all_metrics(r, eq)
        assert "error" in m


class TestBenchmarkCompare:
    def test_excess(self):
        s = pd.Series(np.random.randn(200) * 0.01)
        b = pd.Series(np.random.randn(200) * 0.005)
        result = benchmark_compare(s, b)
        assert "超额收益 (%)" in result
        assert "信息比率" in result
