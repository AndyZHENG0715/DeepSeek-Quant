"""Tests: strategy signal generation"""
import numpy as np
import pandas as pd
import pytest
from src.strategies.base import Strategy, MultiStrategy
from src.strategies.momentum import DualMomentumStrategy, MACDStrategy, MACrossStrategy
from src.strategies.mean_reversion import (
    BollingerBandsStrategy, RSIStrategy, BBRSICombinedStrategy,
)
from src.strategies.grid import GridStrategy
from src.config import MomentumConfig, MeanReversionConfig, GridConfig


def _make_uptrend(n: int = 300) -> pd.DataFrame:
    """造一段上涨行情"""
    np.random.seed(1)
    dates = pd.date_range("2024-01-01", periods=n, freq="D")
    price = 100 + np.cumsum(np.random.randn(n) * 2 + 0.3)
    return pd.DataFrame({
        "open": price * 0.999, "high": price * 1.02,
        "low": price * 0.98, "close": price,
        "volume": np.random.randint(1e5, 1e6, n),
    }, index=dates)


def _make_downtrend(n: int = 300) -> pd.DataFrame:
    """造一段下跌行情"""
    np.random.seed(2)
    dates = pd.date_range("2024-01-01", periods=n, freq="D")
    price = 100 + np.cumsum(np.random.randn(n) * 2 - 0.3)
    return pd.DataFrame({
        "open": price * 0.999, "high": price * 1.02,
        "low": price * 0.98, "close": price,
        "volume": np.random.randint(1e5, 1e6, n),
    }, index=dates)


def _make_range(n: int = 300) -> pd.DataFrame:
    """造一段震荡行情"""
    np.random.seed(3)
    dates = pd.date_range("2024-01-01", periods=n, freq="D")
    price = 100 + np.cumsum(np.random.randn(n) * 1.5)
    return pd.DataFrame({
        "open": price * 0.999, "high": price * 1.02,
        "low": price * 0.98, "close": price,
        "volume": np.random.randint(1e5, 1e6, n),
    }, index=dates)


class TestMACDStrategy:
    def test_signal_output(self):
        df = _make_uptrend()
        s = MACDStrategy()
        sig = s.generate_signals(df)
        assert isinstance(sig, pd.Series)
        assert len(sig) == len(df)
        assert set(sig.unique()).issubset({-1, 0, 1})

    def test_uptrend_signal(self):
        df = _make_uptrend(500)
        s = MACDStrategy()
        sig = s.generate_signals(df)
        # 在长期上涨中应该有多仓信号
        assert (sig > 0).any()


class TestMACrossStrategy:
    def test_signal_output(self):
        df = _make_uptrend()
        s = MACrossStrategy(fast=10, slow=30)
        sig = s.generate_signals(df)
        assert len(sig) == len(df)
        assert set(sig.unique()).issubset({-1, 0, 1})


class TestDualMomentumStrategy:
    def test_signal_output(self):
        df = _make_uptrend(500)
        s = DualMomentumStrategy(MomentumConfig())
        sig = s.generate_signals(df)
        assert len(sig) == len(df)
        assert sig.isin([0, 1]).all()


class TestBollingerBands:
    def test_signal_output(self):
        df = _make_uptrend()
        s = BollingerBandsStrategy()
        sig = s.generate_signals(df)
        assert len(sig) == len(df)
        assert set(sig.unique()).issubset({-1.0, 0.0, 1.0})

    def test_range_bounce(self):
        df = _make_range(500)
        s = BollingerBandsStrategy(MeanReversionConfig(bb_window=20, bb_std=2.0))
        sig = s.generate_signals(df)
        # 震荡市应该有买卖信号
        assert (sig != 0).any()


class TestRSIStrategy:
    def test_signal_output(self):
        df = _make_uptrend(500)
        s = RSIStrategy()
        sig = s.generate_signals(df)
        assert len(sig) == len(df)
        assert set(sig.unique()).issubset({-1.0, 0.0, 1.0})


class TestBBRSICombo:
    def test_combo_less_noisy(self):
        df = _make_range(500)
        bb = BollingerBandsStrategy()
        combo = BBRSICombinedStrategy()
        bb_sig = bb.generate_signals(df)
        combo_sig = combo.generate_signals(df)
        # 组合信号不应比单独 BB 更频繁
        assert combo_sig.abs().sum() <= bb_sig.abs().sum() + 1


class TestGridStrategy:
    def test_signal_output(self):
        df = _make_range(500)
        s = GridStrategy(GridConfig(grid_levels=10))
        sig = s.generate_signals(df)
        assert len(sig) == len(df)
        assert sig.min() >= -0.01  # 仅做多
        assert sig.max() <= 1.01


class TestMultiStrategy:
    def test_combine(self):
        df = _make_uptrend(500)
        s1 = MACDStrategy()
        s2 = MACrossStrategy(fast=5, slow=20)
        multi = MultiStrategy([s1, s2], weights=[0.5, 0.5])
        sig = multi.generate_signals(df)
        assert len(sig) == len(df)
        assert set(sig.unique()).issubset({-1, 0, 1})

    def test_empty(self):
        df = _make_uptrend()
        multi = MultiStrategy([])
        sig = multi.generate_signals(df)
        assert (sig == 0).all()
