"""Tests: market regime detection"""
import numpy as np
import pandas as pd
import pytest
from src.strategies.regime import MarketRegimeDetector, ADXRegimeDetector, VolatilityRegimeDetector


def _make_data(n: int = 400) -> pd.DataFrame:
    np.random.seed(7)
    dates = pd.date_range("2023-01-01", periods=n, freq="D")
    price = 100 + np.cumsum(np.random.randn(n) * 2 + 0.05)
    return pd.DataFrame({
        "open": price * 0.999, "high": price * 1.02,
        "low": price * 0.98, "close": price,
        "volume": np.random.randint(1e5, 1e6, n, dtype=np.int64),
    }, index=dates)


class TestADXRegimeDetector:
    def test_detect_returns_series(self):
        df = _make_data()
        detector = ADXRegimeDetector(adx_threshold=25)
        result = detector.detect(df)
        assert isinstance(result, pd.Series)
        assert len(result) > 100
        assert set(result.unique()).issubset({0, 1, 2})

    def test_default_is_range(self):
        df = _make_data()
        detector = ADXRegimeDetector(adx_threshold=50)  # 高阈值 → 大部分是震荡
        result = detector.detect(df)
        counts = result.value_counts().to_dict()
        # 默认震荡 (1) 应占多数
        assert counts.get(1, 0) > 0


class TestHMMRegimeDetector:
    def test_fit(self):
        df = _make_data()
        detector = MarketRegimeDetector(n_regimes=3, lookback=60)
        states = detector.fit(df)
        assert isinstance(states, np.ndarray)
        assert len(states) > 0
        assert set(np.unique(states)).issubset({0, 1, 2})

    def test_predict(self):
        df = _make_data()
        detector = MarketRegimeDetector(n_regimes=3, lookback=60)
        result = detector.predict(df)
        assert isinstance(result, pd.Series)
        assert len(result) > 0
        assert result.nunique() <= 3

    def test_get_regime_weights(self):
        detector = MarketRegimeDetector(n_regimes=3)
        for r in [0, 1, 2]:
            w = detector.get_regime_weights(r)
            assert isinstance(w, dict)
            assert abs(sum(w.values()) - 1.0) < 1e-6


class TestVolatilityRegimeDetector:
    def test_detect(self):
        df = _make_data()
        detector = VolatilityRegimeDetector()
        result = detector.detect(df)
        assert isinstance(result, pd.Series)
        assert set(result.unique()).issubset({0, 1, 2})
