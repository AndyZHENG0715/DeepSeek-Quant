"""Tests: GARCH estimation and forecasting"""
import numpy as np
import pandas as pd
import pytest
from src.strategies.garch import GARCHEstimator, DynamicVaR, VolatilityWarning


def _make_returns(n: int = 500) -> pd.Series:
    """生成带波动率聚集的收益率序列"""
    np.random.seed(13)
    # 模拟 GARCH(1,1) 过程
    omega, alpha, beta = 0.00001, 0.1, 0.85
    sigma2 = np.zeros(n)
    sigma2[0] = omega / (1 - alpha - beta)
    rets = np.zeros(n)
    for t in range(1, n):
        sigma2[t] = omega + alpha * rets[t - 1] ** 2 + beta * sigma2[t - 1]
        rets[t] = np.random.randn() * np.sqrt(sigma2[t])
    return pd.Series(rets, index=pd.date_range("2023-01-01", periods=n, freq="D"))


class TestGARCHEstimator:
    def test_fit_garch(self):
        rets = _make_returns()
        garch = GARCHEstimator(p=1, q=1, model_type="GARCH")
        garch.fit(rets)
        assert garch.fitted
        assert len(garch.params) >= 4

    def test_fit_gjr_garch(self):
        rets = _make_returns()
        garch = GARCHEstimator(p=1, q=1, model_type="GJR-GARCH")
        garch.fit(rets)
        assert garch.fitted
        assert "alpha[1]" in garch.params
        assert "beta[1]" in garch.params

    def test_half_life(self):
        rets = _make_returns()
        garch = GARCHEstimator(p=1, q=1, model_type="GARCH")
        garch.fit(rets)
        hl = garch.half_life
        assert hl is not None
        assert hl > 0
        assert hl < 1000

    def test_long_run_vol(self):
        rets = _make_returns()
        garch = GARCHEstimator(p=1, q=1, model_type="GARCH")
        garch.fit(rets)
        lrv = garch.long_run_vol
        assert lrv is not None
        assert lrv > 0
        assert lrv < 10  # 年化 < 1000% 应该

    def test_forecast(self):
        rets = _make_returns()
        garch = GARCHEstimator(p=1, q=1, model_type="GARCH")
        garch.fit(rets)
        f = garch.forecast(horizon=5)
        assert len(f) == 5
        assert all(v > 0 for v in f)

    def test_forecast_cone(self):
        rets = _make_returns()
        garch = GARCHEstimator(p=1, q=1, model_type="GARCH")
        garch.fit(rets)
        cone = garch.forecast_cone(horizon=20)
        assert cone.shape[0] == 20
        assert cone.shape[1] == 5  # 5 percentiles
        # 后期值应该非 NaN
        assert not cone.iloc[10:].isna().all().all()


class TestDynamicVaR:
    def test_compute(self):
        rets = _make_returns()
        garch = GARCHEstimator(p=1, q=1, model_type="GARCH")
        garch.fit(rets)
        dvar = DynamicVaR(garch)
        var_val = dvar.compute(rets, 0.95, use_garch=True)
        assert var_val > 0

    def test_cvar(self):
        rets = _make_returns()
        garch = GARCHEstimator(p=1, q=1, model_type="GARCH")
        garch.fit(rets)
        dvar = DynamicVaR(garch)
        cvar_val = dvar.cvar(rets, 0.95, use_garch=True)
        assert cvar_val > 0


class TestVolatilityWarning:
    def test_analyze(self):
        rets = _make_returns()
        garch = GARCHEstimator(p=1, q=1, model_type="GARCH")
        garch.fit(rets)
        vw = VolatilityWarning(garch)
        result = vw.analyze(rets)
        assert "level" in result
        assert "current_vol" in result
        assert "vol_percentile" in result
        assert result["level"] in ["CRITICAL", "HIGH", "NORMAL", "LOW"]
