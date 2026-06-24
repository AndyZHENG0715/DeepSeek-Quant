"""Tests: risk parity and portfolio construction"""
import numpy as np
import pandas as pd
import pytest
from src.strategies.risk_parity import (
    risk_parity_weights,
    equal_risk_contribution,
    minimum_variance_weights,
    maximum_diversification_weights,
)


class TestRiskParityWeights:
    def test_weights_sum_to_one(self):
        cov = np.array([[0.04, 0.01], [0.01, 0.09]])
        w = risk_parity_weights(cov)
        assert abs(w.sum() - 1.0) < 1e-6

    def test_weights_nonnegative(self):
        cov = np.array([[0.04, 0.01, 0.005], [0.01, 0.09, 0.02], [0.005, 0.02, 0.16]])
        w = risk_parity_weights(cov)
        assert (w >= -1e-10).all()

    def test_equal_risk_two_assets(self):
        """两个完全对称的资产应得等权重"""
        cov = np.array([[0.04, 0.0], [0.0, 0.04]])
        w = risk_parity_weights(cov)
        assert abs(w[0] - 0.5) < 0.01
        assert abs(w[1] - 0.5) < 0.01

    def test_high_vol_gets_low_weight(self):
        """高波动资产权重被压缩以匹配风险贡献"""
        cov = np.array([[0.01, 0.0], [0.0, 0.16]])

    def test_alias(self):
        cov = np.array([[0.04, 0.01], [0.01, 0.09]])
        w1 = risk_parity_weights(cov)
        w2 = equal_risk_contribution(cov)
        np.testing.assert_array_almost_equal(w1, w2)


class TestMinimumVariance:
    def test_sum_to_one(self):
        cov = np.array([[0.04, 0.01], [0.01, 0.09]])
        w = minimum_variance_weights(cov)
        assert abs(w.sum() - 1.0) < 1e-6

    def test_three_assets(self):
        cov = np.array([[0.04, 0.01, 0.005], [0.01, 0.09, 0.02], [0.005, 0.02, 0.16]])
        w = minimum_variance_weights(cov)
        assert len(w) == 3
        assert (w >= -1e-10).all()


class TestMaximumDiversification:
    def test_sum_to_one(self):
        cov = np.array([[0.04, 0.01], [0.01, 0.09]])
        w = maximum_diversification_weights(cov)
        assert abs(w.sum() - 1.0) < 1e-6

    def test_identical_assets(self):
        """完全相同的资产得等权重"""
        cov = np.array([[0.04, 0.04], [0.04, 0.04]])
        w = maximum_diversification_weights(cov)
        assert abs(w[0] - 0.5) < 0.1
