"""
风险平价组合 — 幻方遗传基因
==========================
  - 等风险贡献 (ERC / Risk Parity)
  - GARCH 动态协方差估计
  - 滚动窗口再平衡
  - 多资产组合优化

核心理念: 每个资产贡献相等的风险预算，而非等权重。
传统 60/40 股债组合中，股票的波动率贡献可能超过 90%——
风险平价让每类资产真正分散风险。
"""
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from loguru import logger
from src.config import INITIAL_CAPITAL
from src.backtest.metrics import compute_all_metrics


def risk_parity_weights(cov_matrix: np.ndarray,
                        max_iter: int = 1000) -> np.ndarray:
    """
    求解风险平价权重

    风险平价: 每个资产的边际风险贡献 (MRC) 相等
    MRC_i = w_i * (Σw)_i / (w^T Σ w)

    优化目标:
      min Σ_i Σ_j (w_i(Σw)_i - w_j(Σw)_j)^2
      s.t. Σw = 1, w >= 0
    """
    n = len(cov_matrix)

    def risk_contributions(w):
        sigma_w = cov_matrix @ w
        port_vol = np.sqrt(w @ sigma_w)
        mrc = sigma_w / port_vol  # 边际风险贡献
        rc = w * mrc              # 风险贡献
        return rc

    def objective(w):
        rc = risk_contributions(w)
        rc_target = 1.0 / n  # 等风险 = 每资产 1/n
        return np.sum((rc - rc_target) ** 2)

    # 约束
    constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1}]
    bounds = [(0.0, 1.0) for _ in range(n)]

    # 初始等权
    w0 = np.ones(n) / n

    result = minimize(
        objective, w0,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"maxiter": max_iter, "ftol": 1e-12},
    )

    if not result.success:
        logger.warning(f"Risk parity optimization: {result.message}, falling back to equal weight")
        return w0

    return result.x


def equal_risk_contribution(cov_matrix: np.ndarray) -> np.ndarray:
    """等风险贡献 — risk_parity_weights 的别名"""
    return risk_parity_weights(cov_matrix)


def minimum_variance_weights(cov_matrix: np.ndarray) -> np.ndarray:
    """最小方差组合权重"""
    n = len(cov_matrix)

    def objective(w):
        return np.sqrt(w @ cov_matrix @ w)

    constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1}]
    bounds = [(0.0, 1.0) for _ in range(n)]
    w0 = np.ones(n) / n

    result = minimize(
        objective, w0,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"maxiter": 1000, "ftol": 1e-12},
    )
    return result.x if result.success else w0


def maximum_diversification_weights(cov_matrix: np.ndarray) -> np.ndarray:
    """最大分散化组合"""
    n = len(cov_matrix)
    vols = np.sqrt(np.diag(cov_matrix))

    def objective(w):
        port_vol = np.sqrt(w @ cov_matrix @ w)
        weighted_vol = np.sum(w * vols)
        return -(weighted_vol / port_vol) if port_vol > 0 else 0

    constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1}]
    bounds = [(0.0, 1.0) for _ in range(n)]
    w0 = np.ones(n) / n

    result = minimize(
        objective, w0,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"maxiter": 1000, "ftol": 1e-12},
    )
    return result.x if result.success else w0


class RiskParityPortfolio:
    """风险平价投资组合"""

    def __init__(self, assets_data: dict[str, pd.DataFrame],
                 lookback: int = 60, rebalance_freq: int = 30):
        """
        assets_data: {symbol: DataFrame with 'close' column}
        lookback: 协方差估计窗口
        rebalance_freq: 再平衡频率 (天)
        """
        self.assets = assets_data
        self.lookback = lookback
        self.rebalance_freq = rebalance_freq
        self.returns: pd.DataFrame | None = None
        self._build_returns()

    def _build_returns(self):
        """构建收益率矩阵"""
        rets = {}
        for sym, df in self.assets.items():
            # 统一时区：全部转为 tz-naive
            idx = df.index
            if hasattr(idx, 'tz') and idx.tz is not None:
                idx = idx.tz_localize(None)
            close = df["close"]
            close.index = idx
            rets[sym] = close.pct_change()
        self.returns = pd.DataFrame(rets).dropna()
        logger.info(f"Returns matrix: {self.returns.shape[0]} rows x {self.returns.shape[1]} assets")

    def estimate_covariance(self, idx: int) -> np.ndarray:
        """估计当前窗口的协方差矩阵"""
        window = self.returns.iloc[max(0, idx - self.lookback):idx]
        if len(window) < 20:
            return np.eye(len(self.assets)) * 0.01
        return window.cov().values

    def estimate_covariance_ewm(self, idx: int, halflife: int = 20) -> np.ndarray:
        """EWMA 协方差 (对近期赋予更高权重)"""
        window = self.returns.iloc[max(0, idx - self.lookback * 2):idx]
        if len(window) < 20:
            return np.eye(len(self.assets)) * 0.01
        # 指数加权协方差
        return window.ewm(halflife=halflife).cov().iloc[-len(self.assets):].values

    def backtest(self) -> dict:
        """
        回测风险平价策略
        返回: equity_curve, returns, metrics
        """
        symbols = list(self.assets.keys())
        n = len(symbols)
        prices = pd.DataFrame({s: self.assets[s]["close"] for s in symbols}).dropna()
        rets = self.returns.dropna()

        # 对齐
        common_idx = prices.index.intersection(rets.index)
        prices = prices.loc[common_idx]
        rets = rets.loc[common_idx]

        portfolio_returns = []
        current_weights = np.ones(n) / n

        for i in range(self.lookback, len(rets)):
            # 再平衡日
            if (i - self.lookback) % self.rebalance_freq == 0:
                cov = self.estimate_covariance_ewm(i)
                current_weights = risk_parity_weights(cov)

            # 当日收益率
            day_ret = np.sum(current_weights * rets.iloc[i].values)
            portfolio_returns.append(day_ret)

        portfolio_returns = pd.Series(
            portfolio_returns,
            index=rets.index[self.lookback:],
        )

        equity_curve = INITIAL_CAPITAL * (1 + portfolio_returns).cumprod()
        metrics = compute_all_metrics(portfolio_returns, equity_curve)

        return {
            "returns": portfolio_returns,
            "equity_curve": equity_curve,
            "metrics": metrics,
        }

    def get_current_weights(self) -> dict[str, float]:
        """获取当前推荐权重"""
        cov = self.estimate_covariance_ewm(len(self.returns))
        weights = risk_parity_weights(cov)
        symbols = list(self.assets.keys())
        return {symbols[i]: float(weights[i]) for i in range(len(symbols))}

    def risk_budget_report(self) -> pd.DataFrame:
        """
        风险预算报告
        每行: 资产 | 权重 | 波动率 | 风险贡献 | 风险贡献 %
        """
        cov = self.estimate_covariance_ewm(len(self.returns))
        weights = risk_parity_weights(cov)
        symbols = list(self.assets.keys())

        port_vol = np.sqrt(weights @ cov @ weights)
        mrc = cov @ weights / port_vol
        rc = weights * mrc
        rc_pct = rc / rc.sum() * 100

        vols = np.sqrt(np.diag(cov)) * np.sqrt(365)

        rows = []
        for i, sym in enumerate(symbols):
            rows.append({
                "symbol": sym,
                "weight_pct": round(weights[i] * 100, 1),
                "ann_vol_pct": round(vols[i] * 100, 1),
                "risk_contrib": round(rc[i] * 100, 2),
                "risk_contrib_pct": round(rc_pct[i], 1),
            })

        return pd.DataFrame(rows)


class PortfolioComparator:
    """组合对比：等权 vs 风险平价 vs 最小方差 vs 最大分散化"""

    @staticmethod
    def compare(assets_data: dict[str, pd.DataFrame]) -> dict:
        rp = RiskParityPortfolio(assets_data)

        # 等权组合
        symbols = list(assets_data.keys())
        n = len(symbols)
        ew_weights = np.ones(n) / n

        rets = rp.returns
        common = rets.index

        # 风险平价
        rp_result = rp.backtest()

        # 等权
        ew_returns = pd.Series(
            [np.sum(ew_weights * rets.loc[t].values) for t in common if t in rets.index],
            index=[t for t in common if t in rets.index]
        )
        ew_equity = INITIAL_CAPITAL * (1 + ew_returns).cumprod()
        ew_metrics = compute_all_metrics(ew_returns, ew_equity)

        results = {
            "risk_parity": {
                "label": "Risk Parity",
                "weights": rp.get_current_weights(),
                "metrics": rp_result["metrics"],
                "equity_curve": rp_result["equity_curve"],
                "returns": rp_result["returns"],
            },
            "equal_weight": {
                "label": "Equal Weight",
                "weights": {s: float(1/n) for s in symbols},
                "metrics": ew_metrics,
                "equity_curve": ew_equity,
                "returns": ew_returns,
            },
        }

        # 打印对比
        print()
        print("=" * 70)
        print("  Multi-Asset Portfolio Comparison")
        print("=" * 70)
        for key, r in results.items():
            m = r["metrics"]
            print(f"\n  [{r['label']}]")
            print(f"    Return: {m.get('年化收益率 (%)', 0):.1f}%  |  "
                  f"Sharpe: {m.get('夏普比率', 0):.2f}  |  "
                  f"MaxDD: {m.get('最大回撤 (%)', 0):.1f}%  |  "
                  f"Calmar: {m.get('卡玛比率', 0):.2f}")
            print(f"    Weights: {', '.join(f'{s}:{w:.1%}' for s, w in r['weights'].items())}")

        return results
