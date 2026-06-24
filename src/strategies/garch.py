"""
GARCH 波动率预测 — 幻方遗传基因
============================
  - EGARCH / GJR-GARCH (捕捉波动率非对称性)
  - 波动率锥 (term structure of volatility)
  - 动态 VaR / CVaR (基于预测波动率而非历史)
  - 波动率预警系统

Ref: Bollerslev (1986), Nelson (1991), Glosten-Jagannathan-Runkle (1993)
"""
import numpy as np
import pandas as pd
from arch import arch_model
from scipy import stats
from loguru import logger


class GARCHEstimator:
    """
    GARCH 波动率估计器
    支持: GARCH(1,1), EGARCH(1,1), GJR-GARCH(1,1)

    关键洞察: 金融市场波动率有三特征
      1. 波动率聚集 (volatility clustering) → GARCH
      2. 杠杆效应 (跌时波动涨得比涨时多) → EGARCH / GJR-GARCH
      3. 均值回归 (波动率长期回归均值)
    """

    def __init__(self, p: int = 1, q: int = 1, model_type: str = "GJR-GARCH"):
        self.p = p
        self.q = q
        self.model_type = model_type  # "GARCH", "EGARCH", "GJR-GARCH"
        self._fitted = None
        self._forecast_variance = None

    def fit(self, returns: pd.Series, rescale: bool = True) -> "GARCHEstimator":
        """
        拟合 GARCH 模型

        rescale: 收益率放大100倍以提高数值稳定性（标准做法）
        """
        y = returns.dropna()
        self._returns_raw = y.copy()  # save unscaled for cone
        if rescale:
            y = y * 100  # 百分比收益率

        self._train_data = y

        vol_map = {
            "GARCH": "Garch",
            "EGARCH": "EGARCH",
            "GJR-GARCH": "Garch",
        }
        vol_type = vol_map.get(self.model_type, "Garch")
        o_param = 1 if self.model_type == "GJR-GARCH" else 0

        try:
            model = arch_model(
                y,
                vol=vol_type,
                p=self.p,
                q=self.q,
                o=o_param,
                dist="skewt",  # 偏t分布 — 肥尾 + 不对称
            )
            self._fitted = model.fit(disp="off", show_warning=False)
            logger.success(
                f"{self.model_type}({self.p},{self.q}) fitted: "
                f"omega={self._fitted.params.get('omega', 0):.4f}, "
                f"log-likelihood={self._fitted.loglikelihood:.1f}"
            )

            # 提取条件波动率 (年化)
            self.cond_vol = self._fitted.conditional_volatility
            if rescale:
                self.cond_vol = self.cond_vol / 100 * np.sqrt(365)
            else:
                self.cond_vol = self.cond_vol * np.sqrt(365)

        except Exception as e:
            logger.error(f"GARCH fit failed: {e}")
            self._fitted = None
            self.cond_vol = pd.Series(index=y.index, dtype=float)

        return self

    @property
    def fitted(self) -> bool:
        return self._fitted is not None

    @property
    def params(self) -> dict:
        """模型参数"""
        if not self.fitted:
            return {}
        return self._fitted.params.to_dict()

    @property
    def half_life(self) -> float | None:
        """
        波动率半衰期 (天)
        反映波动率冲击衰减速度
        """
        if not self.fitted:
            return None
        alpha = self.params.get("alpha[1]", 0)
        beta = self.params.get("beta[1]", 0)
        persistence = alpha + beta
        if persistence <= 0 or persistence >= 1:
            return None
        return float(np.log(0.5) / np.log(persistence))

    @property
    def long_run_vol(self) -> float | None:
        """长期无条件波动率 (年化)"""
        if not self.fitted:
            return None
        omega = self.params.get("omega", 0)
        alpha = self.params.get("alpha[1]", 0)
        beta = self.params.get("beta[1]", 0)
        persistence = alpha + beta
        if persistence >= 1:
            return None
        return float(np.sqrt(omega / (1 - persistence)))

    def forecast(self, horizon: int = 30) -> np.ndarray:
        """预测未来 horizon 天的条件波动率"""
        if not self.fitted:
            return np.full(horizon, np.nan)

        forecast = self._fitted.forecast(horizon=horizon)
        variance = forecast.variance.values[-1, :]  # 最后一行是预测

        # rescale back
        if hasattr(self, "_train_data"):
            variance = variance / 10000  # (returns * 100)^2 → returns^2
        vol = np.sqrt(variance) * np.sqrt(365)
        return vol

    def forecast_cone(self, percentiles: list[int] = [5, 25, 50, 75, 95],
                      horizon: int = 30) -> pd.DataFrame:
        """
        波动率锥 — 基于历史窗口的波动率分位数
        用于回答"当前波动率处在历史什么位置"
        """
        if not hasattr(self, "_returns_raw"):
            return pd.DataFrame()

    def forecast_cone(self, percentiles: list[int] = [5, 25, 50, 75, 95],
                      horizon: int = 30) -> pd.DataFrame:
        """
        波动率锥 — 基于历史窗口的波动率分位数
        用于回答"当前波动率处在历史什么位置"

        注意: 最小窗口为5天，所以前4个horizon返回NaN
        """
        if not hasattr(self, "_returns_raw"):
            return pd.DataFrame()

        y = self._returns_raw
        cone = {p: [] for p in percentiles}
        for h in range(1, horizon + 1):
            rolling_vol = y.rolling(h).std().dropna() * np.sqrt(365)
            if len(rolling_vol) < 10:
                for p in percentiles:
                    cone[p].append(np.nan)
            else:
                for p in percentiles:
                    cone[p].append(float(np.percentile(rolling_vol, p)))

        return pd.DataFrame(cone, index=range(1, horizon + 1))

        return pd.DataFrame(cone, index=range(1, horizon + 1))


class DynamicVaR:
    """
    动态 VaR / CVaR 计算器
    基于 GARCH 条件波动率而非静态历史 VaR
    """

    def __init__(self, garch: GARCHEstimator | None = None):
        self.garch = garch

    def compute(self, returns: pd.Series,
                confidence: float = 0.95,
                use_garch: bool = True) -> float:
        """
        当前 VaR (日)
        """
        if use_garch and self.garch is not None and self.garch.fitted:
            # GARCH 条件波动率
            current_vol = float(self.garch.cond_vol.iloc[-1]) / np.sqrt(365)
        else:
            current_vol = returns.tail(60).std()

        # 使用偏t分布的分位数 (更合适的尾部建模)
        try:
            params = stats.skewnorm.fit(returns.dropna())
            var_z = stats.skewnorm.ppf(1 - confidence, *params)
        except Exception:
            # fallback: 正态分布
            var_z = stats.norm.ppf(1 - confidence)

        return float(abs(var_z) * current_vol)

    def cvar(self, returns: pd.Series,
             confidence: float = 0.95,
             use_garch: bool = True) -> float:
        """当前 CVaR (日) — 尾部期望损失"""
        var = self.compute(returns, confidence, use_garch)
        tail = returns[returns <= -var]
        return float(abs(tail.mean())) if len(tail) > 0 else var


class VolatilityWarning:
    """波动率预警系统"""

    def __init__(self, garch: GARCHEstimator | None = None):
        self.garch = garch

    def analyze(self, returns: pd.Series) -> dict:
        """
        波动率环境分析
        返回: 当前波动率分位数、预警级别、建议仓位
        """
        vol_20 = returns.rolling(20).std().dropna() * np.sqrt(365)
        current_vol = float(vol_20.iloc[-1])

        # 历史分位数
        percentile_80 = float(np.percentile(vol_20, 80))
        percentile_95 = float(np.percentile(vol_20, 95))
        vol_percentile = float(stats.percentileofscore(vol_20, current_vol))

        # 预警级别
        if current_vol > percentile_95:
            level = "CRITICAL"
            suggested_position = 0.10  # 极端波动 → 10%仓位
        elif current_vol > percentile_80:
            level = "HIGH"
            suggested_position = 0.15
        elif vol_percentile < 20:
            level = "LOW"
            suggested_position = 0.25  # 低波动 → 可以加仓
        else:
            level = "NORMAL"
            suggested_position = 0.20

        # GARCH 预测
        garch_forecast = None
        if self.garch is not None and self.garch.fitted:
            garch_forecast = float(self.garch.forecast(horizon=1)[0])

        return {
            "current_vol": round(current_vol * 100, 2),
            "vol_percentile": round(vol_percentile, 1),
            "level": level,
            "suggested_position": suggested_position,
            "vol_80th": round(percentile_80 * 100, 2),
            "vol_95th": round(percentile_95 * 100, 2),
            "garch_forecast": round(garch_forecast * 100, 2) if garch_forecast else None,
        }
