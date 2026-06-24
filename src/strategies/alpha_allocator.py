"""
动态 Alpha 组合分配器
- 根据市场状态实时调整策略权重
- 凯利公式动态仓位管理
- 多策略信号融合
"""
import pandas as pd
import numpy as np
from loguru import logger
from src.config import KELLY_FRACTION, POSITION_SIZE_PCT
from src.execution.risk import kelly_position_size


class DynamicAlphaAllocator:
    """
    动态 Alpha 分配器
    核心思想：不同策略在不同市场环境下表现不同
    根据市场状态动态分配资金给不同策略
    """

    def __init__(self, regime_detector, strategies: list, strategy_results: list[dict]):
        """
        regime_detector: 市场状态检测器
        strategies: 策略列表
        strategy_results: 各策略回测结果 (用于获取各策略在不同状态下的表现)
        """
        self.regime_detector = regime_detector
        self.strategies = strategies
        self.strategy_map = {s.name: s for s in strategies}
        self.strategy_results = strategy_results

        # 策略-状态表现矩阵
        self._regime_performance: dict[int, dict[str, float]] = {}
        self._current_weights: dict[str, float] = {}

    def fit(self, data: pd.DataFrame):
        """分析各策略在不同市场状态下的夏普比率"""
        regime = self.regime_detector.detect(data)
        returns = data["close"].pct_change().dropna()

        for regime_id in [0, 1, 2]:
            regime_idx = regime[regime == regime_id].index
            regime_returns = returns[returns.index.isin(regime_idx)]

            self._regime_performance[regime_id] = {}

            if len(regime_returns) < 20:
                self._regime_performance[regime_id] = {
                    r["strategy"]: 0.0 for r in self.strategy_results
                }
                continue

            for r in self.strategy_results:
                strategy_name = r["strategy"]
                strategy_ret = r["returns"]
                common = strategy_ret.index.intersection(regime_idx)
                if len(common) < 10:
                    self._regime_performance[regime_id][strategy_name] = 0.0
                    continue

                sr = strategy_ret.loc[common].dropna()
                if len(sr) < 10:
                    self._regime_performance[regime_id][strategy_name] = 0.0
                    continue
                excess = sr - 0.03 / 365
                raw_sharpe = (excess.mean() / (excess.std() + 1e-8)) * np.sqrt(365)
                # 裁剪极端值（缺失数据或过短窗口会导致数值爆炸）
                sharpe = float(np.clip(raw_sharpe, -10, 20))
                self._regime_performance[regime_id][strategy_name] = sharpe

        # 打印矩阵
        logger.info("策略×市场状态 夏普矩阵:")
        header = f"{'策略':<20}"
        for rid in [0, 1, 2]:
            labels = {0: "熊市", 1: "震荡", 2: "牛市"}
            header += f"{labels[rid]:>10}"
        logger.info(header)
        for r in self.strategy_results:
            name = r["strategy"]
            row = f"{name:<20}"
            for rid in [0, 1, 2]:
                sharpe = self._regime_performance[rid].get(name, 0)
                row += f"{sharpe:>10.2f}"
            logger.info(row)

    def allocate(self, current_regime: int) -> dict[str, float]:
        """
        根据当前市场状态分配策略权重
        使用 softmax 将夏普转为权重，再乘以凯利仓位
        """
        if current_regime not in self._regime_performance:
            # 均匀分配
            n = len(self.strategy_results)
            return {r["strategy"]: 1.0 / n for r in self.strategy_results}

        perf = self._regime_performance[current_regime]
        sharpes = np.array(list(perf.values()))
        sharpes = np.maximum(sharpes, 0)  # 负夏普给0权重

        # Softmax 温度参数
        temperature = 0.5
        exp_sharpes = np.exp(sharpes / temperature)
        weights = exp_sharpes / exp_sharpes.sum()

        result = {}
        for (name, _), w in zip(perf.items(), weights):
            result[name] = float(w)

        # 凯利调整
        if current_regime == 2:  # 牛市加仓
            kelly_mult = 1.0
        elif current_regime == 0:  # 熊市减仓
            kelly_mult = 0.5
        else:
            kelly_mult = 0.75

        for name in result:
            result[name] *= kelly_mult

        self._current_weights = result
        return result

    def get_combined_signal(self, data: pd.DataFrame,
                            current_regime: int | None = None) -> pd.Series:
        """
        生成融合信号
        """
        if current_regime is None:
            current_regime = int(self.regime_detector.detect(data).iloc[-1])

        weights = self.allocate(current_regime)

        combined = pd.Series(0.0, index=data.index)
        for s in self.strategies:
            name = s.name
            w = weights.get(name, 0.0)
            if w > 0:
                sig = s.generate_signals(data).clip(0, 1)
                combined += sig * w

        return combined

    def summary(self) -> str:
        """当前配置摘要"""
        regime_map = {0: "熊市", 1: "震荡", 2: "牛市"}
        lines = []
        for rid in sorted(self._regime_performance.keys()):
            label = regime_map.get(rid, str(rid))
            weights = self.allocate(rid)
            top = sorted(weights.items(), key=lambda x: x[1], reverse=True)[:3]
            top_str = ", ".join(f"{n}:{w:.1%}" for n, w in top)
            lines.append(f"  {label}: {top_str}")
        return "\n".join(lines)
