"""
市场状态识别 — 幻方量化基因核心模块
方法：
  1. HMM (隐马尔可夫模型) — 识别隐藏市场状态
  2. 波动率聚类 — 区分高波/低波环境
  3. 趋势强度 — ADX 风格趋势判断

输出: regime Series (0=熊市, 1=震荡, 2=牛市)
"""
import numpy as np
import pandas as pd
from hmmlearn import hmm
from loguru import logger


class MarketRegimeDetector:
    """
    市场状态检测器
    用 HMM 对多维特征建模，识别隐藏市场状态
    """

    def __init__(self, n_regimes: int = 3, lookback: int = 60):
        """
        n_regimes: 状态数 (默认3: 熊/震荡/牛)
        lookback: 滚动窗口
        """
        self.n_regimes = n_regimes
        self.lookback = lookback
        self.model: hmm.GaussianHMM | None = None
        self._regime_labels = {0: "BEAR", 1: "RANGE", 2: "BULL"}

    def _build_features(self, data: pd.DataFrame) -> pd.DataFrame:
        """构建多维特征矩阵"""
        close = data["close"]
        returns = close.pct_change()

        features = pd.DataFrame(index=data.index)

        # 1. 收益率 (多窗口)
        features["ret_5"] = returns.rolling(5).mean()
        features["ret_20"] = returns.rolling(20).mean()
        features["ret_60"] = returns.rolling(60).mean()

        # 2. 波动率
        features["vol_5"] = returns.rolling(5).std()
        features["vol_20"] = returns.rolling(20).std()

        # 3. 波动率变化率 (vol-of-vol)
        features["vol_change"] = features["vol_20"].pct_change(20)

        # 4. 价格距均线偏离 (趋势强度)
        ma_20 = close.rolling(20).mean()
        ma_60 = close.rolling(60).mean()
        features["ma_dev_20"] = (close - ma_20) / ma_20
        features["ma_dev_60"] = (close - ma_60) / ma_60

        # 5. 趋势持续性 (连续涨跌天数)
        direction = (returns > 0).astype(int)
        streak = direction.groupby((direction != direction.shift(1)).cumsum()).cumcount() + 1
        streak[direction == 0] = -streak[direction == 0]
        features["streak"] = streak

        # 6. 成交量相对变化
        features["vol_ratio"] = data["volume"] / data["volume"].rolling(60).mean()

        return features.dropna()

    def fit(self, data: pd.DataFrame) -> np.ndarray:
        """
        训练 HMM 模型
        返回: 状态序列
        """
        features = self._build_features(data)
        X = features.values

        # 标准化
        self._mean = X.mean(axis=0)
        self._std = X.std(axis=0) + 1e-8
        X_norm = (X - self._mean) / self._std

        logger.info(f"HMM 训练: {len(X)} 样本, {X.shape[1]} 特征, {self.n_regimes} 状态")

        # 训练 HMM
        self.model = hmm.GaussianHMM(
            n_components=self.n_regimes,
            covariance_type="full",
            n_iter=200,
            random_state=42,
        )
        self.model.fit(X_norm)

        # 预测状态
        states = self.model.predict(X_norm)

        # 把状态映射为 0=熊, 1=震荡, 2=牛 (按该状态下的平均收益排序)
        regime_returns = {}
        for s in range(self.n_regimes):
            mask = states == s
            if mask.sum() > 0:
                regime_returns[s] = features["ret_20"].iloc[mask].mean()
            else:
                regime_returns[s] = 0

        # 按收益率排序，最低=熊，最高=牛
        sorted_regimes = sorted(regime_returns.items(), key=lambda x: x[1])
        mapping = {sorted_regimes[i][0]: i for i in range(self.n_regimes)}

        mapped_states = np.array([mapping[s] for s in states])

        # 统计
        for regime_id in range(self.n_regimes):
            count = (mapped_states == regime_id).sum()
            pct = count / len(mapped_states) * 100
            avg_ret = features["ret_20"].iloc[mapped_states == regime_id].mean() * 100
            label = self._regime_labels[regime_id]
            logger.info(f"  状态 [{label}]: {pct:.1f}% 时间, 平均20日收益: {avg_ret:.2f}%")

        return mapped_states

    def predict(self, data: pd.DataFrame) -> pd.Series:
        """
        对新数据预测状态
        如果模型未训练则自动训练
        """
        if self.model is None:
            states = self.fit(data)
            return pd.Series(states, index=self._build_features(data).index)

        features = self._build_features(data)
        X = (features.values - self._mean) / self._std
        states = self.model.predict(X)
        return pd.Series(states, index=features.index)

    def get_regime_weights(self, regime: int) -> dict[str, float]:
        """
        根据市场状态返回推荐策略权重
        熊市: 均值回归 + 网格 + 现金
        震荡: 网格 + RSI + MACD
        牛市: 动量 + MACD + 均线交叉
        """
        if regime == 0:  # 熊市
            return {
                "bollinger_bands": 0.25,
                "rsi": 0.15,
                "grid": 0.15,
                "macd": 0.10,
                "ma_cross_20_50": 0.05,
                "dual_momentum": 0.05,
                "bb_rsi_combo": 0.05,
                "cash": 0.20,
            }
        elif regime == 1:  # 震荡
            return {
                "bollinger_bands": 0.20,
                "grid": 0.20,
                "rsi": 0.15,
                "bb_rsi_combo": 0.15,
                "macd": 0.10,
                "ma_cross_20_50": 0.05,
                "dual_momentum": 0.05,
                "cash": 0.10,
            }
        else:  # 牛市
            return {
                "dual_momentum": 0.25,
                "macd": 0.20,
                "ma_cross_20_50": 0.20,
                "bollinger_bands": 0.10,
                "bb_rsi_combo": 0.05,
                "grid": 0.05,
                "rsi": 0.05,
                "cash": 0.10,
            }


class ADXRegimeDetector:
    """
    简化版：基于 ADX 和价格趋势判断市场状态
    不需要 HMM 训练，快速可用
    """

    def __init__(self, adx_threshold: int = 25):
        self.adx_threshold = adx_threshold

    def detect(self, data: pd.DataFrame) -> pd.Series:
        """返回 0=熊, 1=震荡, 2=牛"""
        high, low, close = data["high"], data["low"], data["close"]

        # ATR
        tr = pd.concat([
            high - low,
            (high - close.shift(1)).abs(),
            (low - close.shift(1)).abs(),
        ], axis=1).max(axis=1)

        atr = tr.rolling(14).mean()

        # +DM / -DM
        up_move = high.diff()
        down_move = -low.diff()

        plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0)
        minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0)

        plus_di = 100 * pd.Series(plus_dm, index=data.index).rolling(14).mean() / atr
        minus_di = 100 * pd.Series(minus_dm, index=data.index).rolling(14).mean() / atr

        # ADX
        dx = 100 * abs(plus_di - minus_di) / (plus_di + minus_di + 1e-8)
        adx = dx.rolling(14).mean()

        # 价格趋势
        ma_50 = close.rolling(50).mean()
        ma_200 = close.rolling(200).mean()
        trend_up = (close > ma_50) & (ma_50 > ma_200)
        trend_down = (close < ma_50) & (ma_50 < ma_200)

        regime = pd.Series(1, index=data.index, dtype=int)  # 默认震荡
        # 牛市: 趋势向上 + ADX > 阈值
        regime[(adx > self.adx_threshold) & trend_up] = 2
        # 熊市: 趋势向下 + ADX > 阈值
        regime[(adx > self.adx_threshold) & trend_down] = 0

        return regime


class VolatilityRegimeDetector:
    """基于波动率的快速状态识别"""

    def __init__(self, high_vol_percentile: float = 75,
                 low_vol_percentile: float = 25):
        self.high_vol_pct = high_vol_percentile
        self.low_vol_pct = low_vol_percentile

    def detect(self, data: pd.DataFrame) -> pd.Series:
        """返回 0=低波, 1=中波, 2=高波"""
        returns = data["close"].pct_change()
        vol = returns.rolling(20).std()

        high_threshold = vol.rolling(252).quantile(self.high_vol_pct / 100)
        low_threshold = vol.rolling(252).quantile(self.low_vol_pct / 100)

        regime = pd.Series(1, index=data.index, dtype=int)
        regime[vol > high_threshold] = 2
        regime[vol < low_threshold] = 0

        return regime
