"""
实时交易循环 — DeepSeek Quant Live Runner
=========================================
- 定时拉取最新数据（增量更新）
- 运行 HMM 市场状态识别
- 更新策略信号 + Alpha 权重
- 更新 GARCH 波动率预测
- 推送状态到仪表盘
- 信号持久化到 JSON
"""
import json
import time
import threading
from pathlib import Path
from datetime import datetime, timedelta
from typing import Any

import pandas as pd
import numpy as np
from loguru import logger

from src.config import DATA_DIR, REPORTS_DIR, CRYPTO_SYMBOLS
from src.data.fetcher import fetch_crypto_ohlcv
from src.strategies.regime import ADXRegimeDetector, MarketRegimeDetector
from src.strategies.garch import GARCHEstimator, VolatilityWarning, DynamicVaR
from src.execution.risk import compute_var_limits

STATE_FILE = DATA_DIR / "live_state.json"
SIGNAL_HISTORY_FILE = DATA_DIR / "signal_history.parquet"


class LiveRunner:
    """实时运行器 — 后台定时循环"""

    def __init__(self, dashboard_state: dict, strategies: list,
                 interval_minutes: int = 15):
        self.state = dashboard_state
        self.strategies = strategies
        self.strategy_map = {s.name: s for s in strategies}
        self.interval = interval_minutes
        self.running = False
        self.last_update: datetime | None = None

        # 缓存的模型（避免每次重训 HMM）
        self.hmm_detector: MarketRegimeDetector | None = None
        self.garch: GARCHEstimator | None = None
        self.btc_data: pd.DataFrame | None = None

        # 信号历史
        self.signal_history: pd.DataFrame | None = None
        self._load_signal_history()

    def _load_signal_history(self):
        if SIGNAL_HISTORY_FILE.exists():
            try:
                self.signal_history = pd.read_parquet(SIGNAL_HISTORY_FILE)
                logger.info(f"Loaded signal history: {len(self.signal_history)} rows")
            except Exception:
                self.signal_history = pd.DataFrame()

    def _save_signal_history(self, signals: dict[str, float], regime: int):
        row = {"timestamp": datetime.now(), "regime": regime}
        row.update(signals)
        new_row = pd.DataFrame([row]).set_index("timestamp")

        if self.signal_history is not None and not self.signal_history.empty:
            self.signal_history = pd.concat([self.signal_history, new_row])
        else:
            self.signal_history = new_row

        # 只保留最近 10000 行
        if len(self.signal_history) > 10000:
            self.signal_history = self.signal_history.iloc[-10000:]

        try:
            self.signal_history.to_parquet(SIGNAL_HISTORY_FILE)
        except Exception as e:
            logger.warning(f"Signal history save failed: {e}")

    def _save_state(self):
        """持久化当前状态到 JSON"""
        payload = {
            "updated": datetime.now().isoformat(),
            "regime": self.state.get("regime"),
            "regime_label": self.state.get("regime_label"),
            "alpha_weights": self.state.get("alpha_weights", {}),
            "vol_warning": self.state.get("risk_metrics", {}).get("vol_warning_level"),
            "current_vol": self.state.get("risk_metrics", {}).get("current_vol"),
            "signals": self.state.get("signals", {}),
        }
        STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
        with open(STATE_FILE, "w") as f:
            json.dump(payload, f, indent=2, default=str)

    def load_state(self):
        """从磁盘恢复状态"""
        if STATE_FILE.exists():
            with open(STATE_FILE) as f:
                saved = json.load(f)
            self.state.update({
                "regime": saved.get("regime"),
                "regime_label": saved.get("regime_label"),
                "alpha_weights": saved.get("alpha_weights", {}),
                "signals": saved.get("signals", {}),
            })
            logger.info(f"Restored state from {STATE_FILE}")

    def _fetch_incremental(self) -> pd.DataFrame | None:
        """增量拉取 BTC 数据"""
        try:
            df = fetch_crypto_ohlcv("BTC/USDT", timeframe="1d")
            if df is not None and len(df) > 0:
                self.btc_data = df
                return df
        except Exception as e:
            logger.warning(f"Data fetch failed: {e}")
            return self.btc_data  # 用缓存
        return None

    def _update_regime(self, data: pd.DataFrame) -> int:
        """快速更新市场状态（用 ADX，不重训 HMM）"""
        # ADX 快速判断
        adx = ADXRegimeDetector(adx_threshold=25)
        regime_series = adx.detect(data)
        if regime_series is not None and len(regime_series) > 0:
            return int(regime_series.iloc[-1])

        # 如果 HMM 已训练，用它
        if self.hmm_detector is not None:
            try:
                reg = self.hmm_detector.predict(data)
                return int(reg.iloc[-1]) if len(reg) > 0 else 1
            except Exception:
                pass
        return 1  # 默认震荡

    def _update_garch(self, returns: pd.Series):
        """增量更新 GARCH"""
        try:
            if self.garch is None or not self.garch.fitted:
                self.garch = GARCHEstimator(p=1, q=1, model_type="GJR-GARCH")
                self.garch.fit(returns)

            vol_warn = VolatilityWarning(self.garch).analyze(returns)
            dyn_var = DynamicVaR(self.garch)

            garch_var = dyn_var.compute(returns, 0.95, use_garch=True)
            garch_cvar = dyn_var.cvar(returns, 0.95, use_garch=True)

            forecast = self.garch.forecast(horizon=5)

            # 波动率锥 (保留最近计算)
            try:
                cone = self.garch.forecast_cone(horizon=30)
                self.state["vol_cone"] = [
                    [int(i)] + [round(float(cone.loc[i, p]), 2) for p in cone.columns]
                    for i in cone.index
                ]
            except Exception:
                pass

            self.state["risk_metrics"].update({
                "vol_warning_level": vol_warn["level"],
                "vol_percentile": vol_warn["vol_percentile"],
                "current_vol": vol_warn["current_vol"],
                "half_life": round(self.garch.half_life, 1) if self.garch.half_life else None,
                "long_run_vol": round(self.garch.long_run_vol * 100, 1) if self.garch.long_run_vol else None,
                "garch_var_95": round(garch_var * 100, 2),
                "garch_cvar_95": round(garch_cvar * 100, 2),
                "forecast_5d": [round(float(v) * 100, 1) for v in forecast[:5]],
            })
        except Exception as e:
            logger.warning(f"GARCH update failed: {e}")

    def _generate_signals(self, data: pd.DataFrame) -> dict[str, float]:
        """生成所有策略的当前信号"""
        signals = {}
        for s in self.strategies:
            try:
                sig_series = s.generate_signals(data)
                signals[s.name] = float(sig_series.iloc[-1])
            except Exception as e:
                signals[s.name] = 0.0
        return signals

    def _compute_alpha_weights(self, regime: int, signals: dict) -> dict[str, float]:
        """简化 Alpha 权重：基于当前市场状态"""
        # 使用预设模板（避免需要完整回测结果）
        if regime == 0:  # BEAR
            weights = {
                "bollinger_bands": 0.20,
                "rsi": 0.15,
                "grid": 0.15,
                "bb_rsi_combo": 0.15,
                "macd": 0.10,
                "ma_cross_20_50": 0.05,
                "dual_momentum": 0.05,
                "cash": 0.15,
            }
        elif regime == 2:  # BULL
            weights = {
                "dual_momentum": 0.25,
                "macd": 0.20,
                "ma_cross_20_50": 0.20,
                "bollinger_bands": 0.15,
                "bb_rsi_combo": 0.05,
                "grid": 0.05,
                "rsi": 0.05,
                "cash": 0.05,
            }
        else:  # RANGE
            weights = {
                "bollinger_bands": 0.20,
                "grid": 0.20,
                "rsi": 0.15,
                "bb_rsi_combo": 0.15,
                "macd": 0.10,
                "ma_cross_20_50": 0.10,
                "dual_momentum": 0.05,
                "cash": 0.05,
            }
        return weights

    def tick(self) -> dict:
        """执行一次更新循环"""
        now = datetime.now()
        logger.info(f"Tick: {now.strftime('%H:%M:%S')}")

        result = {"status": "ok", "time": now.isoformat()}

        # 1. 数据
        data = self._fetch_incremental()
        if data is None or len(data) < 50:
            result["status"] = "no_data"
            return result

        # 2. 市场状态
        regime = self._update_regime(data)
        regime_labels = {0: "BEAR", 1: "RANGE", 2: "BULL"}
        regime_label = regime_labels.get(regime, "UNKNOWN")
        logger.info(f"  Regime: {regime_label}")

        # 3. 策略信号
        signals = self._generate_signals(data)
        alpha_weights = self._compute_alpha_weights(regime, signals)

        # 4. GARCH
        returns = data["close"].pct_change().dropna()
        if len(returns) > 60:
            self._update_garch(returns)

        # 5. 风控
        try:
            var_limits = compute_var_limits(returns)
        except Exception:
            var_limits = {"var_95": 0.0, "var_99": 0.0, "cvar_95": 0.0}

        # 6. 更新仪表盘状态
        self.state.update({
            "regime": regime,
            "regime_label": regime_label,
            "signals": signals,
            "alpha_weights": alpha_weights,
        })
        self.state["risk_metrics"].update({
            "var_95": round(var_limits["var_95"] * 100, 2),
            "cvar_95": round(var_limits["cvar_95"] * 100, 2),
            "suggested_position": (
                f"{alpha_weights.get('cash', 0.1) * 100:.0f}% invested"
                f" ({regime_label} mode)"
            ),
        })
        self.state["current_time"] = now.strftime("%Y-%m-%d %H:%M:%S")

        # 追加市场状态历史 (保留最近 500 条)
        rh = self.state.setdefault("regime_history", [])
        rh.append([now.strftime("%Y-%m-%d"), regime])
        if len(rh) > 500:
            self.state["regime_history"] = rh[-500:]
        else:
            self.state["regime_history"] = rh

        # 7. 持久化
        self._save_signal_history(signals, regime)
        self._save_state()

        self.last_update = now

        # 汇总当前信号
        active_signals = {k: v for k, v in signals.items() if v > 0}
        result.update({
            "regime": regime_label,
            "active_signals": active_signals,
            "top_strategies": sorted(alpha_weights.items(), key=lambda x: x[1], reverse=True)[:3],
        })

        return result

    def start(self, dashboard_state_updater=None):
        """启动后台循环（在主线程中阻塞运行）"""
        self.running = True
        logger.info(f"Live runner started (interval={self.interval}min)")

        import schedule

        # 立即执行一次
        self.tick()

        # 定时调度
        schedule.every(self.interval).minutes.do(self.tick)

        while self.running:
            schedule.run_pending()
            time.sleep(5)

    def stop(self):
        self.running = False
        logger.info("Live runner stopped")


def run_live_mode(args, state: dict, strategies: list):
    """--live 模式入口"""
    runner = LiveRunner(state, strategies, interval_minutes=args.interval)

    # 尝试恢复状态
    runner.load_state()

    # 启动后台线程
    live_thread = threading.Thread(
        target=runner.start,
        daemon=True,
        name="live-runner",
    )
    live_thread.start()

    logger.success(f"Live mode active — updating every {args.interval}min")
    return runner
