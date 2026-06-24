#!/usr/bin/env python3
"""
DeepSeek Quant — 量化交易研究平台 · 幻方量化基因
================================================
多策略回测 · HMM 市场状态识别 · 动态 Alpha 分配 · Web 仪表盘

用法:
  python main.py                      默认: 完整模式 (回测 + HMM + 仪表盘)
  python main.py --mode backtest      仅回测 + 图表
  python main.py --mode full          完整模式 (回测 + HMM + Alpha + 仪表盘)
  python main.py --alpaca             接入 Alpaca 纸交易
  python main.py --no-dashboard       不启动 Web 仪表盘
  python main.py --port 8080          仪表盘自定义端口
"""
import sys
import os
import warnings
import argparse
from pathlib import Path
from datetime import datetime

sys.path.insert(0, str(Path(__file__).resolve().parent))

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from loguru import logger

from src.config import (
    CRYPTO_SYMBOLS, STOCK_SYMBOLS,
    INITIAL_CAPITAL, RISK_FREE_RATE, REPORTS_DIR,
    MomentumConfig, MeanReversionConfig, GridConfig, StatArbConfig,
    MAX_DRAWDOWN_LIMIT, STOP_LOSS_PCT,
)
from src.data.fetcher import (
    fetch_crypto_ohlcv, fetch_stock_ohlcv,
    get_price_matrix, train_test_split,
)
from src.strategies.momentum import DualMomentumStrategy, MACDStrategy, MACrossStrategy
from src.strategies.mean_reversion import (
    BollingerBandsStrategy, RSIStrategy, BBRSICombinedStrategy,
)
from src.strategies.grid import GridStrategy
from src.strategies.arbitrage import (
    StatArbStrategy, find_cointegrated_pairs, SimplePairStrategy,
)
from src.strategies.base import MultiStrategy
from src.strategies.regime import MarketRegimeDetector, ADXRegimeDetector
from src.strategies.alpha_allocator import DynamicAlphaAllocator
from src.backtest.engine import run_backtest, run_multi_backtest, run_walk_forward
from src.backtest.metrics import compute_all_metrics
from src.execution.risk import compute_var_limits, kelly_position_size
from src.dashboard import update_state, run_dashboard
from src.strategies.garch import GARCHEstimator, DynamicVaR, VolatilityWarning  # noqa: used in run_full_mode
from src.strategies.risk_parity import RiskParityPortfolio, PortfolioComparator

warnings.filterwarnings("ignore")
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["SimHei", "DejaVu Sans", "Arial"]
plt.rcParams["axes.unicode_minus"] = False


# ═══════════════════════════════════════════════════════════
# 策略工厂
# ═══════════════════════════════════════════════════════════
def build_strategies() -> list:
    return [
        DualMomentumStrategy(MomentumConfig()),
        MACDStrategy(fast=12, slow=26, signal=9),
        MACrossStrategy(fast=20, slow=50),
        BollingerBandsStrategy(MeanReversionConfig()),
        RSIStrategy(MeanReversionConfig()),
        BBRSICombinedStrategy(MeanReversionConfig()),
        GridStrategy(GridConfig(grid_levels=10)),
    ]


# ═══════════════════════════════════════════════════════════
# 可视化
# ═══════════════════════════════════════════════════════════
def plot_equity_curves(results: list[dict], asset_name: str, save_path: str):
    """多策略权益曲线对比"""
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle(f"DeepSeek Quant — {asset_name}", fontsize=16, fontweight="bold")
    colors = plt.cm.tab10(np.linspace(0, 1, len(results)))

    ax1 = axes[0, 0]
    ax1.axhline(y=INITIAL_CAPITAL, color="gray", linestyle="--", alpha=0.5)
    for r, c in zip(results, colors):
        eq = r["equity_curve"]
        sharpe = r["metrics"].get("夏普比率", 0)
        ax1.plot(eq.index, eq.values, color=c, linewidth=1.5,
                 label=f"{r['strategy']} (Sharpe={sharpe:.2f})")
    ax1.set_title("Equity Curve")
    ax1.set_ylabel("Equity ($)")
    ax1.legend(fontsize=8, loc="upper left")
    ax1.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x:,.0f}"))

    ax2 = axes[0, 1]
    for r, c in zip(results, colors):
        eq = r["equity_curve"]
        peak = eq.expanding().max()
        dd = (eq - peak) / peak * 100
        ax2.fill_between(dd.index, 0, dd.values, color=c, alpha=0.3, label=r["strategy"])
    ax2.set_title("Drawdown (%)")
    ax2.legend(fontsize=8, loc="lower left")

    ax3 = axes[1, 0]
    names = [r["strategy"] for r in results]
    sharpes = [r["metrics"].get("夏普比率", 0) for r in results]
    ax3.barh(names, sharpes, color=colors)
    ax3.axvline(x=0, color="black", linewidth=0.8)
    ax3.axvline(x=1.0, color="green", linestyle="--", alpha=0.5, label="Good (>1.0)")
    ax3.set_title("Sharpe Ratio")
    ax3.legend(fontsize=8)

    ax4 = axes[1, 1]
    metric_names = ["Ann.Return", "Max DD", "Sharpe", "Calmar", "Win Rate"]
    data_matrix = []
    for r in results:
        m = r["metrics"]
        data_matrix.append([
            m.get("年化收益率 (%)", 0),
            abs(m.get("最大回撤 (%)", 0)),
            m.get("夏普比率", 0),
            m.get("卡玛比率", 0),
            m.get("胜率 (%)", 0),
        ])
    data_matrix = np.array(data_matrix)
    from sklearn.preprocessing import MinMaxScaler
    scaled = MinMaxScaler().fit_transform(data_matrix)
    ax4.imshow(scaled.T, cmap="RdYlGn", aspect="auto")
    ax4.set_xticks(range(len(names)))
    ax4.set_xticklabels(names, rotation=45, ha="right", fontsize=8)
    ax4.set_yticks(range(len(metric_names)))
    ax4.set_yticklabels(metric_names, fontsize=9)
    for i in range(len(names)):
        for j in range(len(metric_names)):
            val = data_matrix[i, j]
            ax4.text(i, j, f"{val:.1f}", ha="center", va="center", fontsize=7, fontweight="bold",
                     color="white" if scaled.T[j, i] < 0.3 or scaled.T[j, i] > 0.7 else "black")
    ax4.set_title("Strategy Heatmap")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Chart saved: {save_path}")


def plot_combined_equity(results: list[dict], asset_name: str, save_path: str):
    """最佳策略权益 + 收益分布"""
    if not results:
        return
    best = max(results, key=lambda r: r["metrics"].get("夏普比率", -999))
    eq = best["equity_curve"]
    ret = best["returns"]
    m = best["metrics"]
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10), gridspec_kw={"height_ratios": [3, 1]})
    ax1.plot(eq.index, eq.values, color="#1f77b4", linewidth=2, label=best["strategy"])
    ax1.fill_between(eq.index, INITIAL_CAPITAL, eq.values,
                     where=eq.values >= INITIAL_CAPITAL, color="green", alpha=0.1)
    ax1.fill_between(eq.index, INITIAL_CAPITAL, eq.values,
                     where=eq.values < INITIAL_CAPITAL, color="red", alpha=0.1)
    ax1.axhline(y=INITIAL_CAPITAL, color="gray", linestyle="--", alpha=0.5)
    ax1.set_title(f"Best: {best['strategy']} — {asset_name}", fontsize=14, fontweight="bold")
    ax1.set_ylabel("Equity ($)")
    ax1.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x:,.0f}"))
    ax1.legend(fontsize=10)
    summary = (
        f"Init: ${INITIAL_CAPITAL:,.0f} | Final: ${eq.iloc[-1]:,.0f} | "
        f"Return: {m.get('总收益率 (%)', 0):.1f}% | Ann: {m.get('年化收益率 (%)', 0):.1f}% | "
        f"Sharpe: {m.get('夏普比率', 0):.2f} | MaxDD: {m.get('最大回撤 (%)', 0):.1f}%"
    )
    ax1.text(0.5, -0.12, summary, transform=ax1.transAxes, fontsize=9,
             ha="center", va="top",
             bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow", alpha=0.8))
    ret_clean = ret.dropna()
    ax2.hist(ret_clean * 100, bins=100, color="#1f77b4", alpha=0.7, edgecolor="white")
    ax2.axvline(x=0, color="red", linestyle="--", linewidth=1)
    ax2.axvline(x=ret_clean.mean() * 100, color="green", linestyle="-", linewidth=1.5,
                label=f"Mean: {ret_clean.mean()*100:.3f}%")
    ax2.set_title("Daily Returns Distribution")
    ax2.set_xlabel("Return (%)")
    ax2.set_ylabel("Frequency")
    ax2.legend(fontsize=9)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Best chart saved: {save_path}")


# ═══════════════════════════════════════════════════════════
# 报告输出
# ═══════════════════════════════════════════════════════════
def print_report(asset_name: str, results: list[dict], title: str = ""):
    """终端美化报告"""
    print()
    print("=" * 80)
    header = f"DeepSeek Quant · {title or asset_name}"
    print(f"  {header}")
    print(f"  Init: ${INITIAL_CAPITAL:,.0f}  |  Risk-Free: {RISK_FREE_RATE*100:.0f}%")
    print("=" * 80)

    sorted_results = sorted(results, key=lambda r: r["metrics"].get("夏普比率", -999), reverse=True)
    for rank, r in enumerate(sorted_results, 1):
        m = r["metrics"]
        sharpe = m.get("夏普比率", 0)
        if sharpe >= 2.0:
            grade = "*** Excellent"
        elif sharpe >= 1.0:
            grade = "**  Good"
        elif sharpe >= 0.5:
            grade = "*   Fair"
        elif sharpe >= 0:
            grade = "X   Flat"
        else:
            grade = "XX  Loss"
        print(f"\n  [{rank}] {r['strategy']:<20}  {grade}")
        print(f"      Return: {m.get('总收益率 (%)', 0):7.2f}%  |  Ann: {m.get('年化收益率 (%)', 0):7.2f}%  |  "
              f"Vol: {m.get('年化波动率 (%)', 0):7.2f}%")
        print(f"      Sharpe: {m.get('夏普比率', 0):.3f}  |  Sortino: {m.get('索提诺比率', 0):.3f}  |  "
              f"Calmar: {m.get('卡玛比率', 0):.3f}")
        print(f"      MaxDD: {m.get('最大回撤 (%)', 0):.2f}%  |  Win: {m.get('胜率 (%)', 0):.1f}%  |  "
              f"PF: {m.get('盈亏比', 0):.2f}")
        print(f"      VaR(95%): {m.get('VaR 95% (%)', 0):.2f}%  |  CVaR: {m.get('CVaR 95% (%)', 0):.2f}%  |  "
              f"Trades: {m.get('交易次数', 0)}")

    best = sorted_results[0]
    worst = sorted_results[-1]
    print(f"\n  -- Summary --")
    print(f"  [BEST]  {best['strategy']}  Sharpe={best['metrics'].get('夏普比率', 0):.3f}  "
          f"Ann={best['metrics'].get('年化收益率 (%)', 0):.1f}%")
    print(f"  [WORST] {worst['strategy']}  Sharpe={worst['metrics'].get('夏普比率', 0):.3f}")
    print("=" * 80)


def _timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


# ═══════════════════════════════════════════════════════════
# 模式: 仅回测 (v0.1)
# ═══════════════════════════════════════════════════════════
def run_backtest_mode(btc_data, stocks, strategies):
    """纯回测模式: 多策略 + 图表 + 配对交易 + 风控"""
    all_reports = {}

    if btc_data is not None and len(btc_data) > 50:
        logger.info("Phase: BTC/USDT multi-strategy backtest")
        btc_results = run_multi_backtest(btc_data, strategies)
        print_report("BTC/USDT", btc_results, title="BTC/USDT Backtest")

        ts = _timestamp()
        plot_equity_curves(btc_results, "BTC/USDT", str(REPORTS_DIR / f"btc_multistrategy_{ts}.png"))
        plot_combined_equity(btc_results, "BTC/USDT", str(REPORTS_DIR / f"btc_best_{ts}.png"))

        best_btc = max(btc_results, key=lambda r: r["metrics"].get("夏普比率", -999))
        best_strat = next(s for s in strategies if s.name == best_btc["strategy"])
        wf = run_walk_forward(btc_data, best_strat)
        logger.info(f"Walk-Forward Sharpe: {wf['metrics'].get('夏普比率', 0):.3f}")

        all_reports["BTC/USDT"] = btc_results

    if len(stocks) >= 2:
        logger.info("Phase: Statistical arbitrage — pairs trading")
        price_matrix = get_price_matrix(stocks)
        pairs = find_cointegrated_pairs(price_matrix)
        if pairs:
            best_pair = pairs[0]
            logger.info(f"Best cointegrated pair: {best_pair[0]}/{best_pair[1]} (p={best_pair[2]:.4f})")
            pair_data = price_matrix[[best_pair[0], best_pair[1]]].dropna()
            pair_strat = SimplePairStrategy(lookback=20)
            signals = pair_strat.generate_signals(pair_data)
            ret1 = pair_data.iloc[:, 0].pct_change().fillna(0)
            pair_returns = signals.shift(1).fillna(0) * ret1
            pair_equity = INITIAL_CAPITAL * (1 + pair_returns).cumprod()
            pair_metrics = compute_all_metrics(pair_returns, pair_equity)
            pair_result = {
                "strategy": f"Pairs: {best_pair[0]}/{best_pair[1]}",
                "metrics": pair_metrics,
                "equity_curve": pair_equity,
                "returns": pair_returns,
                "trades": pd.DataFrame(),
            }
            print_report(f"Pairs: {best_pair[0]}/{best_pair[1]}", [pair_result])

    # Risk
    if btc_data is not None and len(btc_data) > 50:
        logger.info("Phase: Risk analysis")
        returns = btc_data["returns"].dropna()
        var_limits = compute_var_limits(returns)
        logger.info(f"VaR 95%: {var_limits['var_95']*100:.2f}% | "
                    f"VaR 99%: {var_limits['var_99']*100:.2f}% | "
                    f"CVaR 95%: {var_limits['cvar_95']*100:.2f}%")
        if all_reports:
            best = list(all_reports.values())[0][0]
            wr = best["metrics"].get("胜率 (%)", 50) / 100
            avg_win = abs(best["metrics"].get("平均盈利 (%)", 1))
            avg_loss = abs(best["metrics"].get("平均亏损 (%)", 1))
            kelly = kelly_position_size(wr, avg_win, avg_loss)
            logger.info(f"Kelly position: {kelly*100:.1f}%")

    return all_reports


# ═══════════════════════════════════════════════════════════
# 模式: 完整 (v0.2+)
# ═══════════════════════════════════════════════════════════
def run_full_mode(btc_data, strategies, args):
    """完整模式: HMM + Alpha + 仪表盘"""
    # Phase 2: Regime detection
    logger.info("Phase 2: HMM market regime detection")
    print()

    adx_detector = ADXRegimeDetector(adx_threshold=25)
    adx_regime = adx_detector.detect(btc_data)
    adx_counts = adx_regime.value_counts().to_dict()
    logger.info(f"ADX distribution: BEAR={adx_counts.get(0,0)} "
                f"RANGE={adx_counts.get(1,0)} BULL={adx_counts.get(2,0)}")

    hmm_detector = MarketRegimeDetector(n_regimes=3, lookback=60)
    try:
        hmm_states = hmm_detector.fit(btc_data)
        regime_series = pd.Series(hmm_states, index=hmm_detector._build_features(btc_data).index)
        current_regime = int(regime_series.iloc[-1])
        logger.success(f"HMM trained, current: {hmm_detector._regime_labels[current_regime]}")
    except Exception as e:
        logger.warning(f"HMM failed: {e}, falling back to ADX")
        regime_series = adx_regime.dropna()
        current_regime = int(regime_series.iloc[-1])

    regime_labels = {0: "BEAR", 1: "RANGE", 2: "BULL"}
    current_label = regime_labels.get(current_regime, "UNKNOWN")
    logger.info(f"Current regime: {current_label} ({current_regime})")

    # Phase 3: Backtest
    logger.info("Phase 3: Multi-strategy backtest")
    results = run_multi_backtest(btc_data, strategies)
    results.sort(key=lambda r: r["metrics"].get("夏普比率", -999), reverse=True)

    print()
    print("=" * 80)
    print(f"  BTC/USDT Backtest | Regime: {current_label}")
    print("=" * 80)
    for rank, r in enumerate(results, 1):
        m = r["metrics"]
        sharpe = m.get("夏普比率", 0)
        grade = "***" if sharpe >= 2 else "**" if sharpe >= 1 else "*" if sharpe >= 0.5 else "X"
        print(f"  [{rank}] {r['strategy']:<20}  Sharpe:{sharpe:7.3f}  "
              f"Return:{m.get('年化收益率 (%)', 0):7.1f}%  "
              f"MaxDD:{m.get('最大回撤 (%)', 0):7.2f}%  {grade}")

    best = results[0]
    print(f"\n  [BEST] {best['strategy']}: Sharpe={best['metrics'].get('夏普比率', 0):.3f}, "
          f"Ann={best['metrics'].get('年化收益率 (%)', 0):.1f}%, "
          f"Calmar={best['metrics'].get('卡玛比率', 0):.3f}")

    # Phase 4: Alpha allocation
    logger.info("Phase 4: Dynamic Alpha allocation")
    print()
    allocator = DynamicAlphaAllocator(hmm_detector, strategies, results)
    allocator._regime_performance = {}
    for regime_id in [0, 1, 2]:
        allocator._regime_performance[regime_id] = {}
        regime_idx = regime_series[regime_series == regime_id].index
        for r in results:
            name = r["strategy"]
            sr = r["returns"].reindex(regime_idx).dropna()
            if len(sr) < 10:
                allocator._regime_performance[regime_id][name] = 0.0
            else:
                excess = sr - 0.03 / 365
                raw = (excess.mean() / (excess.std() + 1e-8)) * np.sqrt(365)
                allocator._regime_performance[regime_id][name] = float(np.clip(raw, -10, 20))

    print("  Strategy x Regime Sharpe Matrix")
    print(f"  {'Strategy':<20} {'BEAR':>8} {'RANGE':>8} {'BULL':>8}")
    for r in results:
        name = r["strategy"]
        row = f"  {name:<20}"
        for rid in [0, 1, 2]:
            s = allocator._regime_performance[rid].get(name, 0)
            row += f" {s:>7.2f}"
        print(row)

    weights = allocator.allocate(current_regime)
    print(f"\n  Alpha Weights ({current_label}):")
    for name, w in sorted(weights.items(), key=lambda x: x[1], reverse=True):
        bar = "=" * int(w * 50)
        print(f"    {name:<20} {w:5.1%} {bar}")
    print()

    # Phase 5: Risk
    logger.info("Phase 5: Risk analysis")
    returns = btc_data["returns"].dropna()
    var_limits = compute_var_limits(returns)
    wr = best["metrics"].get("胜率 (%)", 50) / 100
    avg_win = abs(best["metrics"].get("平均盈利 (%)", 1))
    avg_loss = abs(best["metrics"].get("平均亏损 (%)", 1))
    kelly = kelly_position_size(wr, avg_win, avg_loss) if avg_loss > 0 else 0.2
    eq = best["equity_curve"]
    peak = eq.expanding().max()
    current_dd = (eq.iloc[-1] - peak.iloc[-1]) / peak.iloc[-1] * 100
    logger.info(f"VaR 95%: {var_limits['var_95']*100:.2f}% | CVaR 95%: {var_limits['cvar_95']*100:.2f}%")
    logger.info(f"Kelly: {kelly*100:.1f}% | Current DD: {current_dd:.2f}%")

    # Phase 5b: GARCH volatility modeling
    garch_info = {}
    vol_cone = None
    try:
        from src.strategies.garch import GARCHEstimator, DynamicVaR, VolatilityWarning
        logger.info("Phase 5b: GARCH volatility modeling")
        garch = GARCHEstimator(p=1, q=1, model_type="GJR-GARCH")
        garch.fit(returns)

        if garch.fitted:
            dyn_var = DynamicVaR(garch)
            garch_var = dyn_var.compute(returns, 0.95, use_garch=True)
            garch_cvar = dyn_var.cvar(returns, 0.95, use_garch=True)
            hl = garch.half_life
            lr_vol = garch.long_run_vol

            # 波动率锥
            vol_cone = garch.forecast_cone(horizon=30)
            garch_forecast = garch.forecast(horizon=5)

            # 波动率预警
            vol_warn = VolatilityWarning(garch).analyze(returns)

            logger.success(f"GJR-GARCH(1,1): half-life={hl:.1f}d, "
                           f"long-run vol={lr_vol*100:.1f}%, "
                           f"current vol={vol_warn['current_vol']:.1f}% "
                           f"(p{vol_warn['vol_percentile']:.0f}) [{vol_warn['level']}]")
            logger.info(f"GARCH-VaR: {garch_var*100:.2f}% | GARCH-CVaR: {garch_cvar*100:.2f}%")

            garch_info = {
                "half_life_days": round(hl, 1) if hl else None,
                "long_run_vol_pct": round(lr_vol * 100, 1) if lr_vol else None,
                "garch_var_95": round(garch_var * 100, 2),
                "garch_cvar_95": round(garch_cvar * 100, 2),
                "vol_warning": vol_warn,
                "forecast_5d": [round(float(v) * 100, 1) for v in garch_forecast[:5]],
            }
    except Exception as e:
        logger.warning(f"GARCH skipped: {e}")

    # Phase 6: Alpaca (optional)
    account = {}
    positions = []
    if args.alpaca:
        logger.info("Phase 6: Alpaca paper trading")
        try:
            from src.execution.alpaca_broker import AlpacaBroker
            broker = AlpacaBroker(paper=True)
            account = broker.get_account_summary()
            positions = broker.get_positions()
            logger.success(f"Alpaca equity: ${account.get('equity', 0):,.2f}")
        except Exception as e:
            logger.warning(f"Alpaca failed: {e}")

    # Phase 7: Dashboard
    update_state(
        regime=current_regime,
        regime_label=current_label,
        strategies=[r["strategy"] for r in results],
        signals={r["strategy"]: float(r["returns"].iloc[-1]) for r in results},
        alpha_weights=weights,
        metrics={
            "total_return": best["metrics"].get("总收益率 (%)", 0),
            "ann_return": best["metrics"].get("年化收益率 (%)", 0),
            "sharpe": best["metrics"].get("夏普比率", 0),
            "sortino": best["metrics"].get("索提诺比率", 0),
            "calmar": best["metrics"].get("卡玛比率", 0),
            "max_dd": best["metrics"].get("最大回撤 (%)", 0),
            "win_rate": best["metrics"].get("胜率 (%)", 0),
            "profit_factor": best["metrics"].get("盈亏比", 0),
            "var_95": best["metrics"].get("VaR 95% (%)", 0),
            "cvar_95": best["metrics"].get("CVaR 95% (%)", 0),
        },
        risk_metrics={
            "var_95": round(var_limits["var_95"] * 100, 2),
            "cvar_95": round(var_limits["cvar_95"] * 100, 2),
            "kelly_position": round(kelly * 100, 1),
            "max_drawdown": best["metrics"].get("最大回撤 (%)", 0),
            "current_drawdown": round(current_dd, 2),
            "suggested_position": f"{kelly*100:.1f}% ({current_label})",
            "garch_var_95": garch_info.get("garch_var_95"),
            "garch_cvar_95": garch_info.get("garch_cvar_95"),
            "vol_warning_level": garch_info.get("vol_warning", {}).get("level", "N/A"),
            "vol_percentile": garch_info.get("vol_warning", {}).get("vol_percentile"),
            "current_vol": garch_info.get("vol_warning", {}).get("current_vol"),
            "half_life": garch_info.get("half_life_days"),
            "long_run_vol": garch_info.get("long_run_vol_pct"),
            "forecast_5d": garch_info.get("forecast_5d", []),
        },
        garch_info=garch_info,
        vol_cone=(
            [[int(i)] + [round(float(vol_cone.loc[i, p]), 2) for p in vol_cone.columns]
             for i in vol_cone.index]
            if vol_cone is not None else []
        ),
        equity=[[str(t), float(v)] for t, v in zip(eq.index, eq.values)][-200:],
        regime_history=[[str(t), int(v)] for t, v in zip(regime_series.index[-500:], regime_series.values[-500:])],
        account=account,
        positions=positions,
    )

    # Save report
    ts = _timestamp()
    report_path = REPORTS_DIR / f"report_{ts}.txt"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(f"DeepSeek Quant Report\n")
        f.write(f"Time: {datetime.now()}\n")
        f.write(f"Regime: {current_label}\n\n")
        f.write("Strategy Ranking:\n")
        for rank, r in enumerate(results, 1):
            m = r["metrics"]
            f.write(f"  {rank}. {r['strategy']}: Sharpe={m.get('夏普比率',0):.3f}, "
                    f"Return={m.get('年化收益率 (%)',0):.1f}%, MaxDD={m.get('最大回撤 (%)',0):.1f}%\n")
        f.write(f"\nAlpha Weights ({current_label}):\n")
        for name, w in sorted(weights.items(), key=lambda x: x[1], reverse=True):
            f.write(f"  {name}: {w:.1%}\n")
    logger.success(f"Report saved: {report_path}")

    return results, weights


# ═══════════════════════════════════════════════════════════
# 模式: 多资产组合优化
# ═══════════════════════════════════════════════════════════
def run_portfolio_mode(btc_data, stocks):
    """多资产组合优化: Risk Parity vs Equal Weight"""
    logger.info("Phase: Multi-asset risk parity portfolio")

    # 拉取更多加密资产
    crypto_assets = {}
    for sym in ["BTC/USDT", "ETH/USDT", "SOL/USDT"]:
        try:
            df = fetch_crypto_ohlcv(sym, timeframe="1d")
            if df is not None and len(df) > 50:
                crypto_assets[sym.replace("/", "-")] = df
                logger.success(f"{sym}: {len(df)} bars")
        except Exception as e:
            logger.warning(f"Skip {sym}: {e}")

    if len(crypto_assets) < 2:
        logger.error("Need at least 2 assets for portfolio")
        return

    # 合并加密 + 股票
    all_assets = dict(crypto_assets)
    for sym, df in stocks.items():
        all_assets[sym] = df

    logger.info(f"Portfolio assets: {list(all_assets.keys())}")

    # 对比
    results = PortfolioComparator.compare(all_assets)

    # 风险预算报告
    rp = RiskParityPortfolio(all_assets)
    budget = rp.risk_budget_report()
    print("\n  Risk Budget Report:")
    print(budget.to_string(index=False))

    # 更新仪表盘
    rp_result = results["risk_parity"]
    update_state(
        alpha_weights=rp_result["weights"],
        metrics={
            "total_return": rp_result["metrics"].get("总收益率 (%)", 0),
            "ann_return": rp_result["metrics"].get("年化收益率 (%)", 0),
            "sharpe": rp_result["metrics"].get("夏普比率", 0),
            "sortino": rp_result["metrics"].get("索提诺比率", 0),
            "calmar": rp_result["metrics"].get("卡玛比率", 0),
            "max_dd": rp_result["metrics"].get("最大回撤 (%)", 0),
            "win_rate": rp_result["metrics"].get("胜率 (%)", 0),
            "profit_factor": rp_result["metrics"].get("盈亏比", 0),
            "var_95": rp_result["metrics"].get("VaR 95% (%)", 0),
            "cvar_95": rp_result["metrics"].get("CVaR 95% (%)", 0),
        },
        regime_label="PORTFOLIO",
        equity=[[str(t), float(v)] for t, v in
                zip(rp_result["equity_curve"].index, rp_result["equity_curve"].values)][-200:],
    )

    return results


# ═══════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════
def main():
    parser = argparse.ArgumentParser(description="DeepSeek Quant")
    parser.add_argument("--mode", choices=["backtest", "full", "portfolio", "live"], default="full",
                        help="Run mode (default: full)")
    parser.add_argument("--alpaca", action="store_true", help="Connect Alpaca paper trading")
    parser.add_argument("--port", type=int, default=8050, help="Dashboard port (default: 8050)")
    parser.add_argument("--no-dashboard", action="store_true", help="Skip dashboard")
    parser.add_argument("--interval", type=int, default=15, help="Live mode update interval in minutes (default: 15)")
    args = parser.parse_args()

    print("""
    +==============================================+
    |  DeepSeek Quant - High-Flyer Gene            |
    |  Multi-Strategy · HMM Regime · Alpha Alloc   |
    |  GARCH Vol · Risk Parity · Live Trading       |
    +==============================================+
    """)

    # ---- Data ----
    logger.info("Phase 1: Fetch market data")
    btc_data = None
    try:
        btc_data = fetch_crypto_ohlcv("BTC/USDT", timeframe="1d")
        logger.success(f"BTC/USDT: {len(btc_data)} bars (Binance)")
    except Exception as e:
        logger.warning(f"CCXT failed: {e}, trying yfinance")
        try:
            btc_data = fetch_stock_ohlcv("BTC-USD", period="2y")
        except Exception:
            logger.error("Cannot fetch BTC data, using synthetic")
            dates = pd.date_range("2023-01-01", periods=500, freq="D")
            np.random.seed(42)
            price = 50000 + np.cumsum(np.random.randn(500) * 800)
            btc_data = pd.DataFrame({
                "open": price * 0.999, "high": price * 1.02,
                "low": price * 0.98, "close": price,
                "volume": np.random.randint(1e9, 5e9, 500, dtype=np.int64),
                "returns": np.diff(price, prepend=price[0]) / price,
                "log_returns": np.log(price / np.roll(price, 1)),
            }, index=dates)

    if btc_data is None or len(btc_data) < 100:
        logger.error("Insufficient data")
        return

    # Stock data
    logger.info("Fetching stock data...")
    stocks = {}
    for sym in STOCK_SYMBOLS[:3]:
        try:
            df = fetch_stock_ohlcv(sym, period="2y")
            if not df.empty:
                stocks[sym] = df
                logger.success(f"{sym}: {len(df)} bars")
        except Exception as e:
            logger.warning(f"{sym} failed: {e}")

    strategies = build_strategies()

    # ---- Dispatch ----
    if args.mode == "backtest":
        run_backtest_mode(btc_data, stocks, strategies)
    elif args.mode == "portfolio":
        run_portfolio_mode(btc_data, stocks)
        if not args.no_dashboard:
            logger.info("Starting dashboard...")
            run_dashboard(host="127.0.0.1", port=args.port, debug=False)
    elif args.mode == "live":
        # Live mode: continuous monitoring + dashboard
        from src.execution.live_runner import LiveRunner, STATE_FILE
        from src.dashboard import STATE as dash_state

        runner = LiveRunner(dash_state, strategies, interval_minutes=args.interval)
        runner.load_state()

        # Quick initial backtest to warm up (AFTER load_state so it takes priority)
        btc_data = fetch_crypto_ohlcv("BTC/USDT", timeframe="1d") if btc_data is None else btc_data
        if btc_data is not None and len(btc_data) > 50:
            logger.info("Warm-up: quick backtest...")
            results = run_multi_backtest(btc_data, strategies)
            if results:
                best = max(results, key=lambda r: r["metrics"].get("夏普比率", -999))
                dash_state["metrics"] = {
                    "total_return": best["metrics"].get("总收益率 (%)", 0),
                    "ann_return": best["metrics"].get("年化收益率 (%)", 0),
                    "sharpe": best["metrics"].get("夏普比率", 0),
                    "sortino": best["metrics"].get("索提诺比率", 0),
                    "calmar": best["metrics"].get("卡玛比率", 0),
                    "max_dd": best["metrics"].get("最大回撤 (%)", 0),
                    "win_rate": best["metrics"].get("胜率 (%)", 0),
                    "profit_factor": best["metrics"].get("盈亏比", 0),
                    "var_95": best["metrics"].get("VaR 95% (%)", 0),
                    "cvar_95": best["metrics"].get("CVaR 95% (%)", 0),
                }
                eq = best["equity_curve"]
                tail = min(200, len(eq))
                dash_state["equity"] = [[str(t), float(v)] for t, v in zip(eq.index[-tail:], eq.values[-tail:])]
                # ADX regime for initial regime_history
                try:
                    from src.strategies.regime import ADXRegimeDetector
                    adx = ADXRegimeDetector(adx_threshold=25)
                    reg_series = adx.detect(btc_data)
                    if reg_series is not None and len(reg_series) > 50:
                        recent = reg_series.iloc[-200:]
                        dash_state["regime_history"] = [[str(t), int(v)] for t, v in zip(recent.index, recent.values)]
                        current_r = int(recent.iloc[-1])
                        dash_state["regime"] = current_r
                        dash_state["regime_label"] = {0: "BEAR", 1: "RANGE", 2: "BULL"}.get(current_r, "RANGE")
                except Exception:
                    pass

        runner = LiveRunner(dash_state, strategies, interval_minutes=args.interval)
        runner.load_state()

        # Start live loop in background thread
        import threading
        live_thread = threading.Thread(target=runner.start, daemon=True, name="live-runner")
        live_thread.start()
        logger.success(f"Live mode active — {args.interval}min interval")

        if not args.no_dashboard:
            logger.info("Starting dashboard...")
            run_dashboard(host="127.0.0.1", port=args.port, debug=False)
    else:
        # Full mode (default)
        results, weights = run_full_mode(btc_data, strategies, args)

        if not args.no_dashboard:
            logger.info("Starting dashboard...")
            run_dashboard(host="127.0.0.1", port=args.port, debug=False)

    print(f"\n  Reports: {REPORTS_DIR}")
    print("=" * 80)


if __name__ == "__main__":
    main()
