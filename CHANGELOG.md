# Changelog

All notable changes to DeepSeek Quant will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.3.0] — 2026-06-12

### Added
- **GARCH Volatility Modeling** — GJR-GARCH(1,1) with EGARCH fallback; volatility cone (term structure); dynamic VaR/CVaR; volatility warning system (CRITICAL/HIGH/NORMAL/LOW)
- **Risk Parity Portfolio** — Equal Risk Contribution (ERC) with EWMA covariance estimation; minimum variance and maximum diversification variants; 6-asset comparison (BTC/ETH/SOL/SPY/QQQ/AAPL)
- **Live Runner** — scheduled tick loop (configurable interval) for continuous monitoring; incremental data fetch → regime detection → signal generation → GARCH update → dashboard state push; signal history persistence to Parquet
- **Health Check** — `/api/health` endpoint with regime, volatility warning, memory/CPU metrics
- **Dashboard: Volatility Panel** — volatility warning badge; GARCH metrics (half-life, long-run vol, 5-day forecast); volatility cone chart with P5-P95 bands
- **Test Suite** — 66 pytest cases across 6 modules (helpers, strategies, backtest, regime, GARCH, risk parity)

### Changed
- `--mode portfolio` and `--mode live` added to CLI
- `--interval` flag for live mode update frequency
- Dashboard state persists to `data/live_state.json` and auto-restores on restart
- `requirements.txt` updated with `arch`, `cvxpy`, `seaborn`, `psutil`, `schedule`

### Fixed
- `sharpe_ratio`: floating-point precision guard on zero-volatility check
- `calmar_ratio`: handle empty index edge case
- `MultiStrategy`: handle empty strategy list (ZeroDivisionError)
- Timezone mismatch in portfolio returns (tz-naive vs tz-aware DatetimeIndex)

## [0.2.0] — 2026-06-11

### Added
- **HMM Market Regime Detection** — Gaussian HMM (3-state) classifies market as BEAR / RANGE / BULL using 10 multi-scale features
- **ADX Regime Detector** — lightweight trend/range classifier as fallback
- **Dynamic Alpha Allocator** — softmax-weighted strategy allocation per market regime; Kelly-adjusted position sizing
- **Web Dashboard** — Flask + Plotly dark-theme real-time monitor (regime badge, equity curve, strategy weights, VaR panel), auto-refresh 30s
- **Alpaca Broker Integration** — `alpaca-py` wrapper for paper trading: historical data, account summary, order placement, position tracking
- `pyproject.toml` — standardized Python package metadata with `[project]` table
- `AGENTS.md` — AI agent instructions and project conventions
- `README.md` — quickstart guide

### Changed
- **Unified entry point** — single `main.py` with `--mode backtest|full` flag replaces `main.py` + `main_v2.py`
- Report naming uses timestamp suffix (`report_YYYYMMDD_HHMMSS.txt`) instead of version-numbered files
- `requirements.txt` updated to include `hmmlearn`, `alpaca-py`, `flask`, `plotly`, `pyarrow`

### Fixed
- Sharpe ratio clipping to prevent extreme values from sparse regime data
- `volatility_filter` attribute missing in `MomentumConfig`
- Unicode / encoding fixes for Windows console output
- `dtype=np.int64` for synthetic volume data to prevent int32 overflow

## [0.1.0] — 2026-06-11

### Added
- **Multi-strategy engine** — 7 strategies: Dual Momentum, MACD, MA Cross, Bollinger Bands, RSI, BB+RSI Combo, Grid Trading
- **Vectorized backtest engine** — commission, slippage, stop-loss, walk-forward analysis
- **Performance metrics** — Sharpe, Sortino, Calmar ratio, Max Drawdown, VaR, CVaR, Kelly criterion
- **Market data** — CCXT (Binance/OKX) for crypto, yfinance for stocks, with Parquet caching
- **Statistical arbitrage** — cointegration test, pairs trading, rolling OLS hedge ratio
- **Risk control** — Kelly position sizing, drawdown limits, stop-loss/take-profit checks
- **Paper trading simulator** — signal execution with slippage and commission modeling
- **Report generation** — terminal dashboard + PNG equity/drawdown charts + text reports
