# AGENTS.md — DeepSeek Quant

Quantitative trading research platform. Multi-strategy backtesting, HMM market regime
detection, dynamic alpha allocation, risk management, live Web dashboard.

- **Stack**: Python 3.13, ccxt, yfinance, vectorbt, hmmlearn, arch, cvxpy, Flask, Plotly, alpaca-py
- **Env**: `venv/` — never install globally; add deps to both `pyproject.toml` + `requirements.txt`

## Commands

```bash
# Install
./venv/Scripts/python.exe -m pip install -r requirements.txt   # Windows
pip install -e .                                                 # or via pyproject.toml

# Run
PYTHONIOENCODING=utf-8 ./venv/Scripts/python.exe main.py                # full mode (Windows)
PYTHONIOENCODING=utf-8 ./venv/Scripts/python.exe main.py --mode backtest # backtest-only
PYTHONIOENCODING=utf-8 ./venv/Scripts/python.exe main.py --mode portfolio # risk parity
PYTHONIOENCODING=utf-8 ./venv/Scripts/python.exe main.py --mode live     # continuous loop
PYTHONIOENCODING=utf-8 ./venv/Scripts/python.exe main.py --no-dashboard  # skip dashboard
PYTHONIOENCODING=utf-8 ./venv/Scripts/python.exe main.py --alpaca        # + Alpaca paper trading
PYTHONIOENCODING=utf-8 ./venv/Scripts/python.exe main.py --live --interval 5  # 5-min updates

# Test
PYTHONIOENCODING=utf-8 ./venv/Scripts/python.exe -m pytest tests/ -q     # 66 tests

# Lint (ruff configured in pyproject.toml, install first: pip install ruff)
./venv/Scripts/python.exe -m ruff check src/
```

On Windows `PYTHONIOENCODING=utf-8` is **required** for console output (Chinese chars in reports).
On Unix use `./venv/bin/python` instead of `./venv/Scripts/python.exe`.

Alpaca needs env vars: `ALPACA_API_KEY` / `ALPACA_SECRET_KEY`.

## Architecture

| Module | File | Role |
|--------|------|------|
| Entry | `main.py` | CLI parser (`--mode backtest|full`), dispatches to `run_backtest_mode` / `run_full_mode` |
| Config | `src/config.py` | Dataclasses (`MomentumConfig`, …) + constants (`INITIAL_CAPITAL`, `MAX_DRAWDOWN_LIMIT`, …) |
| Data | `src/data/fetcher.py` | CCXT (Binance/OKX) for crypto, yfinance for stocks; Parquet caching |
| Strategies | `src/strategies/` | `base.py` (ABC), `momentum.py`, `mean_reversion.py`, `grid.py`, `arbitrage.py`, `regime.py` (HMM+ADX), `alpha_allocator.py`, `garch.py` (GJR-GARCH+vol cone+dynamic VaR), `risk_parity.py` (ERC+EWMA) |
| Backtest | `src/backtest/` | `engine.py` (vectorized, walk-forward), `metrics.py` (Sharpe/Sortino/Calmar/VaR/CVaR) |
| Execution | `src/execution/` | `risk.py` (Kelly/VaR), `simulator.py` (paper trader), `alpaca_broker.py`, `live_runner.py` (scheduled tick loop) |
| Dashboard | `src/dashboard.py` | Flask app (/, /api/state, /api/health), Plotly.js charts, vol cone |
| Tests | `tests/` | 66 pytest cases: helpers, strategies, backtest, regime, GARCH, risk parity |

## Conventions

- **Absolute imports**: `from src.config import INITIAL_CAPITAL` (never relative `from .config`)
- **Type hints** on function signatures; brief docstrings for public functions
- **loguru** for logging (`logger.success` for milestones, `logger.warning` for fallbacks)
- **Vectorized over iterative** — prefer `.rolling().mean()` over Python loops
- **Config in `src/config.py`** — no magic numbers inline
- **matplotlib `Agg` backend** — set at top of `main.py` for headless chart generation
- **Line length** ~110 (configured in `pyproject.toml` `[tool.ruff]`)

### High-Flyer Gene (architecture principles)
1. **Risk first** — every strategy goes through drawdown/VaR/CVaR/Kelly checks
2. **No look-ahead bias** — use `shift(1)` for signal-to-return alignment
3. **Anti-overfit** — Walk-Forward Analysis mandatory for top strategies
4. **Caching** — Parquet (`load_dataframe`/`save_dataframe`); cache invalidation by manual delete
5. **Sensible defaults** — system must work with zero configuration

## Notes
