# DeepSeek Quant — Quantitative Trading Research Platform

> **High-Flyer Gene**: Multi-strategy backtesting · HMM regime detection · Dynamic alpha allocation · Web dashboard

## Quick Start

```bash
# 1. Create virtual environment and install dependencies
python -m venv venv
./venv/Scripts/python.exe -m pip install -e .          # from pyproject.toml
# OR
./venv/Scripts/python.exe -m pip install -r requirements.txt

# 2. Run (fetches live data, runs backtest, starts dashboard)
./venv/Scripts/python.exe main.py

# 3. Open dashboard
# http://127.0.0.1:8050
```

**One-click**: Double-click `run.bat` (Windows) or `./run.sh` (Linux/macOS).

## Features

### Strategy Engine
| Strategy | Type | Description |
|----------|------|-------------|
| Dual Momentum | Trend | Absolute (200MA) + Relative (20/50MA) filter |
| MACD | Trend | 12/26/9 EMA crossover with signal line |
| MA Cross 20/50 | Trend | Classic dual moving average crossover |
| Bollinger Bands | Mean Reversion | 20-period, 2σ bands; buy at lower, sell at upper |
| RSI | Mean Reversion | 14-period; oversold (<30) buy, overbought (>70) sell |
| BB + RSI Combo | Mean Reversion | Double confirmation to filter false signals |
| Grid Trading | Range | Equidistant buy/sell levels within price channel |

### Market Regime Detection
- **HMM** (3-state Gaussian) — BEAR / RANGE / BULL classification with 10 features
- **ADX** — lightweight trend/range detector as fallback

### Dynamic Alpha Allocation
- Strategy × Regime Sharpe matrix
- Softmax-weighted allocation per market state
- Kelly criterion position sizing

### Risk Management
- VaR (95%, 99%) / CVaR
- Max drawdown hard stop (25%)
- Single-trade stop-loss (5%)
- Kelly fraction position sizing (50%)
- No leverage (spot-only)

### Data Sources
- **Crypto**: Binance/OKX via CCXT (BTC, ETH, SOL, BNB, DOGE)
- **Stocks**: Yahoo Finance (SPY, QQQ, AAPL, NVDA, TSLA)
- **Broker**: Alpaca Markets (paper trading, optional)

## Usage

```bash
# Available modes
python main.py                      # Full mode (default)
python main.py --mode backtest      # Backtest only (charts + pairs + risk)
python main.py --mode full          # Full (HMM + Alpha + dashboard)

# Options
python main.py --alpaca             # Connect Alpaca paper trading
python main.py --no-dashboard       # Skip web dashboard
python main.py --port 8080          # Custom dashboard port
```

## Performance (BTC/USDT, 730 days)

| Strategy | Total Return | Ann. Return | Sharpe | Max DD |
|----------|:-----------:|:-----------:|:------:|:------:|
| Bollinger Bands | 150.5% | 58.3% | 2.38 | -4.87% |
| MA Cross 20/50 | 128.7% | 51.2% | 2.31 | -4.84% |
| MACD | 79.7% | 34.0% | 1.83 | -4.09% |
| BB+RSI Combo | 53.7% | 24.0% | 1.36 | -4.07% |
| Dual Momentum | 43.0% | 19.6% | 1.31 | -4.84% |

*Walk-Forward Sharpe: 2.29 — confirms no overfitting*

## Project Structure

```
src/
├── config.py            # Config dataclasses + constants
├── dashboard.py         # Flask + Plotly web dashboard
├── data/fetcher.py      # CCXT + yfinance data layer
├── strategies/          # 7 strategies + HMM regime + alpha allocator
├── backtest/            # Vectorized engine + performance metrics
├── execution/           # Risk controls + paper trader + Alpaca broker
└── utils/helpers.py     # Math utilities (Sharpe, VaR, Kelly, etc.)
```

## License

MIT
