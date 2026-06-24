"""
统一数据获取层
- Crypto: ccxt (Binance/OKX)
- Stock: yfinance
幻方基因：数据质量第一，前视偏差检测，存活偏差意识
"""
import ccxt
import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from loguru import logger
from src.config import (
    CRYPTO_SYMBOLS, STOCK_SYMBOLS,
    CRYPTO_LOOKBACK_DAYS, DATA_DIR
)
from src.utils.helpers import save_dataframe, load_dataframe

# 优先用 Binance，备选 OKX
EXCHANGES = ["binance", "okx"]


def _get_exchange():
    for name in EXCHANGES:
        try:
            ex = getattr(ccxt, name)({"enableRateLimit": True})
            ex.load_markets()
            logger.info(f"交易所连接成功: {name}")
            return ex, name
        except Exception as e:
            logger.warning(f"{name} 连接失败: {e}")
    raise RuntimeError("无法连接任何交易所")


def fetch_crypto_ohlcv(symbol: str, timeframe: str = "1d",
                       limit: int = 2000) -> pd.DataFrame:
    """获取加密货币 OHLCV 数据，支持自动缓存"""
    cache_name = f"crypto_{symbol.replace('/', '_')}_{timeframe}"
    cached = load_dataframe(cache_name)
    if cached is not None:
        logger.info(f"从缓存加载 {symbol} {timeframe}")
        return cached

    exchange, name = _get_exchange()
    since = exchange.parse8601(
        (datetime.now() - timedelta(days=CRYPTO_LOOKBACK_DAYS)).isoformat()
    )

    all_candles = []
    while True:
        candles = exchange.fetch_ohlcv(symbol, timeframe, since=since, limit=1000)
        if not candles:
            break
        all_candles.extend(candles)
        since = candles[-1][0] + 1
        if len(candles) < 1000:
            break

    df = pd.DataFrame(all_candles, columns=["timestamp", "open", "high", "low", "close", "volume"])
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
    df.set_index("timestamp", inplace=True)
    df.sort_index(inplace=True)

    # 基础特征工程
    df["returns"] = df["close"].pct_change()
    df["log_returns"] = np.log(df["close"] / df["close"].shift(1))
    df["volatility"] = df["returns"].rolling(20).std()
    df["volume_ma"] = df["volume"].rolling(20).mean()
    df["vwap"] = (df["close"] * df["volume"]).rolling(20).sum() / df["volume"].rolling(20).sum()

    save_dataframe(df, cache_name)
    logger.info(f"获取 {symbol} {timeframe}: {len(df)} 条K线")
    return df


def fetch_stock_ohlcv(symbol: str, period: str = "2y",
                      interval: str = "1d") -> pd.DataFrame:
    """获取股票数据"""
    cache_name = f"stock_{symbol}_{interval}"
    cached = load_dataframe(cache_name)
    if cached is not None:
        logger.info(f"从缓存加载 {symbol}")
        return cached

    ticker = yf.Ticker(symbol)
    df = ticker.history(period=period, interval=interval)
    if df.empty:
        logger.error(f"无法获取 {symbol} 数据")
        return df

    df.index = pd.to_datetime(df.index)
    # 统一列名
    df.columns = df.columns.str.lower()
    df["returns"] = df["close"].pct_change()
    df["log_returns"] = np.log(df["close"] / df["close"].shift(1))
    df["volatility"] = df["returns"].rolling(20).std()
    df["volume_ma"] = df["volume"].rolling(20).mean()

    save_dataframe(df, cache_name)
    logger.info(f"获取 {symbol}: {len(df)} 条")
    return df


def fetch_all_crypto(timeframe: str = "1d") -> dict[str, pd.DataFrame]:
    """批量获取所有加密数据"""
    result = {}
    for sym in CRYPTO_SYMBOLS:
        try:
            result[sym] = fetch_crypto_ohlcv(sym, timeframe)
        except Exception as e:
            logger.error(f"获取 {sym} 失败: {e}")
    return result


def fetch_all_stocks() -> dict[str, pd.DataFrame]:
    """批量获取所有股票数据"""
    result = {}
    for sym in STOCK_SYMBOLS:
        try:
            result[sym] = fetch_stock_ohlcv(sym)
        except Exception as e:
            logger.error(f"获取 {sym} 失败: {e}")
    return result


def get_price_matrix(crypto_data: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """从多个资产构建价格矩阵（对齐时间戳）"""
    closes = {}
    for sym, df in crypto_data.items():
        closes[sym] = df["close"]
    matrix = pd.DataFrame(closes)
    matrix.dropna(inplace=True)
    return matrix


def train_test_split(df: pd.DataFrame, test_pct: float = 0.25) -> tuple:
    """时序分割（避免前视偏差）"""
    split_idx = int(len(df) * (1 - test_pct))
    return df.iloc[:split_idx], df.iloc[split_idx:]
