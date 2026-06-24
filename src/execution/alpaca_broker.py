"""
Alpaca Markets 接入层
- 美股实时/历史数据
- 纸交易账户管理
- 订单执行

API Key 从环境变量读取：
  ALPACA_API_KEY / ALPACA_SECRET_KEY
  或 .env 文件
"""
import os
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from loguru import logger

try:
    from alpaca.data.historical import StockHistoricalDataClient
    from alpaca.data.requests import StockBarsRequest
    from alpaca.data.timeframe import TimeFrame
    from alpaca.trading.client import TradingClient
    from alpaca.trading.requests import MarketOrderRequest
    from alpaca.trading.enums import OrderSide, TimeInForce
    ALPACA_AVAILABLE = True
except ImportError:
    ALPACA_AVAILABLE = False
    logger.warning("alpaca-py 未安装，Alpaca 功能不可用")


class AlpacaBroker:
    """Alpaca 券商接口"""

    def __init__(self, api_key: str | None = None,
                 secret_key: str | None = None,
                 paper: bool = True):
        if not ALPACA_AVAILABLE:
            raise ImportError("请先安装 alpaca-py: pip install alpaca-py")

        self.api_key = api_key or os.getenv("ALPACA_API_KEY")
        self.secret_key = secret_key or os.getenv("ALPACA_SECRET_KEY")
        self.paper = paper

        if not self.api_key or not self.secret_key:
            raise ValueError("请设置 ALPACA_API_KEY 和 ALPACA_SECRET_KEY 环境变量")

        self.data_client = StockHistoricalDataClient(self.api_key, self.secret_key)
        self.trading_client = TradingClient(
            self.api_key, self.secret_key, paper=paper
        )

        try:
            self.account = self.trading_client.get_account()
            logger.info(f"Alpaca 连接成功 (纸交易={paper}) | "
                        f"账户状态: {self.account.status} | "
                        f"权益: ${float(self.account.equity):,.2f}")
        except Exception as e:
            logger.error(f"Alpaca 连接失败: {e}")
            self.account = None

    def get_bars(self, symbols: list[str],
                 start: str | None = None,
                 end: str | None = None,
                 days: int = 365,
                 timeframe: str = "1Day") -> pd.DataFrame:
        """获取股票K线数据"""
        if start is None:
            start = (datetime.now() - timedelta(days=days)).strftime("%Y-%m-%d")
        if end is None:
            end = datetime.now().strftime("%Y-%m-%d")

        tf_map = {"1Day": TimeFrame.Day, "1Hour": TimeFrame.Hour}
        tf = tf_map.get(timeframe, TimeFrame.Day)

        request = StockBarsRequest(
            symbol_or_symbols=symbols,
            timeframe=tf,
            start=start,
            end=end,
        )

        bars = self.data_client.get_stock_bars(request)

        # 转为 DataFrame
        records = []
        for symbol in symbols:
            try:
                symbol_bars = bars[symbol]
                for bar in symbol_bars:
                    records.append({
                        "timestamp": bar.timestamp,
                        "symbol": symbol,
                        "open": bar.open,
                        "high": bar.high,
                        "low": bar.low,
                        "close": bar.close,
                        "volume": bar.volume,
                    })
            except KeyError:
                pass

        return pd.DataFrame(records)

    def get_single_asset_df(self, symbol: str, days: int = 365) -> pd.DataFrame:
        """获取单个资产的标准 OHLCV DataFrame"""
        df = self.get_bars([symbol], days=days)
        if df.empty:
            return df
        df = df[df["symbol"] == symbol].copy()
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        df.set_index("timestamp", inplace=True)
        df.sort_index(inplace=True)
        df.drop(columns=["symbol"], inplace=True)
        df["returns"] = df["close"].pct_change()
        return df

    def get_account_summary(self) -> dict:
        """获取账户摘要"""
        if not self.account:
            return {}
        a = self.account
        return {
            "status": a.status,
            "equity": float(a.equity),
            "cash": float(a.cash),
            "buying_power": float(a.buying_power),
            "portfolio_value": float(a.portfolio_value),
            "day_pnl": float(a.equity) - float(a.last_equity),
            "day_pnl_pct": (float(a.equity) / float(a.last_equity) - 1) * 100
            if float(a.last_equity) > 0 else 0,
        }

    def place_order(self, symbol: str, side: str, qty: float,
                    order_type: str = "market") -> dict | None:
        """下单"""
        try:
            order_side = OrderSide.BUY if side.upper() == "BUY" else OrderSide.SELL
            order = MarketOrderRequest(
                symbol=symbol,
                qty=qty,
                side=order_side,
                time_in_force=TimeInForce.DAY,
            )
            result = self.trading_client.submit_order(order)
            logger.info(f"订单已提交: {side} {qty} {symbol} @ market")
            return {"id": str(result.id), "status": str(result.status)}
        except Exception as e:
            logger.error(f"下单失败: {e}")
            return None

    def get_positions(self) -> list[dict]:
        """获取当前持仓"""
        try:
            positions = self.trading_client.get_all_positions()
            return [{
                "symbol": p.symbol,
                "qty": float(p.qty),
                "market_value": float(p.market_value),
                "avg_entry": float(p.avg_entry_price),
                "current_price": float(p.current_price),
                "pnl_pct": float(p.unrealized_pl_pc) * 100,
            } for p in positions]
        except Exception as e:
            logger.error(f"获取持仓失败: {e}")
            return []
