"""Yahoo Finance-backed snapshots for NSE/BSE tickers (yfinance)."""

from __future__ import annotations

import logging
from typing import Any, Optional

logger = logging.getLogger(__name__)

try:
    import pandas as pd
except ImportError:  # pragma: no cover
    pd = None  # type: ignore


def yahoo_symbol(symbol: str, exchange: str = "NSE") -> str:
    s = symbol.strip().upper()
    if s.endswith(".NS") or s.endswith(".BO"):
        return s
    ex = exchange.strip().upper()
    if ex == "BSE":
        return f"{s}.BO"
    return f"{s}.NS"


def _rsi(close: "pd.Series", period: int = 14) -> float:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta.clip(upper=0.0))
    avg_g = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_l = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    rs = avg_g / avg_l.replace(0, 1e-12)
    rsi = 100 - (100 / (1 + rs))
    return float(rsi.iloc[-1])


def _safe_float(x: Any) -> Optional[float]:
    try:
        if x is None:
            return None
        v = float(x)
        if v != v:  # NaN
            return None
        return v
    except (TypeError, ValueError):
        return None


def fetch_price_snapshot(symbol: str, exchange: str = "NSE") -> Optional[dict[str, Any]]:
    if pd is None:
        return None
    try:
        import yfinance as yf
    except ImportError:
        return None

    ysym = yahoo_symbol(symbol, exchange)
    try:
        t = yf.Ticker(ysym)
        hist = t.history(period="5d", interval="1d", auto_adjust=True)
        if hist is None or hist.empty:
            hist = t.history(period="1mo", interval="1d", auto_adjust=True)
        if hist is None or hist.empty:
            return None
        last = float(hist["Close"].iloc[-1])
        row = hist.iloc[-1]
        return {
            "symbol": symbol.upper(),
            "yahoo_symbol": ysym,
            "last": round(last, 2),
            "open": round(float(row["Open"]), 2),
            "high": round(float(row["High"]), 2),
            "low": round(float(row["Low"]), 2),
            "volume": int(row["Volume"]) if pd.notna(row["Volume"]) else 0,
            "source": "yfinance",
            "currency": getattr(t, "fast_info", None) and getattr(t.fast_info, "currency", None) or "INR",
        }
    except Exception as exc:  # pragma: no cover
        logger.warning("yfinance price failed for %s: %s", ysym, exc)
        return None


def fetch_financials_snapshot(symbol: str, exchange: str = "NSE") -> Optional[dict[str, Any]]:
    try:
        import yfinance as yf
    except ImportError:
        return None

    ysym = yahoo_symbol(symbol, exchange)
    try:
        t = yf.Ticker(ysym)
        info = t.info or {}
        rev_g = _safe_float(info.get("revenueGrowth"))
        op_m = _safe_float(info.get("operatingMargins"))
        if op_m is None:
            op_m = _safe_float(info.get("profitMargins"))
        de = _safe_float(info.get("debtToEquity"))
        out = {
            "symbol": symbol.upper(),
            "yahoo_symbol": ysym,
            "revenue_yoy_growth": rev_g if rev_g is not None else 0.0,
            "operating_margin": op_m if op_m is not None else 0.0,
            "debt_to_equity": de if de is not None else 0.0,
            "trailing_pe": _safe_float(info.get("trailingPE")),
            "market_cap": info.get("marketCap"),
            "short_name": info.get("shortName") or info.get("longName"),
            "source": "yfinance",
        }
        return out
    except Exception as exc:  # pragma: no cover
        logger.warning("yfinance fundamentals failed for %s: %s", ysym, exc)
        return None


def fetch_news_snapshot(symbol: str, exchange: str = "NSE") -> Optional[dict[str, Any]]:
    try:
        import yfinance as yf
    except ImportError:
        return None

    ysym = yahoo_symbol(symbol, exchange)
    try:
        t = yf.Ticker(ysym)
        raw = getattr(t, "news", None) or []
        headlines: list[str] = []
        for item in raw[:8]:
            title = (item.get("title") or "").strip()
            if title:
                headlines.append(title)
        if not headlines:
            return {
                "symbol": symbol.upper(),
                "yahoo_symbol": ysym,
                "sentiment_score": 0.0,
                "headlines": [],
                "source": "yfinance",
            }
        return {
            "symbol": symbol.upper(),
            "yahoo_symbol": ysym,
            "sentiment_score": 0.0,
            "headlines": headlines,
            "source": "yfinance",
        }
    except Exception as exc:  # pragma: no cover
        logger.warning("yfinance news failed for %s: %s", ysym, exc)
        return None


def fetch_technical_snapshot(symbol: str, exchange: str = "NSE") -> Optional[dict[str, Any]]:
    if pd is None:
        return None
    try:
        import yfinance as yf
    except ImportError:
        return None

    ysym = yahoo_symbol(symbol, exchange)
    try:
        t = yf.Ticker(ysym)
        hist = t.history(period="6mo", interval="1d", auto_adjust=True)
        if hist is None or hist.empty or len(hist) < 30:
            return None
        close = hist["Close"].astype(float)
        rsi = round(_rsi(close, 14), 1)
        sma20 = float(close.rolling(min(20, len(close))).mean().iloc[-1])
        w50 = min(50, len(close))
        sma50 = float(close.rolling(w50).mean().iloc[-1])
        last = float(close.iloc[-1])
        if last >= sma20 >= sma50 * 0.995:
            trend = "bullish"
        elif last <= sma20 <= sma50 * 1.005:
            trend = "bearish"
        else:
            trend = "neutral"

        recent = close.iloc[-20:]
        support = round(float(recent.min()), 2)
        resistance = round(float(recent.max()), 2)

        return {
            "symbol": symbol.upper(),
            "yahoo_symbol": ysym,
            "rsi": rsi,
            "trend": trend,
            "support": support,
            "resistance": resistance,
            "put_call_ratio": None,
            "sma20": round(sma20, 2),
            "sma50": round(sma50, 2),
            "source": "yfinance",
        }
    except Exception as exc:  # pragma: no cover
        logger.warning("yfinance technicals failed for %s: %s", ysym, exc)
        return None
