"""MCP-style tool layer: agents call these functions instead of raw HTTP clients."""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from typing import Any, Optional

from trading_agent.config import settings
from trading_agent.data.yahoo import (
    fetch_financials_snapshot,
    fetch_news_snapshot,
    fetch_price_snapshot,
    fetch_technical_snapshot,
)


def _stable_float(seed: str, lo: float = 0.0, hi: float = 1.0) -> float:
    h = hashlib.sha256(seed.encode()).digest()
    x = int.from_bytes(h[:8], "big") / float(2**64)
    return lo + (hi - lo) * x


@dataclass
class MCPToolRegistry:
    """In-process registry mirroring MCP tool contracts. Swap for remote MCP later."""

    _cache: dict[str, tuple[float, Any]] = field(default_factory=dict)

    def _cache_ttl(self) -> float:
        return max(0.0, float(settings.tool_cache_ttl_sec))

    def clear_cache(self) -> None:
        self._cache.clear()

    def _get_cached(self, key: str) -> Optional[Any]:
        if self._cache_ttl() <= 0:
            return None
        hit = self._cache.get(key)
        if not hit:
            return None
        exp, val = hit
        if time.time() > exp:
            del self._cache[key]
            return None
        return val

    def _set_cached(self, key: str, val: Any) -> None:
        ttl = self._cache_ttl()
        if ttl <= 0:
            return
        self._cache[key] = (time.time() + ttl, val)

    def _exchange(self) -> str:
        return settings.default_exchange or "NSE"

    def get_news(self, symbol: str) -> dict[str, Any]:
        key = f"news:{symbol.upper()}"
        cached = self._get_cached(key)
        if cached is not None:
            return cached
        if settings.live_market_data:
            live = fetch_news_snapshot(symbol, self._exchange())
            if live and (live.get("headlines") or live.get("source") == "yfinance"):
                self._set_cached(key, live)
                return live
        sentiment = _stable_float(f"{symbol}:sentiment", -1, 1)
        headlines = [
            f"{symbol} revenue commentary: inline with estimates",
            f"Sector flows mixed; {symbol} liquidity normal",
        ]
        out = {"symbol": symbol.upper(), "sentiment_score": round(sentiment, 3), "headlines": headlines}
        self._set_cached(key, out)
        return out

    def get_financials(self, symbol: str) -> dict[str, Any]:
        key = f"fin:{symbol.upper()}"
        cached = self._get_cached(key)
        if cached is not None:
            return cached
        if settings.live_market_data:
            live = fetch_financials_snapshot(symbol, self._exchange())
            if live:
                self._set_cached(key, live)
                return live
        growth = _stable_float(f"{symbol}:growth", -0.05, 0.25)
        margin = _stable_float(f"{symbol}:margin", 0.08, 0.28)
        out = {
            "symbol": symbol.upper(),
            "revenue_yoy_growth": round(growth, 4),
            "operating_margin": round(margin, 4),
            "debt_to_equity": round(_stable_float(f"{symbol}:de", 0.2, 1.4), 3),
            "source": "mock_provider",
        }
        self._set_cached(key, out)
        return out

    def get_price_data(self, symbol: str) -> dict[str, Any]:
        key = f"ohlc:{symbol.upper()}"
        cached = self._get_cached(key)
        if cached is not None:
            return cached
        if settings.live_market_data:
            live = fetch_price_snapshot(symbol, self._exchange())
            if live:
                self._set_cached(key, live)
                return live
        base = 1000 + 500 * _stable_float(f"{symbol}:px", 0, 1)
        last = round(base, 2)
        out = {
            "symbol": symbol.upper(),
            "last": last,
            "open": round(last * 0.995, 2),
            "high": round(last * 1.02, 2),
            "low": round(last * 0.98, 2),
            "volume": int(1_000_000 * _stable_float(f"{symbol}:vol", 0.5, 2.0)),
        }
        self._set_cached(key, out)
        return out

    def get_technical_indicators(self, symbol: str) -> dict[str, Any]:
        key = f"ti:{symbol.upper()}"
        cached = self._get_cached(key)
        if cached is not None:
            return cached
        if settings.live_market_data:
            live = fetch_technical_snapshot(symbol, self._exchange())
            if live:
                if live.get("put_call_ratio") is None:
                    live = dict(live)
                    live["put_call_ratio"] = round(
                        0.7 + 0.5 * _stable_float(f"{symbol}:pcr", 0, 1), 3
                    )
                self._set_cached(key, live)
                return live
        rsi = round(30 + 40 * _stable_float(f"{symbol}:rsi", 0, 1), 1)
        trend = "bullish" if rsi >= 45 else "bearish"
        px = self.get_price_data(symbol)["last"]
        support = round(float(px) * 0.97, 2)
        resistance = round(float(px) * 1.04, 2)
        pcr = round(0.7 + 0.5 * _stable_float(f"{symbol}:pcr", 0, 1), 3)
        out = {
            "symbol": symbol.upper(),
            "rsi": rsi,
            "trend": trend,
            "support": support,
            "resistance": resistance,
            "put_call_ratio": pcr,
        }
        self._set_cached(key, out)
        return out

    def get_fii_dii_data(self) -> dict[str, Any]:
        key = "fii_dii"
        cached = self._get_cached(key)
        if cached is not None:
            return cached
        out = {
            "as_of": "mock_session_close",
            "fii_net_cr": round(200 * _stable_float("fii", -1, 1), 1),
            "dii_net_cr": round(150 * _stable_float("dii", -1, 1), 1),
            "source": "mock",
        }
        self._set_cached(key, out)
        return out

    def tool_schemas(self) -> list[dict[str, Any]]:
        """JSON-schema style descriptions for documentation / MCP server parity."""
        return [
            {
                "name": "get_news",
                "description": "News and coarse sentiment for a symbol.",
                "input_schema": {"type": "object", "properties": {"symbol": {"type": "string"}}},
            },
            {
                "name": "get_financials",
                "description": "Key fundamental ratios and growth.",
                "input_schema": {"type": "object", "properties": {"symbol": {"type": "string"}}},
            },
            {
                "name": "get_price_data",
                "description": "Latest OHLCV snapshot.",
                "input_schema": {"type": "object", "properties": {"symbol": {"type": "string"}}},
            },
            {
                "name": "get_technical_indicators",
                "description": "RSI, trend, S/R, put/call.",
                "input_schema": {"type": "object", "properties": {"symbol": {"type": "string"}}},
            },
            {
                "name": "get_fii_dii_data",
                "description": "Session-level FII/DII net flows (₹ cr, mock).",
                "input_schema": {"type": "object", "properties": {}},
            },
        ]

    def call(self, name: str, arguments: Optional[dict[str, Any]] = None) -> Any:
        args = arguments or {}
        if name == "get_news":
            return self.get_news(args["symbol"])
        if name == "get_financials":
            return self.get_financials(args["symbol"])
        if name == "get_price_data":
            return self.get_price_data(args["symbol"])
        if name == "get_technical_indicators":
            return self.get_technical_indicators(args["symbol"])
        if name == "get_fii_dii_data":
            return self.get_fii_dii_data()
        raise KeyError(f"unknown tool: {name}")


def default_registry() -> MCPToolRegistry:
    return MCPToolRegistry()


def tools_json_dump(registry: MCPToolRegistry) -> str:
    return json.dumps(registry.tool_schemas(), indent=2)
