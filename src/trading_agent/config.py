from __future__ import annotations

from pathlib import Path
from typing import Optional

from pydantic_settings import BaseSettings, SettingsConfigDict

# Resolve repo root so `.env` loads even when uvicorn is started from another cwd.
_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
_ENV_MAIN = _REPO_ROOT / ".env"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=(str(_ENV_MAIN), ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    openai_api_key: Optional[str] = None
    openai_model: str = "gpt-4o-mini"
    redis_url: Optional[str] = None
    max_risk_per_trade_pct: float = 2.0
    default_position_size_pct: float = 5.0
    # Yahoo Finance (yfinance) for quotes, fundamentals, headlines — not a real-time tick feed.
    live_market_data: bool = True
    default_exchange: str = "NSE"
    # When OPENAI_API_KEY is set, agents use the model for structured scoring (with rule fallback on errors).
    use_llm_agents: bool = True
    # In-memory MCP tool cache TTL (seconds). Use 0 to disable caching (always refetch).
    tool_cache_ttl_sec: float = 15.0
    # Clear tool cache once at the start of each long-term suggestion request (fresher Yahoo reads).
    long_term_fresh_fetch: bool = True
    # After picks are built, call OpenAI to rewrite rationales from the same tool JSON (scores/prices unchanged).
    long_term_llm_narrative: bool = True


settings = Settings()

# Default universe: Nifty 50 constituents (NSE tickers). Screened with Yahoo Finance when LIVE_MARKET_DATA=true.
# Rebalances occasionally; refresh this tuple if you need strict index parity.
DEFAULT_LONG_TERM_SYMBOLS: tuple[str, ...] = (
    "ADANIENT",
    "ADANIPORTS",
    "APOLLOHOSP",
    "ASIANPAINT",
    "AXISBANK",
    "BAJAJ-AUTO",
    "BAJFINANCE",
    "BAJAJFINSV",
    "BHARTIARTL",
    "BPCL",
    "BRITANNIA",
    "CIPLA",
    "COALINDIA",
    "DIVISLAB",
    "DRREDDY",
    "EICHERMOT",
    "GRASIM",
    "HCLTECH",
    "HDFCBANK",
    "HDFCLIFE",
    "HEROMOTOCO",
    "HINDALCO",
    "HINDUNILVR",
    "ICICIBANK",
    "ITC",
    "INDUSINDBK",
    "INFY",
    "JSWSTEEL",
    "KOTAKBANK",
    "LT",
    "M&M",
    "MARUTI",
    "NTPC",
    "NESTLEIND",
    "ONGC",
    "POWERGRID",
    "RELIANCE",
    "SBIN",
    "SBILIFE",
    "SHRIRAMFIN",
    "SUNPHARMA",
    "TCS",
    "TATACONSUM",
    "TATAMOTORS",
    "TATASTEEL",
    "TECHM",
    "TITAN",
    "UPL",
    "ULTRACEMCO",
    "WIPRO",
)
