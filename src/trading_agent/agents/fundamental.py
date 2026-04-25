"""Agent 1: Fundamental + news — MCP tool data + optional LLM structured scoring."""

from __future__ import annotations

import json
import logging

from trading_agent.config import settings
from trading_agent.llm.structured import complete_structured
from trading_agent.mcp.tools import MCPToolRegistry
from trading_agent.schemas.io import FundamentalOutput, FundamentalStock

logger = logging.getLogger(__name__)

_FUND_SYSTEM = """You are an equity fundamental analyst.
Use ONLY the JSON facts under data_by_symbol (news headlines, financial ratios from the data vendor).
Do not invent earnings dates, guidance, or prices not present in the JSON.
If revenue growth or margins are missing/zero, say that explicitly and keep the score conservative (toward 0.45–0.55).
Return FundamentalOutput: `stocks` must list every ticker in `symbols` exactly once (same count as `symbols`), each with score 0–1 and a short reason citing only supplied fields."""


def _clamp01(x: float) -> float:
    return max(0.0, min(1.0, x))


def _run_rules(tools: MCPToolRegistry, symbols: list[str], top_n: int) -> FundamentalOutput:
    rows: list[tuple[str, float, str]] = []
    for sym in symbols:
        news = tools.get_news(sym)
        fin = tools.get_financials(sym)

        sentiment = float(news.get("sentiment_score", 0.0))
        sent_score = _clamp01(0.5 + 0.5 * sentiment)

        growth = float(fin.get("revenue_yoy_growth", 0.0))
        growth_score = _clamp01(0.5 + 2.0 * growth)

        margin = float(fin.get("operating_margin", 0.0))
        margin_score = _clamp01(margin / 0.25)

        de = float(fin.get("debt_to_equity", 1.0))
        leverage_score = _clamp01(1.2 / max(de, 1e-6))

        score = _clamp01(
            0.35 * sent_score
            + 0.35 * growth_score
            + 0.20 * margin_score
            + 0.10 * leverage_score
        )
        reason = (
            f"Sentiment {sentiment:+.2f}; rev YoY {growth:.1%}; "
            f"op margin {margin:.1%}; D/E {de:.2f} [{fin.get('source', 'unknown')}]"
        )
        rows.append((sym.upper(), score, reason))

    rows.sort(key=lambda r: r[1], reverse=True)
    picked = rows[:top_n]
    return FundamentalOutput(
        stocks=[FundamentalStock(symbol=s, score=sc, reason=rs) for s, sc, rs in picked]
    )


def _run_llm(tools: MCPToolRegistry, symbols: list[str], top_n: int) -> FundamentalOutput:
    payload: dict[str, object] = {}
    for sym in symbols:
        payload[sym.upper()] = {
            "news": tools.get_news(sym),
            "financials": tools.get_financials(sym),
        }
    user = json.dumps(
        {
            "symbols": [s.upper() for s in symbols],
            "top_n": top_n,
            "data_by_symbol": payload,
        },
        default=str,
    )[:120000]
    out = complete_structured(_FUND_SYSTEM, user, FundamentalOutput, temperature=0.2)
    allowed = {s.upper() for s in symbols}
    filtered = [x for x in out.stocks if x.symbol.upper() in allowed]
    if len(filtered) < len(symbols):
        have = {x.symbol.upper() for x in filtered}
        for sym in symbols:
            su = sym.upper()
            if su not in have:
                one = _run_rules(tools, [sym], top_n=1)
                filtered.extend(one.stocks)
    filtered.sort(key=lambda x: x.score, reverse=True)
    out.stocks = filtered[:top_n]
    return out


class FundamentalAgent:
    def __init__(self, tools: MCPToolRegistry) -> None:
        self._tools = tools

    def run_screening(self, symbols: list[str]) -> FundamentalOutput:
        """Score every symbol with rules (deterministic). Used for long-term universe scans."""
        if not symbols:
            return FundamentalOutput(stocks=[])
        return _run_rules(self._tools, symbols, len(symbols))

    def run(self, symbols: list[str], top_n: int = 5) -> FundamentalOutput:
        if settings.openai_api_key and settings.use_llm_agents:
            try:
                return _run_llm(self._tools, symbols, top_n)
            except Exception as exc:
                logger.warning("LLM fundamental failed, using rules: %s", exc)
        return _run_rules(self._tools, symbols, top_n)
