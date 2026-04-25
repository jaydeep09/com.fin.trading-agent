"""Agent 2: Technical + market context — MCP tool data + optional LLM structured scoring."""

from __future__ import annotations

import json
import logging

from trading_agent.config import settings
from trading_agent.llm.structured import complete_structured
from trading_agent.mcp.tools import MCPToolRegistry
from trading_agent.schemas.io import TechnicalIndicators, TechnicalOutput, TechnicalStock

logger = logging.getLogger(__name__)

_TECH_SYSTEM = """You are an equity technical analyst.
Use ONLY JSON under data_by_symbol (prices and indicators). FII/DII may be mock — treat as weak evidence.
put_call_ratio may be missing or synthetic; if source is not a real options feed, down-weight it in your reasoning text but still output a number in indicators if present.
Return TechnicalOutput: list every ticker in `symbols` exactly once as TechnicalStock, indicators populated from the JSON (rsi, trend, support, resistance, put_call_ratio, fii_net_cr, dii_net_cr as given).
Score 0–1 = probability of a constructive 3–8 week setup, not certainty."""


def _clamp01(x: float) -> float:
    return max(0.0, min(1.0, x))


def _run_rules(tools: MCPToolRegistry, symbols: list[str], top_n: int) -> TechnicalOutput:
    fii = tools.get_fii_dii_data()
    fii_net = float(fii.get("fii_net_cr", 0.0))

    rows: list[tuple[str, float, TechnicalIndicators]] = []
    for sym in symbols:
        px = tools.get_price_data(sym)
        ti = tools.get_technical_indicators(sym)

        last = float(px.get("last", 0.0))
        rsi = float(ti.get("rsi", 50.0))
        trend = str(ti.get("trend", "neutral"))
        support = float(ti.get("support", last * 0.97))
        resistance = float(ti.get("resistance", last * 1.03))
        pcr = float(ti.get("put_call_ratio") or 1.0)

        if 40 <= rsi <= 62:
            rsi_score = 1.0 - abs(rsi - 52) / 30.0
        else:
            rsi_score = 0.35

        tl = trend.lower()
        if tl == "bullish":
            trend_score = 0.85
        elif tl == "bearish":
            trend_score = 0.35
        else:
            trend_score = 0.55

        dist_support = (last - support) / max(last, 1e-6)
        sr_score = _clamp01(1.0 - max(0.0, dist_support - 0.04) / 0.08)

        flow_score = _clamp01(0.5 + 0.01 * fii_net)
        pcr_score = _clamp01(1.1 - abs(pcr - 0.95) / 1.2)

        score = _clamp01(
            0.30 * rsi_score
            + 0.30 * trend_score
            + 0.20 * sr_score
            + 0.10 * flow_score
            + 0.10 * pcr_score
        )

        ind = TechnicalIndicators(
            rsi=rsi,
            trend=trend,
            support=support,
            resistance=resistance,
            put_call_ratio=pcr,
            fii_net_cr=fii_net,
            dii_net_cr=float(fii.get("dii_net_cr", 0.0)),
        )
        rows.append((sym.upper(), score, ind))

    rows.sort(key=lambda r: r[1], reverse=True)
    picked = rows[:top_n]
    return TechnicalOutput(
        stocks=[TechnicalStock(symbol=s, score=sc, indicators=i) for s, sc, i in picked]
    )


def _run_llm(tools: MCPToolRegistry, symbols: list[str], top_n: int) -> TechnicalOutput:
    fii = tools.get_fii_dii_data()
    payload: dict[str, object] = {}
    for sym in symbols:
        payload[sym.upper()] = {
            "price": tools.get_price_data(sym),
            "indicators": tools.get_technical_indicators(sym),
            "fii_dii_session": fii,
        }
    user = json.dumps(
        {
            "symbols": [s.upper() for s in symbols],
            "top_n": top_n,
            "data_by_symbol": payload,
        },
        default=str,
    )[:120000]
    out = complete_structured(_TECH_SYSTEM, user, TechnicalOutput, temperature=0.2)
    allowed = {s.upper() for s in symbols}
    filtered = [x for x in out.stocks if x.symbol.upper() in allowed]
    if len(filtered) < len(symbols):
        have = {x.symbol.upper() for x in filtered}
        for sym in symbols:
            if sym.upper() not in have:
                one = _run_rules(tools, [sym], top_n=1)
                filtered.extend(one.stocks)
    filtered.sort(key=lambda x: x.score, reverse=True)
    out.stocks = filtered[:top_n]
    return out


class TechnicalAgent:
    def __init__(self, tools: MCPToolRegistry) -> None:
        self._tools = tools

    def run_screening(self, symbols: list[str]) -> TechnicalOutput:
        """Score every symbol with rules (deterministic). Used for long-term universe scans."""
        if not symbols:
            return TechnicalOutput(stocks=[])
        return _run_rules(self._tools, symbols, len(symbols))

    def run(self, symbols: list[str], top_n: int = 5) -> TechnicalOutput:
        if settings.openai_api_key and settings.use_llm_agents:
            try:
                return _run_llm(self._tools, symbols, top_n)
            except Exception as exc:
                logger.warning("LLM technical failed, using rules: %s", exc)
        return _run_rules(self._tools, symbols, top_n)
