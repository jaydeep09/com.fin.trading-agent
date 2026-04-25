"""Agent 3: Merge fundamentals + technicals with explicit conflict handling (+ optional LLM)."""

from __future__ import annotations

import json
import logging
from typing import Optional

from trading_agent.config import settings
from trading_agent.llm.structured import complete_structured
from trading_agent.mcp.tools import MCPToolRegistry
from trading_agent.schemas.io import DecisionOutput, FundamentalOutput, Recommendation, TechnicalOutput

logger = logging.getLogger(__name__)

_DEC_SYSTEM = f"""You are a trading strategist. Merge fundamental and technical views using ONLY the JSON provided.
Prefer names strong on both; when trend and fundamentals disagree, cut confidence and mention the conflict.
Use `last` from price_by_symbol for entry when sensible; stop_loss should sit below support from technicals; target toward resistance (do not exceed resistance by more than 2% unless data supports it).
Scores in inputs are model outputs, not guarantees. Risk guideline text: cap mindset around {settings.max_risk_per_trade_pct:.1f}% of equity per trade (do not compute position size unless data given).
Return DecisionOutput with recommendations sorted by confidence descending. Only include symbols present in both fundamental and technical stock lists."""


def _clamp01(x: float) -> float:
    return max(0.0, min(1.0, x))


def _run_rules(tools: MCPToolRegistry, fundamental: FundamentalOutput, technical: TechnicalOutput) -> DecisionOutput:
    fmap = {s.symbol: s for s in fundamental.stocks}
    tmap = {s.symbol: s for s in technical.stocks}
    common = sorted(set(fmap) & set(tmap))

    recs: list[Recommendation] = []
    for sym in common:
        f = fmap[sym]
        t = tmap[sym]
        px = tools.get_price_data(sym)
        last = float(px.get("last", 0.0))
        sup = t.indicators.support or last * 0.97
        res = t.indicators.resistance or last * 1.03

        def _fund_bias(score: float) -> int:
            if score >= 0.55:
                return 1
            if score <= 0.45:
                return -1
            return 0

        def _tech_bias(trend: Optional[str]) -> int:
            tlow = (trend or "").lower()
            if tlow == "bullish":
                return 1
            if tlow == "bearish":
                return -1
            return 0

        bf = _fund_bias(f.score)
        bt = _tech_bias(t.indicators.trend)
        conflict = bf != 0 and bt != 0 and bf != bt
        conflict_penalty = 0.18 if conflict else 0.0

        combined = _clamp01(0.55 * f.score + 0.45 * t.score - conflict_penalty)

        agreement_bonus = 0.06 if not conflict else 0.0
        confidence = _clamp01(0.65 * combined + 0.35 * min(f.score, t.score) + agreement_bonus)

        buffer = max(last * 0.006, 0.5)
        entry = round(last, 2)
        stop_loss = round(min(sup - buffer, entry * 0.985), 2)
        target = round(min(res, entry * 1.06), 2)
        if target <= entry:
            target = round(entry * 1.03, 2)

        explain = (
            f"Fund {f.score:.2f} vs Tech {t.score:.2f}. "
            f"{'Conflict: fundamental vs technical direction differ — size down.' if conflict else 'Aligned signals.'} "
            f"Max risk guideline: {settings.max_risk_per_trade_pct:.1f}% of equity per trade (notional sizing not computed)."
        )
        recs.append(
            Recommendation(
                symbol=sym,
                entry=entry,
                target=target,
                stop_loss=stop_loss,
                confidence=round(confidence, 3),
                explanation=explain,
            )
        )

    recs.sort(key=lambda r: r.confidence, reverse=True)
    return DecisionOutput(recommendations=recs)


def _run_llm(
    tools: MCPToolRegistry,
    fundamental: FundamentalOutput,
    technical: TechnicalOutput,
) -> DecisionOutput:
    fmap = {s.symbol.upper() for s in fundamental.stocks}
    tmap = {s.symbol.upper() for s in technical.stocks}
    common = sorted(fmap & tmap)
    prices = {s: tools.get_price_data(s) for s in common}
    user = json.dumps(
        {
            "fundamental": fundamental.model_dump(),
            "technical": technical.model_dump(),
            "price_by_symbol": prices,
        },
        default=str,
    )[:120000]
    out = complete_structured(_DEC_SYSTEM, user, DecisionOutput, temperature=0.2)
    allowed = set(common)
    out.recommendations = [r for r in out.recommendations if r.symbol.upper() in allowed]
    out.recommendations.sort(key=lambda r: r.confidence, reverse=True)
    if not out.recommendations:
        raise ValueError("LLM returned no valid recommendations")
    return out


class DecisionAgent:
    def __init__(self, tools: MCPToolRegistry) -> None:
        self._tools = tools

    def run(self, fundamental: FundamentalOutput, technical: TechnicalOutput) -> DecisionOutput:
        if settings.openai_api_key and settings.use_llm_agents:
            try:
                return _run_llm(self._tools, fundamental, technical)
            except Exception as exc:
                logger.warning("LLM decision failed, using rules: %s", exc)
        return _run_rules(self._tools, fundamental, technical)
