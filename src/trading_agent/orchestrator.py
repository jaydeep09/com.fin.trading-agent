"""Sequential orchestration: Agent1 → Agent2 → Agent3."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass

from trading_agent.agents.decision import DecisionAgent
from trading_agent.agents.fundamental import FundamentalAgent
from trading_agent.agents.technical import TechnicalAgent
from trading_agent.mcp.tools import MCPToolRegistry, default_registry
from trading_agent.config import DEFAULT_LONG_TERM_SYMBOLS, settings
from trading_agent.names import display_name_from_financials
from trading_agent.schemas.io import (
    DecisionOutput,
    FundamentalOutput,
    LongTermNarrativeBundle,
    LongTermPick,
    LongTermSuggestionsOutput,
    TechnicalOutput,
)

logger = logging.getLogger(__name__)


@dataclass
class PipelineResult:
    fundamental: FundamentalOutput
    technical: TechnicalOutput
    decision: DecisionOutput


class Orchestrator:
    def __init__(self, tools: MCPToolRegistry | None = None) -> None:
        self._tools = tools or default_registry()
        self._a1 = FundamentalAgent(self._tools)
        self._a2 = TechnicalAgent(self._tools)
        self._a3 = DecisionAgent(self._tools)

    def _long_term_llm_narratives(self, picks: list[LongTermPick]) -> tuple[list[LongTermPick], bool]:
        if (
            not settings.openai_api_key
            or not settings.use_llm_agents
            or not settings.long_term_llm_narrative
            or not picks
        ):
            return picks, False
        try:
            from trading_agent.llm.structured import complete_structured

            snapshot = {
                p.symbol: {
                    "news": self._tools.get_news(p.symbol),
                    "financials": self._tools.get_financials(p.symbol),
                    "price": self._tools.get_price_data(p.symbol),
                    "technical": self._tools.get_technical_indicators(p.symbol),
                }
                for p in picks
            }
            user = json.dumps(
                {"picks": [x.model_dump() for x in picks], "tool_data": snapshot},
                default=str,
            )[:80_000]
            system = (
                "You are an equity analyst. Using ONLY tool_data JSON (Yahoo Finance–style snapshots, may be delayed) "
                "and the numeric scores in picks, write one concise rationale per symbol for a multi-month investor "
                "(max 2 sentences each). Mention data may be delayed. Do NOT invent prices or ratios. "
                "Output LongTermNarrativeBundle: narratives must include every symbol in picks exactly once."
            )
            bundle = complete_structured(system, user, LongTermNarrativeBundle, temperature=0.25)
            by_sym = {n.symbol.strip().upper(): n.rationale.strip() for n in bundle.narratives}
            merged: list[LongTermPick] = []
            for p in picks:
                rationale = by_sym.get(p.symbol.upper(), p.rationale)
                merged.append(p.model_copy(update={"rationale": rationale}))
            logger.info("Long-term LLM narratives applied model=%s", settings.openai_model)
            return merged, True
        except Exception as exc:
            logger.warning("Long-term LLM narrative skipped: %s", exc)
            return picks, False

    def run(self, symbols: list[str], top_n: int = 5) -> PipelineResult:
        if not symbols:
            return PipelineResult(
                fundamental=FundamentalOutput(stocks=[]),
                technical=TechnicalOutput(stocks=[]),
                decision=DecisionOutput(recommendations=[]),
            )
        fundamental = self._a1.run(symbols, top_n=top_n)
        technical = self._a2.run(symbols, top_n=top_n)
        decision = self._a3.run(fundamental, technical)
        return PipelineResult(fundamental=fundamental, technical=technical, decision=decision)

    def long_term_suggestions(
        self,
        symbols: list[str],
        pick_n: int = 5,
        horizon_months: int = 3,
        fundamental_weight: float = 0.72,
    ) -> LongTermSuggestionsOutput:
        """
        Rank names for a multi-month hold: fundamentals dominate; technicals are a sanity check.
        """
        uni = [s.strip().upper() for s in symbols if s and s.strip()]
        if not uni:
            uni = list(DEFAULT_LONG_TERM_SYMBOLS)

        n = len(uni)
        if settings.long_term_fresh_fetch:
            self._tools.clear_cache()

        # Rules-only screening so every ticker in `uni` gets a row (LLM path can truncate / omit).
        fundamental = self._a1.run_screening(uni)
        technical = self._a2.run_screening(uni)
        fmap = {s.symbol: s for s in fundamental.stocks}
        tmap = {s.symbol: s for s in technical.stocks}

        w_f = max(0.0, min(1.0, fundamental_weight))
        w_t = 1.0 - w_f
        rows: list[tuple[str, float, float, float, str]] = []
        for sym in uni:
            f = fmap.get(sym)
            t = tmap.get(sym)
            if not f or not t:
                continue
            blended = w_f * f.score + w_t * t.score
            tech_note = (
                f"Technical: trend {t.indicators.trend or 'n/a'}, RSI {t.indicators.rsi or 0:.0f}."
            )
            rationale = f"{f.reason} {tech_note}"
            rows.append((sym, blended, f.score, t.score, rationale))

        rows.sort(key=lambda r: r[1], reverse=True)
        cap = max(1, min(pick_n, len(rows)))
        picks = []
        for s, sc, fs, ts, rs in rows[:cap]:
            fin = self._tools.get_financials(s)
            tech = tmap[s]
            px = self._tools.get_price_data(s)
            last = float(px.get("last", 0.0))
            sup = tech.indicators.support or last * 0.97
            res = tech.indicators.resistance or last * 1.03
            buffer = max(last * 0.006, 0.5)
            entry = round(last, 2)
            stop_loss = round(min(sup - buffer, entry * 0.985), 2)
            target = round(min(res, entry * 1.06), 2)
            if target <= entry:
                target = round(entry * 1.03, 2)
            picks.append(
                LongTermPick(
                    symbol=s,
                    company_name=display_name_from_financials(s, fin),
                    score=round(sc, 4),
                    fundamental_score=round(fs, 4),
                    technical_score=round(ts, 4),
                    entry=entry,
                    target=target,
                    stop_loss=stop_loss,
                    rationale=rs,
                )
            )

        picks, llm_ok = self._long_term_llm_narratives(picks)
        model_used: str | None = settings.openai_model if llm_ok else None

        methodology = (
            f"{horizon_months}-month horizon: blended score = {w_f:.0%} fundamental + {w_t:.0%} technical. "
            f"Universe when you send no symbols: Nifty 50 constituent tickers ({n} names). "
            "Market snapshots from Yahoo Finance via yfinance when LIVE_MARKET_DATA=true; not a sub-second tick feed. "
            "entry / target / stop_loss are reference levels from last price and technical support/resistance (not orders). "
            f"Tool cache: TTL {settings.tool_cache_ttl_sec}s (set TOOL_CACHE_TTL_SEC=0 to always refetch); "
            f"this request {'cleared' if settings.long_term_fresh_fetch else 'did not clear'} cache before screening."
        )
        if llm_ok:
            methodology += f" Rationales refined with OpenAI model {settings.openai_model} (OPENAI_API_KEY from .env)."
        if settings.live_market_data:
            disclaimer = (
                "Not investment advice. Market facts are sourced from third-party data (e.g. Yahoo Finance) and may be "
                "delayed or incomplete; verify before acting. Consult a qualified professional."
            )
        else:
            disclaimer = (
                "Not investment advice. Live data is disabled (mock/synthetic tool layer); "
                "do your own research and consult a qualified professional before acting."
            )
        return LongTermSuggestionsOutput(
            horizon_months=horizon_months,
            methodology=methodology,
            disclaimer=disclaimer,
            picks=picks,
            llm_narrative_applied=llm_ok,
            openai_model=model_used,
        )
