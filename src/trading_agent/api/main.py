from __future__ import annotations

from fastapi import FastAPI, Query
from pydantic import BaseModel, Field

from trading_agent.orchestrator import Orchestrator
from trading_agent.schemas.io import (
    DecisionOutput,
    FundamentalOutput,
    LongTermSuggestionsOutput,
    TechnicalOutput,
)

app = FastAPI(title="Trading Agent Pipeline", version="0.1.0")
_orch = Orchestrator()


class PipelineRequest(BaseModel):
    symbols: list[str] = Field(min_length=1, examples=[["TCS", "INFY", "RELIANCE"]])
    top_n: int = Field(default=5, ge=1, le=25)


class PipelineResponse(BaseModel):
    fundamental: FundamentalOutput
    technical: TechnicalOutput
    decision: DecisionOutput


class LongTermRequest(BaseModel):
    """Optional universe; if empty, the built-in Nifty 50 ticker list is screened (Yahoo Finance when live)."""

    symbols: list[str] = Field(default_factory=list)
    pick_n: int = Field(default=5, ge=1, le=20)
    horizon_months: int = Field(default=3, ge=1, le=24)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/pipeline/run", response_model=PipelineResponse)
def run_pipeline(body: PipelineRequest) -> PipelineResponse:
    result = _orch.run(body.symbols, top_n=body.top_n)
    return PipelineResponse(
        fundamental=result.fundamental,
        technical=result.technical,
        decision=result.decision,
    )


def _long_term(
    symbols: list[str],
    pick_n: int,
    horizon_months: int,
) -> LongTermSuggestionsOutput:
    return _orch.long_term_suggestions(
        symbols=symbols,
        pick_n=pick_n,
        horizon_months=horizon_months,
    )


@app.get("/suggestions/long-term", response_model=LongTermSuggestionsOutput)
def long_term_suggestions_get(
    pick_n: int = Query(5, ge=1, le=20, description="How many names to return."),
    horizon_months: int = Query(3, ge=1, le=24, description="Hold horizon label for methodology text."),
) -> LongTermSuggestionsOutput:
    """Top long-term picks with **no request body**: screens the default Nifty 50 universe + Yahoo snapshots."""
    return _long_term([], pick_n, horizon_months)


@app.post("/suggestions/long-term", response_model=LongTermSuggestionsOutput)
def long_term_suggestions_post(body: LongTermRequest) -> LongTermSuggestionsOutput:
    """Top picks for a multi-month hold; fundamentals weighted ~72%, technicals ~28%."""
    return _long_term(body.symbols, body.pick_n, body.horizon_months)
