from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, ConfigDict, Field


class FundamentalStock(BaseModel):
    symbol: str
    score: float = Field(ge=0.0, le=1.0)
    reason: str


class FundamentalOutput(BaseModel):
    stocks: list[FundamentalStock]


class TechnicalIndicators(BaseModel):
    rsi: Optional[float] = None
    trend: Optional[str] = None
    support: Optional[float] = None
    resistance: Optional[float] = None
    put_call_ratio: Optional[float] = None
    fii_net_cr: Optional[float] = None
    dii_net_cr: Optional[float] = None


class TechnicalStock(BaseModel):
    symbol: str
    score: float = Field(ge=0.0, le=1.0)
    indicators: TechnicalIndicators


class TechnicalOutput(BaseModel):
    stocks: list[TechnicalStock]


class Recommendation(BaseModel):
    symbol: str
    entry: float
    target: float
    stop_loss: float
    confidence: float = Field(ge=0.0, le=1.0)
    explanation: str = ""


class DecisionOutput(BaseModel):
    recommendations: list[Recommendation]


class LongTermPick(BaseModel):
    """Ranked name for a multi-month hold; scores are model outputs, not guarantees."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "symbol": "HDFCBANK",
                "company_name": "HDFC Bank Limited",
                "score": 0.712,
                "fundamental_score": 0.68,
                "technical_score": 0.76,
                "entry": 1650.25,
                "target": 1720.0,
                "stop_loss": 1600.0,
                "rationale": "Illustrative row; real responses use live tool data when enabled.",
            }
        }
    )

    symbol: str = Field(description="Exchange ticker (e.g. NSE).")
    company_name: str = Field(description="Issuer / company name (Yahoo shortName when available).")
    score: float = Field(ge=0.0, le=1.0, description="Blended long-horizon score (fundamental-heavy).")
    fundamental_score: float = Field(ge=0.0, le=1.0)
    technical_score: float = Field(ge=0.0, le=1.0)
    entry: float = Field(description="Reference entry near last traded (same currency as quote).")
    target: float = Field(description="Reference target toward resistance / short-term stretch.")
    stop_loss: float = Field(description="Reference stop below support; not a guarantee of execution.")
    rationale: str


class LongTermNarrativeRow(BaseModel):
    symbol: str
    rationale: str


class LongTermNarrativeBundle(BaseModel):
    """LLM output: one narrative per long-term pick (scores and prices are not modified)."""

    narratives: list[LongTermNarrativeRow]


class LongTermSuggestionsOutput(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "horizon_months": 3,
                "methodology": "3-month horizon: 72% fundamental + 28% technical over Nifty 50 universe.",
                "disclaimer": "Not investment advice. Verify data before acting.",
                "llm_narrative_applied": True,
                "openai_model": "gpt-4o-mini",
                "picks": [
                    {
                        "symbol": "HDFCBANK",
                        "company_name": "HDFC Bank Limited",
                        "score": 0.712,
                        "fundamental_score": 0.68,
                        "technical_score": 0.76,
                        "entry": 1650.25,
                        "target": 1720.0,
                        "stop_loss": 1600.0,
                        "rationale": "Illustrative only.",
                    }
                ],
            }
        }
    )

    horizon_months: int = Field(ge=1, le=60)
    methodology: str
    disclaimer: str
    picks: list[LongTermPick]
    llm_narrative_applied: bool = Field(
        default=False,
        description="True if rationales were rewritten using OPENAI_API_KEY / OPENAI_MODEL.",
    )
    openai_model: Optional[str] = Field(
        default=None,
        description="Model used for narrative pass when llm_narrative_applied is true.",
    )
