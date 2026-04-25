"""Structured completions using OpenAI + Pydantic models."""

from __future__ import annotations

import json
import logging
from typing import Optional, Type, TypeVar

from pydantic import BaseModel

from trading_agent.config import settings

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)


def complete_structured(
    system: str,
    user: str,
    response_model: Type[T],
    *,
    model: Optional[str] = None,
    temperature: float = 0.2,
) -> T:
    if not settings.openai_api_key:
        raise RuntimeError("OPENAI_API_KEY is not set")

    try:
        from openai import OpenAI
    except ImportError as e:  # pragma: no cover
        raise RuntimeError("Install openai: pip install openai") from e

    client = OpenAI(api_key=settings.openai_api_key)
    m = model or settings.openai_model
    logger.info("OpenAI structured call model=%s response=%s", m, response_model.__name__)

    completions = client.chat.completions
    parse_fn = getattr(completions, "parse", None)
    if parse_fn is None:
        beta = getattr(client, "beta", None)
        if beta is not None:
            parse_fn = getattr(beta.chat.completions, "parse", None)

    if parse_fn is not None:
        try:
            comp = parse_fn(
                model=m,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                response_format=response_model,
                temperature=temperature,
            )
            parsed = comp.choices[0].message.parsed
            if parsed is not None:
                return parsed
        except Exception as exc:
            logger.warning("OpenAI parse() failed, falling back to json_object: %s", exc)

    comp2 = client.chat.completions.create(
        model=m,
        messages=[
            {"role": "system", "content": system + " Respond with JSON only matching the schema."},
            {"role": "user", "content": user},
        ],
        response_format={"type": "json_object"},
        temperature=temperature,
    )
    raw = comp2.choices[0].message.content or "{}"
    data = json.loads(raw)
    return response_model.model_validate(data)
