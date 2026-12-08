import time
from dataclasses import dataclass
from typing import Literal

from openai import OpenAI
from pydantic import BaseModel

from src.config import EFFORT, MAX_TOKENS, MODEL, PRICES
from src.knowledge import Chunk
from src.prompts import SYSTEM, schema_summary, user_message


class SQLDraft(BaseModel):
    status: Literal["answered", "not_answerable", "needs_clarification"]
    sql: str                    # empty if not answered
    assumptions: list[str]


@dataclass
class LLMUsage:
    input_tokens: int = 0
    output_tokens: int = 0


def one_shot_with_usage(
    client: OpenAI,
    con,
    question: str,
    chunks: list[Chunk],
    model: str = MODEL,
) -> tuple[SQLDraft, LLMUsage]:
    """Run a single structured-output LLM call and return (SQLDraft, LLMUsage)."""
    response = client.beta.chat.completions.parse(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM.format(schema=schema_summary(con))},
            {"role": "user", "content": user_message(question, chunks)},
        ],
        max_tokens=MAX_TOKENS,
        response_format=SQLDraft,
    )
    usage_meta = getattr(response, "usage", None)
    usage = LLMUsage(
        input_tokens=getattr(usage_meta, "prompt_tokens", 0) or 0,
        output_tokens=getattr(usage_meta, "completion_tokens", 0) or 0,
    )
    parsed = response.choices[0].message.parsed if response.choices else None
    if parsed is None:
        return SQLDraft(status="not_answerable", sql="", assumptions=["model refused or failed to parse"]), usage
    return parsed, usage


def one_shot(
    client: OpenAI,
    con,
    question: str,
    chunks: list[Chunk],
    model: str = MODEL,
) -> SQLDraft:
    """Run a single structured-output LLM call and return SQLDraft."""
    draft, _ = one_shot_with_usage(client, con, question, chunks, model=model)
    return draft


def call_llm(
    client: OpenAI,
    *,
    messages: list,
    tools: list,
    model: str = MODEL,
    effort: str = EFFORT,
    max_retries: int = 3,
):
    """Single entry point for agentic OpenAI calls with tools and retries."""
    kwargs = {
        "model": model,
        "messages": messages,
        "tools": tools,
        "max_tokens": MAX_TOKENS,
    }
    for attempt in range(max_retries):
        try:
            return client.chat.completions.create(**kwargs)
        except Exception as e:
            if attempt == max_retries - 1:
                raise
            err_msg = str(e).lower()
            if any(k in err_msg for k in ("429", "503", "rate", "timeout", "unavailable")):
                time.sleep(2 ** attempt)
            else:
                raise


def cost_usd(usage, model: str = MODEL) -> float:
    """Compute USD cost from OpenAI usage (or LLMUsage)."""
    p_in, p_out = PRICES[model]
    prompt_tokens = getattr(usage, "prompt_tokens", None)
    if prompt_tokens is None:
        prompt_tokens = getattr(usage, "input_tokens", 0) or 0
    output_tokens = getattr(usage, "completion_tokens", None)
    if output_tokens is None:
        output_tokens = getattr(usage, "output_tokens", 0) or 0
    details = getattr(usage, "prompt_tokens_details", None)
    cached_tokens = getattr(details, "cached_tokens", 0) or 0

    non_cached_in = max(0, prompt_tokens - cached_tokens)
    billed_in = non_cached_in + 0.5 * cached_tokens
    return (billed_in * p_in + output_tokens * p_out) / 1_000_000
