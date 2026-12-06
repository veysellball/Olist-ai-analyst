import time
from dataclasses import dataclass
from typing import Literal

from google import genai
from google.genai import types
from pydantic import BaseModel

from src.config import EFFORT, MAX_TOKENS, MODEL, PRICES
from src.knowledge import Chunk
from src.prompts import SYSTEM, schema_summary, user_message

EFFORT_BUDGET = {
    "low": 1024,
    "medium": 4096,
    "high": 8192,
}


class SQLDraft(BaseModel):
    status: Literal["answered", "not_answerable", "needs_clarification"]
    sql: str                    # empty if not answered
    assumptions: list[str]


@dataclass
class LLMUsage:
    input_tokens: int = 0
    output_tokens: int = 0


def one_shot_with_usage(
    client: genai.Client,
    con,
    question: str,
    chunks: list[Chunk],
    model: str = MODEL,
) -> tuple[SQLDraft, LLMUsage]:
    """Run a single structured-output LLM call and return (SQLDraft, LLMUsage)."""
    response = client.models.generate_content(
        model=model,
        contents=user_message(question, chunks),
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM.format(schema=schema_summary(con)),
            max_output_tokens=MAX_TOKENS,
            response_mime_type="application/json",
            response_schema=SQLDraft,
        ),
    )
    usage_meta = getattr(response, "usage_metadata", None)
    usage = LLMUsage(
        input_tokens=getattr(usage_meta, "prompt_token_count", 0) or 0,
        output_tokens=getattr(usage_meta, "candidates_token_count", 0) or 0,
    )
    if response.parsed is None:
        return SQLDraft(status="not_answerable", sql="", assumptions=["model refused or failed to parse"]), usage
    return response.parsed, usage


def one_shot(
    client: genai.Client,
    con,
    question: str,
    chunks: list[Chunk],
    model: str = MODEL,
) -> SQLDraft:
    """Run a single structured-output LLM call and return SQLDraft."""
    draft, _ = one_shot_with_usage(client, con, question, chunks, model=model)
    return draft


def call_gemini(
    client: genai.Client,
    *,
    system: str,
    messages: list,
    tools: list,
    model: str = MODEL,
    effort: str = EFFORT,
    max_retries: int = 3,
):
    """Single entry point for agentic Gemini calls with tools, thinking budget, and retries."""
    budget = EFFORT_BUDGET.get(effort, EFFORT_BUDGET["medium"])
    config = types.GenerateContentConfig(
        system_instruction=system,
        max_output_tokens=MAX_TOKENS,
        tools=tools,
        thinking_config=types.ThinkingConfig(thinking_budget=budget),
    )
    for attempt in range(max_retries):
        try:
            return client.models.generate_content(
                model=model,
                contents=messages,
                config=config,
            )
        except Exception as e:
            if attempt == max_retries - 1:
                raise
            err_msg = str(e).lower()
            if any(k in err_msg for k in ("429", "503", "rate", "timeout", "unavailable", "resource_exhausted")):
                time.sleep(2 ** attempt)
            else:
                raise


def cost_usd(usage, model: str = MODEL) -> float:
    """Compute USD cost from Gemini usage_metadata (or LLMUsage)."""
    p_in, p_out = PRICES[model]
    prompt_tokens = getattr(usage, "prompt_token_count", None)
    if prompt_tokens is None:
        prompt_tokens = getattr(usage, "input_tokens", 0) or 0
    output_tokens = getattr(usage, "candidates_token_count", None)
    if output_tokens is None:
        output_tokens = getattr(usage, "output_tokens", 0) or 0
    cached_tokens = getattr(usage, "cached_content_token_count", 0) or 0
    thoughts_tokens = getattr(usage, "thoughts_token_count", 0) or 0

    non_cached_in = max(0, prompt_tokens - cached_tokens)
    billed_in = non_cached_in + 0.1 * cached_tokens
    billed_out = output_tokens + thoughts_tokens
    return (billed_in * p_in + billed_out * p_out) / 1_000_000
