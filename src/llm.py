from dataclasses import dataclass
from typing import Literal

from google import genai
from google.genai import types
from pydantic import BaseModel

from src.config import MAX_TOKENS, MODEL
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
