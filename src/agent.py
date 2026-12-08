import json
import time
from dataclasses import dataclass, field

import duckdb

from src.config import EFFORT, MAX_AGENT_TURNS, MODEL
from src.guardrails import BlockedQuery, run_sql
from src.llm import call_llm, cost_usd

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "run_sql",
            "description": "Execute a read-only SELECT query against DuckDB.",
            "parameters": {
                "type": "object",
                "properties": {
                    "sql": {"type": "string", "description": "Read-only DuckDB SELECT query."},
                },
                "required": ["sql"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "submit_answer",
            "description": "Submit the final answer after verifying with SQL.",
            "parameters": {
                "type": "object",
                "properties": {
                    "status": {
                        "type": "string",
                        "enum": ["answered", "not_answerable", "needs_clarification"],
                    },
                    "answer": {"type": "string"},
                    "final_sql": {"type": "string"},
                    "metrics_used": {"type": "array", "items": {"type": "string"}},
                    "assumptions": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["status", "answer"],
            },
        },
    },
]


@dataclass
class AgentResult:
    status: str                       # answered | not_answerable | needs_clarification | refused | no_submit | max_turns
    answer: str = ""
    final_sql: str = ""
    metrics_used: list = field(default_factory=list)
    assumptions: list = field(default_factory=list)
    trace: list = field(default_factory=list)       # every run_sql call: sql, ok, error, n_rows
    turns: int = 0
    cost: float = 0.0
    seconds: float = 0.0
    served_by: str = ""


def execute_tool(con, name: str, args: dict, trace: list) -> tuple[str, bool]:
    if name != "run_sql":
        return f"Unknown tool: {name}", True
    sql = args.get("sql")
    if not isinstance(sql, str) or not sql.strip():
        trace.append({"sql": sql, "ok": False, "error": "Missing or invalid 'sql' argument."})
        return "Missing or invalid 'sql' argument.", True
    try:
        df, truncated = run_sql(con, sql)
    except BlockedQuery as e:
        trace.append({"sql": sql, "ok": False, "error": f"BLOCKED: {e}"})
        return f"BLOCKED by guardrail: {e}", True
    except duckdb.Error as e:
        trace.append({"sql": sql, "ok": False, "error": str(e)})
        return f"SQL error: {e}", True
    trace.append({"sql": sql, "ok": True, "n_rows": len(df), "result": df})
    note = f"\n(Truncated: only the first {len(df)} rows are shown.)" if truncated else ""
    return df.to_csv(index=False) + note, False


def answer_question(client, con, system: str, first_message: str, tools: list = TOOLS,
                    model: str = MODEL, max_turns: int = MAX_AGENT_TURNS,
                    effort: str = EFFORT) -> AgentResult:
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": first_message},
    ]
    result = AgentResult(status="max_turns", served_by=model)
    start = time.perf_counter()
    for turn in range(1, max_turns + 1):
        response = call_llm(client, messages=messages, tools=tools, model=model, effort=effort)
        result.turns = turn
        usage = getattr(response, "usage", None)
        if usage is not None:
            result.cost += cost_usd(usage, model)
        choice = response.choices[0] if getattr(response, "choices", None) else None
        if choice is None or getattr(choice, "finish_reason", None) == "content_filter":
            result.status = "refused"
            break
        msg = choice.message
        messages.append(msg)
        tool_calls = getattr(msg, "tool_calls", None) or []
        submit = next((tc for tc in tool_calls if tc.function.name == "submit_answer"), None)
        if submit:
            args = json.loads(submit.function.arguments or "{}")
            result.status = args.get("status", "answered")
            result.answer = args.get("answer", "")
            result.final_sql = args.get("final_sql", "")
            result.metrics_used = args.get("metrics_used", [])
            result.assumptions = args.get("assumptions", [])
            break
        if not tool_calls:                                # ended with plain text, no submit
            result.status = "no_submit"
            result.answer = getattr(msg, "content", None) or ""
            break
        for tc in tool_calls:
            args = json.loads(tc.function.arguments or "{}")
            content, is_error = execute_tool(con, tc.function.name, args, result.trace)
            payload = json.dumps({"error": content} if is_error else {"result": content})
            messages.append({"role": "tool", "tool_call_id": tc.id, "content": payload})
    result.seconds = time.perf_counter() - start
    return result
