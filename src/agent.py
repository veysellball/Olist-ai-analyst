import time
from dataclasses import dataclass, field

import duckdb

from google.genai import types

from src.config import EFFORT, MAX_AGENT_TURNS, MODEL
from src.guardrails import BlockedQuery, run_sql
from src.llm import call_gemini, cost_usd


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


def answer_question(client, con, system: str, first_message: str, tools: list,
                    model: str = MODEL, max_turns: int = MAX_AGENT_TURNS,
                    effort: str = EFFORT) -> AgentResult:
    messages = [types.Content(role="user", parts=[types.Part.from_text(text=first_message)])]
    result = AgentResult(status="max_turns", served_by=model)
    start = time.perf_counter()
    for turn in range(1, max_turns + 1):
        response = call_gemini(client, system=system, messages=messages, tools=tools, model=model, effort=effort)
        result.turns = turn
        usage_meta = getattr(response, "usage_metadata", None)
        if usage_meta is not None:
            result.cost += cost_usd(usage_meta, model)
        candidate = response.candidates[0] if getattr(response, "candidates", None) else None
        if candidate is None or str(getattr(candidate, "finish_reason", "")).upper() in ("SAFETY", "RECITATION", "PROHIBITED_CONTENT"):
            result.status = "refused"
            break
        model_content = candidate.content
        messages.append(model_content)
        parts = getattr(model_content, "parts", []) or []
        tool_uses = [p.function_call for p in parts if getattr(p, "function_call", None) is not None]
        submit = next((fc for fc in tool_uses if fc.name == "submit_answer"), None)
        if submit:
            args = dict(submit.args)
            result.status = args.get("status", "answered")
            result.answer = args.get("answer", "")
            result.final_sql = args.get("final_sql", "")
            result.metrics_used = args.get("metrics_used", [])
            result.assumptions = args.get("assumptions", [])
            break
        if not tool_uses:                                 # ended with plain text, no submit
            result.status = "no_submit"
            result.answer = "".join(p.text for p in parts if getattr(p, "text", None))
            break
        tool_parts = []
        for fc in tool_uses:                              # all results go back in ONE user message
            content, is_error = execute_tool(con, fc.name, dict(fc.args), result.trace)
            payload = {"error": content} if is_error else {"result": content}
            tool_parts.append(types.Part.from_function_response(name=fc.name, response=payload))
        messages.append(types.Content(role="user", parts=tool_parts))
    result.seconds = time.perf_counter() - start
    return result
