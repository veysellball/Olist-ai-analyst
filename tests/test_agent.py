import json
from types import SimpleNamespace as NS

from src.agent import answer_question

USAGE = NS(prompt_tokens=10, completion_tokens=5, prompt_tokens_details=None)


def tool_use(id_, name, args):
    return NS(id=id_, function=NS(name=name, arguments=json.dumps(args)), _kind="tool")


def text_block(text):
    return NS(text=text, _kind="text")


class FakeClient:
    """Replays a scripted list of OpenAI-style responses; records what the agent sent."""

    def __init__(self, scripted_parts):
        self.scripted = list(scripted_parts)
        self.sent = []
        self.chat = NS(completions=self)

    def create(self, **kwargs):
        self.sent.append(list(kwargs["messages"]))
        parts = self.scripted.pop(0)
        tool_calls = [p for p in parts if getattr(p, "_kind", None) == "tool"]
        texts = [p.text for p in parts if getattr(p, "_kind", None) == "text"]
        msg = NS(role="assistant", content="".join(texts) or None, tool_calls=tool_calls or None)
        choice = NS(message=msg, finish_reason="stop")
        return NS(choices=[choice], usage=USAGE)


SUBMIT = {
    "status": "answered",
    "answer": "There are 3 orders.",
    "final_sql": "SELECT COUNT(*) FROM orders",
    "metrics_used": [],
    "assumptions": [],
}


def test_blocked_query_is_returned_as_error_and_loop_continues(ro_con):
    con, _ = ro_con
    client = FakeClient([
        [tool_use("t1", "run_sql", {"sql": "DROP TABLE orders", "purpose": "x"})],
        [tool_use("t2", "submit_answer", SUBMIT)],
    ])
    r = answer_question(client, con, "sys", "How many orders?", tools=[])
    assert r.status == "answered" and r.turns == 2
    assert r.trace[0]["ok"] is False and "BLOCKED" in r.trace[0]["error"]
    last_tool_msg = client.sent[1][-1]
    assert last_tool_msg["role"] == "tool"
    assert "error" in json.loads(last_tool_msg["content"])
    assert con.execute("SELECT COUNT(*) FROM orders").fetchone()[0] == 3  # data untouched


def test_loop_stops_at_max_turns(ro_con):
    con, _ = ro_con
    looping = [[tool_use(f"t{i}", "run_sql", {"sql": "SELECT 1", "purpose": "x"})] for i in range(10)]
    r = answer_question(FakeClient(looping), con, "sys", "q", tools=[], max_turns=3)
    assert r.status == "max_turns" and r.turns == 3


def test_no_submit_when_model_ends_with_plain_text(ro_con):
    con, _ = ro_con
    client = FakeClient([
        [text_block("I think there are 3 orders.")],
    ])
    r = answer_question(client, con, "sys", "How many orders?", tools=[])
    assert r.status == "no_submit"
    assert r.turns == 1
    assert r.answer == "I think there are 3 orders."
