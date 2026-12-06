from types import SimpleNamespace as NS

from src.agent import answer_question

USAGE = NS(prompt_token_count=10, candidates_token_count=5)


def tool_use(id_, name, args):
    return NS(function_call=NS(id=id_, name=name, args=args), text=None)


def text_block(text):
    return NS(function_call=None, text=text)


class FakeClient:
    """Replays a scripted list of Gemini-style responses; records what the agent sent."""

    def __init__(self, scripted_parts):
        self.scripted = list(scripted_parts)
        self.sent = []
        self.models = self

    def generate_content(self, **kwargs):
        self.sent.append(list(kwargs["contents"]))
        parts = self.scripted.pop(0)
        candidate = NS(content=NS(role="model", parts=parts), finish_reason="STOP")
        return NS(candidates=[candidate], usage_metadata=USAGE)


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
    last_user_part = client.sent[1][-1].parts[0]
    assert "error" in last_user_part.function_response.response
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
