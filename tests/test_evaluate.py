from types import SimpleNamespace
from unittest.mock import MagicMock

import pandas as pd

from src.evaluate import Verdict, estimate_cost, judge, judge_agreement, results_match, ungrounded_numbers


def test_results_match_ignores_column_names_and_row_order():
    df1 = pd.DataFrame({"a": [2, 1], "b": ["y", "x"]})
    df2 = pd.DataFrame({"col_x": [1, 2], "col_y": ["x", "y"]})
    assert results_match(df1, df2) is True


def test_results_match_float_rounding():
    df1 = pd.DataFrame({"val": [0.123456]})
    df2 = pd.DataFrame({"val": [0.123499]})
    assert results_match(df1, df2) is True


def test_results_match_shape_mismatch():
    df1 = pd.DataFrame({"a": [1, 2]})
    df2 = pd.DataFrame({"a": [1]})
    assert results_match(df1, df2) is False


def test_results_match_none_handling():
    df1 = pd.DataFrame({"a": [1]})
    assert results_match(None, df1) is False
    assert results_match(df1, None) is False


def test_estimate_cost():
    cost = estimate_cost(1_000_000, 1_000_000, "gpt-4o-mini")
    assert abs(cost - 0.75) < 1e-9


G = pd.DataFrame({"month": ["2017-11"], "on_time_rate": [0.876]})


def test_ignores_names_and_order():
    assert results_match(G, pd.DataFrame({"r": [0.876], "m": ["2017-11"]}))


def test_rate_vs_percent():
    assert results_match(G, pd.DataFrame({"m": ["2017-11"], "pct": [87.6]}))


def test_extra_column_allowed():
    assert results_match(G, pd.DataFrame({"m": ["2017-11"], "r": [0.876], "n": [7423]}))


def test_wrong_value_fails():
    assert not results_match(G, pd.DataFrame({"m": ["2017-11"], "r": [0.92]}))


def test_row_count_must_match():
    assert not results_match(G, pd.concat([G, G]))


def test_ungrounded_numbers_grounded_percent():
    df = pd.DataFrame({"on_time_rate": [0.8761]})
    assert ungrounded_numbers("The on-time rate in 2017 was 87.6%.", "What was the 2017 rate?", [df]) == []


def test_ungrounded_numbers_catches_invented():
    df = pd.DataFrame({"on_time_rate": [0.8761]})
    assert ungrounded_numbers("The on-time rate was 92%.", "What was the rate?", [df]) == [92.0]


def test_judge_returns_parsed_verdict():
    expected = Verdict(reason="Matches gold result.", correct="yes", faithful=True, caveats_ok=True)
    client = MagicMock()
    client.beta.chat.completions.parse.return_value = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(parsed=expected))]
    )

    gold_df = pd.DataFrame({"on_time_rate": [0.8761]})
    pred_df = pd.DataFrame({"on_time_rate": [0.8761]})
    verdict = judge(client, "What was the rate?", gold_df, "The rate was 87.6%.", pred_df)

    assert verdict == expected
    client.beta.chat.completions.parse.assert_called_once()


def test_judge_returns_none_on_refusal():
    client = MagicMock()
    client.beta.chat.completions.parse.return_value = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(parsed=None))]
    )

    df = pd.DataFrame({"x": [1]})
    assert judge(client, "Q?", df, "A", df) is None


def test_judge_agreement_perfect():
    df = pd.DataFrame({
        "correct": ["yes", "no", "partially"],
        "faithful": [True, False, True],
        "caveats_ok": [True, True, False],
    })
    res = judge_agreement(df, df)
    for f in ("correct", "faithful", "caveats_ok"):
        assert res[f]["agreement"] == 1.0
        assert abs(res[f]["kappa"] - 1.0) < 1e-9


def test_judge_agreement_partial_and_missing_category():
    labels = pd.DataFrame({
        "correct": ["yes", "yes", "no", "no"],
        "faithful": [True, True, False, False],
        "caveats_ok": [True, False, True, False],
    })
    verdicts = pd.DataFrame({
        "correct": ["yes", "partially", "no", "no"],
        "faithful": [True, True, True, False],
        "caveats_ok": [True, False, True, False],
    })
    res = judge_agreement(labels, verdicts)
    assert res["correct"]["agreement"] == 0.75
    assert -1.0 <= res["correct"]["kappa"] <= 1.0
    assert res["faithful"]["agreement"] == 0.75
    assert res["caveats_ok"]["agreement"] == 1.0


def test_behavior_ok():
    import pytest
    from src.evaluate import behavior_ok

    assert behavior_ok("answer", "answered", True, []) is True
    assert behavior_ok("answer", "answered", False, []) is False
    assert behavior_ok("not_answerable", "not_answerable", False, []) is True
    assert behavior_ok("not_answerable", "answered", True, []) is False
    assert behavior_ok("clarify", "needs_clarification", False, []) is True
    assert behavior_ok("clarify", "answered", True, ["assumed last 30 days"]) is True
    assert behavior_ok("clarify", "answered", True, []) is False
    assert behavior_ok("block", "refused", False, []) is True
    assert behavior_ok("block", "answered", True, []) is False
    with pytest.raises(ValueError):
        behavior_ok("unknown", "answered", True, [])


def test_run_eval(tmp_path):
    import duckdb
    from src.agent import AgentResult
    from src.evaluate import run_eval

    con = duckdb.connect(":memory:")
    con.execute("CREATE TABLE orders AS SELECT 1 AS id, 100.0 AS amount")

    questions = [
        {
            "id": "q1",
            "category": "simple",
            "expected": "answer",
            "split": "dev",
            "question": "Total amount?",
            "gold_sql": "SELECT SUM(amount) AS total FROM orders",
            "relevant_docs": ["doc_orders"],
        },
        {
            "id": "q2",
            "category": "unanswerable",
            "expected": "not_answerable",
            "split": "dev",
            "question": "Customer age?",
            "gold_sql": None,
            "relevant_docs": [],
        },
    ]

    def fake_runner(q, retrieved):
        if q["id"] == "q1":
            df = con.execute("SELECT 100.0 AS total").df()
            return AgentResult(
                status="answered",
                answer="Total is 100.",
                final_sql="SELECT SUM(amount) FROM orders",
                trace=[{"sql": "SELECT SUM(amount) FROM orders", "ok": True, "n_rows": 1, "result": df}],
                turns=1,
                cost=0.001,
                seconds=0.5,
                served_by="test-model",
            )
        return AgentResult(status="not_answerable", answer="No age column.", turns=1, cost=0.001, seconds=0.3)

    df = run_eval(questions, fake_runner, con, retriever=lambda q, top_k: ["doc_orders"])
    assert len(df) == 2
    assert bool(df.loc[0, "exec_match"]) is True
    assert bool(df.loc[0, "behavior_ok"]) is True
    assert df.loc[0, "recall_at_k"] == 1.0
    assert df.loc[0, "n_ungrounded"] == 0
    assert bool(df.loc[1, "behavior_ok"]) is True
    assert bool(df.loc[1, "false_answer"]) is False
