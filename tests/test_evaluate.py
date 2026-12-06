from types import SimpleNamespace
from unittest.mock import MagicMock

import pandas as pd

from src.evaluate import Verdict, estimate_cost, judge, results_match, ungrounded_numbers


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
    cost = estimate_cost(1_000_000, 1_000_000, "gemini-2.5-flash")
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
    client.models.generate_content.return_value = SimpleNamespace(parsed=expected)

    gold_df = pd.DataFrame({"on_time_rate": [0.8761]})
    pred_df = pd.DataFrame({"on_time_rate": [0.8761]})
    verdict = judge(client, "What was the rate?", gold_df, "The rate was 87.6%.", pred_df)

    assert verdict == expected
    client.models.generate_content.assert_called_once()


def test_judge_returns_none_on_refusal():
    client = MagicMock()
    client.models.generate_content.return_value = SimpleNamespace(parsed=None)

    df = pd.DataFrame({"x": [1]})
    assert judge(client, "Q?", df, "A", df) is None
