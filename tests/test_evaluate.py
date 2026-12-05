import pandas as pd

from src.evaluate import estimate_cost, results_match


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
