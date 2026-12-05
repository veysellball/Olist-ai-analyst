import math
import pandas as pd

from src.config import PRICES


def _normalize_value(val, float_tol: float = 1e-4):
    """Normalize a scalar value for order- and type-tolerant comparison."""
    if pd.isna(val):
        return None
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        fval = float(val)
        if math.isnan(fval):
            return None
        return round(fval, 4)
    return str(val).strip()


def results_match(df_pred: pd.DataFrame | None, df_gold: pd.DataFrame | None) -> bool:
    """Compare two query result DataFrames ignoring column names and row order.

    Returns True if both DataFrames have the same shape and the same multiset of
    normalized rows (floats rounded to 4 decimal places).
    """
    if df_pred is None or df_gold is None:
        return False
    if df_pred.shape != df_gold.shape:
        return False
    if df_pred.empty and df_gold.empty:
        return True

    def _to_sorted_rows(df: pd.DataFrame) -> list[tuple]:
        rows = [
            tuple(_normalize_value(v) for v in row)
            for row in df.itertuples(index=False, name=None)
        ]
        return sorted(rows, key=lambda r: tuple("" if x is None else str(x) for x in r))

    return _to_sorted_rows(df_pred) == _to_sorted_rows(df_gold)


def estimate_cost(input_tokens: int, output_tokens: int, model: str) -> float:
    """Return estimated USD cost for a single call given token counts."""
    in_price, out_price = PRICES.get(model, (0.0, 0.0))
    return (input_tokens * in_price + output_tokens * out_price) / 1_000_000
