import io
import re
from typing import Any, Dict, List, Tuple

import pandas as pd

_UNNAMED_RE = re.compile(r"unn?amed", re.IGNORECASE)


def _evaluate_drop_reasons(col_name: str, series: pd.Series, total_rows: int) -> List[str]:
    """
    Suggest dropping a column (never auto-drop) if:
      1. Column name contains 'unnamed' or 'unamed' (prefix/suffix allowed)
      2. More than 60% of values are empty / null
      3. Only 1 unique non-null value exists (constant column)
    """
    reasons: List[str] = []

    if _UNNAMED_RE.search(col_name):
        reasons.append("Nom contient 'Unnamed'")

    # Count both NaN and empty/whitespace-only strings as empty
    if total_rows > 0:
        empty_mask = series.isna()
        if pd.api.types.is_string_dtype(series.dtype) or pd.api.types.is_object_dtype(series.dtype):
            empty_mask = empty_mask | series.map(
                lambda v: isinstance(v, str) and v.strip() == ""
            )
        empty_count = int(empty_mask.sum())
        empty_pct = round((empty_count / total_rows) * 100, 1)
        if empty_pct > 60.0:
            reasons.append(f"Plus de 60% de valeurs vides ({empty_pct}%)")

    non_empty = series.dropna()
    if pd.api.types.is_string_dtype(series.dtype) or pd.api.types.is_object_dtype(series.dtype):
        non_empty = non_empty[~non_empty.map(lambda v: isinstance(v, str) and v.strip() == "")]
    unique_count = int(non_empty.nunique())
    if unique_count == 1:
        sole_val = str(non_empty.iloc[0])
        if len(sole_val) > 24:
            sole_val = sole_val[:24] + "…"
        reasons.append(f"Une seule valeur unique ({sole_val})")

    return reasons


def drop_columns_from_df(
    df: pd.DataFrame, columns_to_drop: List[str]
) -> Tuple[pd.DataFrame, List[str]]:
    existing = [c for c in columns_to_drop if c in df.columns]
    if not existing:
        return df.copy(), []
    return df.drop(columns=existing), existing


def get_general_info(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Compute df.info() raw output, per-column non-null/null counts, dtypes,
    and drop suggestions using the same backend logic as ProjetModsim etape1.py.
    """
    info_buffer = io.StringIO()
    df.info(buf=info_buffer)
    info_text = info_buffer.getvalue()

    info_rows: List[Dict[str, Any]] = []
    drop_suggestions: List[Dict[str, Any]] = []
    total_rows = int(df.shape[0])

    for idx, col in enumerate(df.columns):
        col_str = str(col)
        series = df[col]
        non_null = int(series.notnull().sum())
        null_count = total_rows - non_null
        drop_reasons = _evaluate_drop_reasons(col_str, series, total_rows)
        suggest_drop = len(drop_reasons) > 0

        if suggest_drop:
            drop_suggestions.append(
                {
                    "column": col_str,
                    "reasons": drop_reasons,
                }
            )

        info_rows.append(
            {
                "index": idx,
                "column": col_str,
                "non_null_count": non_null,
                "null_count": null_count,
                "null_pct": round((null_count / total_rows) * 100, 2) if total_rows > 0 else 0.0,
                "dtype": str(series.dtype),
                "suggest_drop": suggest_drop,
                "drop_reasons": drop_reasons,
            }
        )

    return {
        "raw": info_text,
        "columns": info_rows,
        "drop_suggestions": drop_suggestions,
    }
