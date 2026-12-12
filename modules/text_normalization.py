import re
from typing import Any, Dict, List, Tuple

import pandas as pd

_MULTI_SPACE_RE = re.compile(r"\s+")


def _normalize_text_value(val: str) -> str:
    """Trim leading/trailing spaces, collapse extra internal spaces, and convert to lowercase."""
    return _MULTI_SPACE_RE.sub(" ", val.strip()).lower()


def _is_text_or_cat_series(series: pd.Series) -> bool:
    dtype = series.dtype
    return (
        pd.api.types.is_string_dtype(dtype)
        or pd.api.types.is_object_dtype(dtype)
        or isinstance(dtype, pd.CategoricalDtype)
    )


def preview_lowercase_strings(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Inspect all string / object / category columns to see if values are already
    normalized (lowercase + no extra spaces) and report which values would be modified.
    """
    columns_report: List[Dict[str, Any]] = []
    total_modified = 0

    for col in df.columns:
        series = df[col]
        if not _is_text_or_cat_series(series):
            continue

        modified_count = 0
        total_non_null = 0
        samples: List[Dict[str, Any]] = []

        for idx, val in series.items():
            if val is None or pd.isna(val):
                continue
            if not isinstance(val, str):
                continue
            total_non_null += 1
            normalized = _normalize_text_value(val)
            if normalized != val:
                modified_count += 1
                if len(samples) < 15:
                    samples.append(
                        {
                            "row": int(idx),
                            "before": val,
                            "after": normalized,
                        }
                    )

        total_modified += modified_count
        columns_report.append(
            {
                "column": str(col),
                "dtype": str(series.dtype),
                "total_non_null": total_non_null,
                "modified_count": modified_count,
                "already_lowercase": modified_count == 0,
                "samples": samples,
            }
        )

    return {
        "all_lowercase": total_modified == 0,
        "total_modified_cells": total_modified,
        "text_columns_count": len(columns_report),
        "columns": columns_report,
    }


def apply_lowercase_strings(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Trim/collapse extra spaces and convert all string / object / category columns to lowercase."""
    report = preview_lowercase_strings(df)
    cleaned_df = df.copy()

    for col_info in report["columns"]:
        col = col_info["column"]
        if col_info["modified_count"] == 0:
            continue

        series = cleaned_df[col]
        if isinstance(series.dtype, pd.CategoricalDtype):
            cleaned_df[col] = (
                series.astype("string")
                .str.strip()
                .str.replace(r"\s+", " ", regex=True)
                .str.lower()
                .astype("category")
            )
        elif pd.api.types.is_string_dtype(series.dtype):
            cleaned_df[col] = (
                series.str.strip()
                .str.replace(r"\s+", " ", regex=True)
                .str.lower()
            )
        else:
            cleaned_df[col] = series.map(
                lambda v: _normalize_text_value(v) if isinstance(v, str) else v
            )

    return cleaned_df, report
