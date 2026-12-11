import math
import re
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from modules.dictionaries import (
    compile_unit_patterns,
    load_column_units,
    load_righttype,
    lookup_dictionary,
    normalize_column_name,
    resolve_canonical_unit,
    strip_accents,
)

SUPPORTED_TYPES = ("float", "int", "string", "category", "bool", "datetime")

NULL_LIKE_TOKENS = {
    "",
    "null",
    "none",
    "nan",
    "na",
    "n/a",
    "n.a.",
    "n.a",
    "-",
    "--",
    "---",
    "?",
    "??",
    "unknown",
    "unk",
    "missing",
    "undefined",
    "nil",
    "inconnu",
    "inconnue",
    "nd",
    "n.d.",
    "aucun",
    "aucune",
    "vide",
    "not available",
    "non disponible",
    "#n/a",
    "#value!",
    "#ref!",
    "#div/0!",
    "#null!",
}

BOOL_TRUE_TOKENS = {"true", "yes", "oui", "vrai", "1", "y", "o", "t"}
BOOL_FALSE_TOKENS = {"false", "no", "non", "faux", "0", "n", "f"}

# Strictly the 5 enclosing wrapper pairs for string -> number conversions
WRAPPER_PAIRS: Tuple[Tuple[str, str, str], ...] = (
    ("'", "'", "'...'"),
    ('"', '"', '"..."'),
    ("(", ")", "(...)"),
    ("{", "}", "{...}"),
    ("[", "]", "[...]"),
)


def _strip_wrappers_value(val: Any) -> Tuple[Any, List[str], bool]:
    """
    Iteratively strip matching outer wrapper pairs ('...', "...", (...), {...}, [...])
    and trim inner whitespace. Example: "' 50 '" -> ("50", ["'...'"], True).
    """
    if val is None or isinstance(val, (int, float, bool)):
        return val, [], False
    try:
        if pd.isna(val):
            return val, [], False
    except (TypeError, ValueError):
        pass

    s = str(val).strip()
    if len(s) < 2:
        return val, [], False

    removed_labels: List[str] = []
    changed = True
    while changed and len(s) >= 2:
        changed = False
        for open_ch, close_ch, label in WRAPPER_PAIRS:
            if s.startswith(open_ch) and s.endswith(close_ch):
                inner = s[1:-1].strip()
                if inner != s:
                    s = inner
                    removed_labels.append(label)
                    changed = True
                    break

    if not removed_labels:
        return val, [], False
    return s, removed_labels, True


def _detect_wrappers(series: pd.Series) -> Dict[str, int]:
    """Return { wrapper_label: count } for any of the 5 wrapper pairs found in series."""
    counts: Counter[str] = Counter()
    for val in series.dropna().tolist():
        _, labels, was_modified = _strip_wrappers_value(val)
        if was_modified:
            for lbl in labels:
                counts[lbl] += 1
    return dict(counts)


def _apply_wrapper_strip_series(
    series: pd.Series, target_type: str, strip_wrappers: bool
) -> Tuple[pd.Series, int, Dict[str, int]]:
    if not strip_wrappers or target_type not in ("int", "float"):
        return series.copy(), 0, {}

    new_vals: List[Any] = []
    stripped_count = 0
    wrapper_counts: Counter[str] = Counter()

    for val in series.tolist():
        new_val, labels, was_modified = _strip_wrappers_value(val)
        if was_modified:
            stripped_count += 1
            for lbl in labels:
                wrapper_counts[lbl] += 1
            new_vals.append(new_val)
        else:
            new_vals.append(val)

    return (
        pd.Series(new_vals, index=series.index, name=series.name),
        stripped_count,
        dict(wrapper_counts),
    )


def is_null_like(val: Any) -> bool:
    if val is None:
        return True
    if isinstance(val, float) and (math.isnan(val) or math.isinf(val)):
        return True
    try:
        if pd.isna(val):
            return True
    except (TypeError, ValueError):
        pass
    s = strip_accents(str(val).strip()).lower()
    return s in NULL_LIKE_TOKENS


def parse_number_string(raw: Any) -> Optional[float]:
    """
    Parse a numeric string handling spaces/apostrophes as thousands separators
    and comma/dot decimals cleanly.
    """
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)):
        f = float(raw)
        return None if (math.isnan(f) or math.isinf(f)) else f

    s = str(raw).strip()
    if not s:
        return None
    s = re.sub(r"[\s\u00A0\u202F]", "", s)
    s = re.sub(r"(?<=\d)['’](?=\d)", "", s)

    if not re.match(r"^[+-]?[\d.,]+$", s):
        return None

    has_comma = "," in s
    has_dot = "." in s

    if has_comma and has_dot:
        if s.rfind(",") > s.rfind("."):
            s = s.replace(".", "").replace(",", ".")
        else:
            s = s.replace(",", "")
    elif has_comma:
        parts = s.split(",")
        if len(parts) == 2 and len(parts[1]) == 3 and 1 <= len(parts[0].lstrip("+-")) <= 3:
            s = s.replace(",", "")
        elif len(parts) > 2:
            s = s.replace(",", "")
        else:
            s = s.replace(",", ".")

    try:
        val = float(s)
        return None if (math.isnan(val) or math.isinf(val)) else val
    except ValueError:
        return None


def _current_semantic_type(series: pd.Series) -> str:
    dtype = series.dtype
    if pd.api.types.is_bool_dtype(dtype):
        return "bool"
    if pd.api.types.is_integer_dtype(dtype):
        return "int"
    if pd.api.types.is_float_dtype(dtype):
        return "float"
    if pd.api.types.is_datetime64_any_dtype(dtype):
        return "datetime"
    if isinstance(dtype, pd.CategoricalDtype):
        return "category"
    return "string"


def _strip_unit_value(val: Any, category: str) -> Tuple[Any, Optional[str], bool]:
    """
    Attempt to strip a unit of `category` from `val`.
    Returns (new_value, canonical_unit_or_None, was_stripped).
    """
    if val is None or isinstance(val, (int, float, bool)):
        return val, None, False
    try:
        if pd.isna(val):
            return val, None, False
    except (TypeError, ValueError):
        pass

    s = str(val).strip()
    if not s:
        return val, None, False

    patterns = compile_unit_patterns()
    pat = patterns.get(category)
    if not pat:
        return val, None, False

    m = pat.match(s)
    if not m:
        return val, None, False

    num_str = m.group("num1") or m.group("num2")
    unit_raw = m.group("pre") or m.group("post")
    parsed = parse_number_string(num_str)
    if parsed is None:
        return val, None, False

    canonical = resolve_canonical_unit(category, unit_raw)
    if parsed.is_integer():
        return str(int(parsed)), canonical, True
    return str(parsed), canonical, True


def _detect_best_unit_category_from_values(series: pd.Series) -> Tuple[Optional[str], float]:
    """
    Fallback for numeric target columns not in column_units.json:
    Try all unit categories; return the best one if >= 60% of non-null values match.
    """
    non_null = [v for v in series.dropna().tolist() if not is_null_like(v)]
    if not non_null:
        return None, 0.0

    sample = non_null[:200]
    patterns = compile_unit_patterns()
    best_cat: Optional[str] = None
    best_ratio = 0.0

    for cat, pat in patterns.items():
        hits = 0
        for v in sample:
            if isinstance(v, (int, float, bool)):
                continue
            m = pat.match(str(v).strip())
            if m:
                num_str = m.group("num1") or m.group("num2")
                if parse_number_string(num_str) is not None:
                    hits += 1
        ratio = hits / len(sample)
        if ratio > best_ratio:
            best_ratio = ratio
            best_cat = cat

    if best_ratio >= 0.60:
        return best_cat, round(best_ratio, 3)
    return None, 0.0


def _infer_type_from_content(series: pd.Series, unit_category: Optional[str]) -> Tuple[str, float]:
    """Infer target type from non-null values when the column name is not in righttype.json."""
    non_null = [v for v in series.dropna().tolist() if not is_null_like(v)]
    if not non_null:
        return "string", 0.5

    sample = non_null[:200]
    n = len(sample)

    # 1. Check boolean
    bool_hits = sum(
        1 for v in sample
        if isinstance(v, bool)
        or strip_accents(str(v).strip()).lower() in (BOOL_TRUE_TOKENS | BOOL_FALSE_TOKENS)
    )
    if bool_hits / n >= 0.85:
        return "bool", round(bool_hits / n, 2)

    # 2. Check numeric (after stripping wrappers & units if any)
    num_hits = 0
    int_hits = 0
    for v in sample:
        candidate, _, _ = _strip_wrappers_value(v)
        if unit_category:
            candidate, _, _ = _strip_unit_value(candidate, unit_category)
        parsed = parse_number_string(candidate)
        if parsed is not None:
            num_hits += 1
            if parsed.is_integer():
                int_hits += 1

    if num_hits / n >= 0.75:
        if int_hits == num_hits:
            return "int", round(num_hits / n, 2)
        return "float", round(num_hits / n, 2)

    # 3. Check datetime
    str_sample = pd.Series([str(v).strip() for v in sample])
    parsed_dt = pd.to_datetime(str_sample, errors="coerce", dayfirst=True, format="mixed")
    dt_ratio = float(parsed_dt.notna().mean())
    if dt_ratio >= 0.75:
        return "datetime", round(dt_ratio, 2)

    # 4. Category vs string
    unique_count = len(set(str(v).strip() for v in non_null))
    if unique_count <= 20 or (len(non_null) >= 10 and unique_count / len(non_null) <= 0.3):
        return "category", 0.70

    return "string", 0.70


def suggest_types(df: pd.DataFrame) -> List[Dict[str, Any]]:
    """Stage A: Detokenize each column name, match against righttype.json and column_units.json."""
    righttype = load_righttype()
    col_units = load_column_units()
    suggestions: List[Dict[str, Any]] = []

    for col in df.columns:
        col_str = str(col)
        series = df[col]
        normalized, header_unit = normalize_column_name(col_str)
        current_dtype = str(series.dtype)
        current_semantic = _current_semantic_type(series)

        unit_cat, unit_source, unit_matched_key = lookup_dictionary(normalized, col_units)
        suggested_type, source, matched_key = lookup_dictionary(normalized, righttype)

        if source == "exact":
            confidence = 0.95
        elif source == "token":
            confidence = 0.80
        else:
            suggested_type, confidence = _infer_type_from_content(series, unit_cat)
            source = "content"
            matched_key = None

        needs_change = suggested_type != current_semantic
        if not needs_change:
            continue

        sample_values = [
            None if (v is None or (isinstance(v, float) and math.isnan(v))) else str(v)
            for v in series.dropna().head(5).tolist()
        ]

        detected_wrappers = (
            _detect_wrappers(series)
            if current_semantic == "string" and suggested_type in ("int", "float")
            else {}
        )

        suggestions.append(
            {
                "column": col_str,
                "normalized": normalized,
                "current_dtype": current_dtype,
                "current_semantic": current_semantic,
                "suggested_type": suggested_type,
                "needs_change": True,
                "source": source,
                "matched_key": matched_key,
                "confidence": confidence,
                "sample_values": sample_values,
                "unit_category": unit_cat,
                "unit_source": unit_source,
                "unit_matched_key": unit_matched_key,
                "header_unit": header_unit,
                "detected_wrappers": detected_wrappers,
            }
        )

    return suggestions


def _resolve_column_unit_category(
    col_name: str, series: pd.Series, target_type: str
) -> Tuple[Optional[str], Optional[str]]:
    """
    Resolve unit category from column_units.json or fallback content detection (>= 60%)
    for numeric target types.
    Returns (unit_category, detection_mode: 'dictionary' | 'detected' | None).
    """
    col_units = load_column_units()
    normalized, _ = normalize_column_name(col_name)
    cat, _, _ = lookup_dictionary(normalized, col_units)
    if cat:
        return cat, "dictionary"

    if target_type in ("float", "int"):
        detected_cat, _ = _detect_best_unit_category_from_values(series)
        if detected_cat:
            return detected_cat, "detected"

    return None, None


def preview_unit_stripping(
    df: pd.DataFrame, columns_spec: List[Dict[str, Any]]
) -> List[Dict[str, Any]]:
    """Stage B: Preview wrapper removal ('...', "...", (...), {...}, [...]) and unit stripping."""
    results: List[Dict[str, Any]] = []

    for spec in columns_spec:
        col_name = spec["name"]
        target_type = spec.get("target_type", "float")
        strip_wrappers_flag = bool(spec.get("strip_wrappers", True))
        if col_name not in df.columns:
            continue

        series = df[col_name]

        # 1. Preview wrapper removal (only for string -> int/float)
        wrapper_counts: Counter[str] = Counter()
        wrapper_samples: List[Dict[str, Any]] = []
        wrappers_stripped_count = 0

        if target_type in ("int", "float"):
            for idx, val in series.items():
                new_val, labels, was_modified = _strip_wrappers_value(val)
                if was_modified:
                    wrappers_stripped_count += 1
                    for lbl in labels:
                        wrapper_counts[lbl] += 1
                    if len(wrapper_samples) < 20:
                        wrapper_samples.append(
                            {
                                "row": int(idx),
                                "before": str(val),
                                "after": str(new_val),
                                "wrappers": labels,
                            }
                        )

        working_for_units, _, _ = _apply_wrapper_strip_series(
            series, target_type, strip_wrappers_flag
        )
        unit_cat, detection_mode = _resolve_column_unit_category(
            col_name, working_for_units, target_type
        )

        if not unit_cat:
            results.append(
                {
                    "column": col_name,
                    "target_type": target_type,
                    "unit_category": None,
                    "detection_mode": None,
                    "stripped_count": 0,
                    "unchanged_count": int(working_for_units.notna().sum()),
                    "unit_counts": {},
                    "mixed_units": False,
                    "samples": [],
                    "wrapper_counts": dict(wrapper_counts),
                    "wrappers_stripped_count": wrappers_stripped_count,
                    "wrapper_samples": wrapper_samples,
                }
            )
            continue

        unit_counts: Counter[str] = Counter()
        samples: List[Dict[str, Any]] = []
        stripped_count = 0
        unchanged_count = 0

        for idx, val in working_for_units.items():
            if val is None or (isinstance(val, float) and math.isnan(val)):
                continue
            try:
                if pd.isna(val):
                    continue
            except (TypeError, ValueError):
                pass

            new_val, canonical, was_stripped = _strip_unit_value(val, unit_cat)
            if was_stripped and canonical:
                stripped_count += 1
                unit_counts[canonical] += 1
                if len(samples) < 20:
                    samples.append(
                        {
                            "row": int(idx),
                            "before": str(val),
                            "after": str(new_val),
                            "unit": canonical,
                        }
                    )
            else:
                unchanged_count += 1

        results.append(
            {
                "column": col_name,
                "target_type": target_type,
                "unit_category": unit_cat,
                "detection_mode": detection_mode,
                "stripped_count": stripped_count,
                "unchanged_count": unchanged_count,
                "unit_counts": dict(unit_counts),
                "mixed_units": len(unit_counts) > 1,
                "samples": samples,
                "wrapper_counts": dict(wrapper_counts),
                "wrappers_stripped_count": wrappers_stripped_count,
                "wrapper_samples": wrapper_samples,
            }
        )

    return results


def _apply_unit_strip_series(
    series: pd.Series, col_name: str, target_type: str, strip_units: bool
) -> Tuple[pd.Series, int, Dict[str, int]]:
    if not strip_units:
        return series.copy(), 0, {}

    unit_cat, _ = _resolve_column_unit_category(col_name, series, target_type)
    if not unit_cat:
        return series.copy(), 0, {}

    new_vals: List[Any] = []
    stripped_count = 0
    unit_counts: Counter[str] = Counter()

    for val in series.tolist():
        new_val, canonical, was_stripped = _strip_unit_value(val, unit_cat)
        if was_stripped and canonical:
            stripped_count += 1
            unit_counts[canonical] += 1
            new_vals.append(new_val)
        else:
            new_vals.append(val)

    return pd.Series(new_vals, index=series.index, name=series.name), stripped_count, dict(unit_counts)


def _is_value_compatible(val: Any, target_type: str, dayfirst: bool = True) -> bool:
    if target_type in ("string", "category"):
        return True
    if target_type == "float":
        return parse_number_string(val) is not None
    if target_type == "int":
        parsed = parse_number_string(val)
        return parsed is not None and parsed.is_integer()
    if target_type == "bool":
        if isinstance(val, bool):
            return True
        s = strip_accents(str(val).strip()).lower()
        return s in BOOL_TRUE_TOKENS or s in BOOL_FALSE_TOKENS
    if target_type == "datetime":
        try:
            dt = pd.to_datetime(str(val).strip(), errors="coerce", dayfirst=dayfirst)
            return not pd.isna(dt)
        except Exception:
            return False
    return True


def scan_incompatible(
    df: pd.DataFrame, columns_spec: List[Dict[str, Any]], dayfirst: bool = True
) -> List[Dict[str, Any]]:
    """Stage C: After unit stripping, scan rows for null-like tokens and incompatible values."""
    results: List[Dict[str, Any]] = []
    total_rows = int(len(df))

    for spec in columns_spec:
        col_name = spec["name"]
        target_type = spec.get("target_type", "float")
        strip_wrappers_flag = bool(spec.get("strip_wrappers", True))
        strip_units_flag = bool(spec.get("strip_units", True))
        if col_name not in df.columns:
            continue

        working, _, _ = _apply_wrapper_strip_series(
            df[col_name], target_type, strip_wrappers_flag
        )
        working, _, _ = _apply_unit_strip_series(
            working, col_name, target_type, strip_units_flag
        )

        null_like_counts: Counter[str] = Counter()
        other_invalid_counts: Counter[str] = Counter()
        other_invalid_rows: Dict[str, List[int]] = {}
        already_missing = 0

        for idx, val in working.items():
            if val is None or (isinstance(val, float) and math.isnan(val)):
                already_missing += 1
                continue
            try:
                if pd.isna(val):
                    already_missing += 1
                    continue
            except (TypeError, ValueError):
                pass

            raw_str = str(val).strip()
            if is_null_like(val):
                null_like_counts[raw_str if raw_str != "" else "(empty)"] += 1
                continue

            if not _is_value_compatible(val, target_type, dayfirst=dayfirst):
                other_invalid_counts[raw_str] += 1
                row_list = other_invalid_rows.setdefault(raw_str, [])
                if len(row_list) < 5:
                    row_list.append(int(idx))

        null_like_list = [
            {"value": v, "count": int(c)}
            for v, c in null_like_counts.most_common()
        ]
        other_invalid_list = [
            {"value": v, "count": int(c), "sample_rows": other_invalid_rows[v]}
            for v, c in other_invalid_counts.most_common()
        ]

        total_invalid = sum(null_like_counts.values()) + sum(other_invalid_counts.values())
        invalid_pct = round((total_invalid / total_rows) * 100, 2) if total_rows > 0 else 0.0

        results.append(
            {
                "column": col_name,
                "target_type": target_type,
                "already_missing": already_missing,
                "null_like": null_like_list,
                "other_invalid": other_invalid_list,
                "total_invalid": int(total_invalid),
                "invalid_pct": invalid_pct,
            }
        )

    return results


def _cast_series(series: pd.Series, target_type: str, dayfirst: bool = True) -> pd.Series:
    if target_type == "float":
        vals = [
            None if is_null_like(v) else parse_number_string(v)
            for v in series.tolist()
        ]
        return pd.Series(vals, index=series.index, dtype="float64")

    if target_type == "int":
        vals: List[Any] = []
        for v in series.tolist():
            if is_null_like(v):
                vals.append(pd.NA)
            else:
                parsed = parse_number_string(v)
                if parsed is not None and parsed.is_integer():
                    vals.append(int(parsed))
                else:
                    vals.append(pd.NA)
        return pd.Series(vals, index=series.index, dtype="Int64")

    if target_type == "bool":
        vals = []
        for v in series.tolist():
            if is_null_like(v):
                vals.append(pd.NA)
            elif isinstance(v, bool):
                vals.append(v)
            else:
                s = strip_accents(str(v).strip()).lower()
                if s in BOOL_TRUE_TOKENS:
                    vals.append(True)
                elif s in BOOL_FALSE_TOKENS:
                    vals.append(False)
                else:
                    vals.append(pd.NA)
        return pd.Series(vals, index=series.index, dtype="boolean")

    if target_type == "datetime":
        cleaned = [None if is_null_like(v) else str(v).strip() for v in series.tolist()]
        return pd.to_datetime(
            pd.Series(cleaned, index=series.index),
            errors="coerce",
            dayfirst=dayfirst,
            format="mixed",
        )

    if target_type == "category":
        cleaned = [None if is_null_like(v) else str(v).strip() for v in series.tolist()]
        return pd.Series(cleaned, index=series.index, dtype="category")

    # string
    cleaned = [pd.NA if is_null_like(v) else str(v).strip() for v in series.tolist()]
    return pd.Series(cleaned, index=series.index, dtype="string")


def apply_type_corrections(
    df: pd.DataFrame, columns_spec: List[Dict[str, Any]], dayfirst: bool = True
) -> Tuple[pd.DataFrame, List[Dict[str, Any]]]:
    """
    Stage D: Replay unit stripping -> replacements/NaN -> nullable type cast.
    Returns (cleaned_df, summary_per_column).
    """
    cleaned_df = df.copy()
    summary: List[Dict[str, Any]] = []

    for spec in columns_spec:
        col_name = spec["name"]
        target_type = spec.get("target_type")
        if col_name not in cleaned_df.columns or target_type not in SUPPORTED_TYPES:
            continue

        strip_wrappers_flag = bool(spec.get("strip_wrappers", True))
        strip_units_flag = bool(spec.get("strip_units", True))
        invalid_strategy = spec.get("invalid_strategy", "nan")  # 'nan' | 'manual'
        replacements: Dict[str, Any] = spec.get("replacements") or {}

        orig_series = cleaned_df[col_name]
        dtype_before = str(orig_series.dtype)
        nan_before = int(orig_series.isna().sum())

        # 1. Strip enclosing wrappers ('...', "...", (...), {...}, [...])
        working, wrappers_stripped, _ = _apply_wrapper_strip_series(
            orig_series, target_type, strip_wrappers_flag
        )

        # 2. Strip units
        working, units_stripped, _ = _apply_unit_strip_series(
            working, col_name, target_type, strip_units_flag
        )

        # 3. Apply manual replacements or auto-NaN
        replaced_count = 0
        if invalid_strategy == "manual" and replacements:
            new_vals: List[Any] = []
            for val in working.tolist():
                if val is None or (isinstance(val, float) and math.isnan(val)):
                    new_vals.append(None)
                    continue
                try:
                    if pd.isna(val):
                        new_vals.append(None)
                        continue
                except (TypeError, ValueError):
                    pass

                raw_key = str(val).strip()
                lookup_key = raw_key if raw_key != "" else "(empty)"
                if lookup_key in replacements:
                    rep = replacements[lookup_key]
                    replaced_count += 1
                    new_vals.append(None if rep is None or rep == "" else rep)
                elif raw_key in replacements:
                    rep = replacements[raw_key]
                    replaced_count += 1
                    new_vals.append(None if rep is None or rep == "" else rep)
                else:
                    new_vals.append(val)
            working = pd.Series(new_vals, index=working.index, name=col_name)

        # 4. Cast to target nullable dtype
        casted = _cast_series(working, target_type, dayfirst=dayfirst)
        cleaned_df[col_name] = casted

        nan_after = int(casted.isna().sum())
        nan_introduced = max(0, nan_after - nan_before)

        summary.append(
            {
                "column": col_name,
                "target_type": target_type,
                "dtype_before": dtype_before,
                "dtype_after": str(casted.dtype),
                "wrappers_stripped": wrappers_stripped,
                "units_stripped": units_stripped,
                "values_replaced": replaced_count,
                "nan_before": nan_before,
                "nan_after": nan_after,
                "nan_introduced": nan_introduced,
            }
        )

    return cleaned_df, summary
