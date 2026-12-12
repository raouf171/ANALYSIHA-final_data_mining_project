from typing import Any, Dict, List, Tuple

import pandas as pd


def apply_train_only_imputation(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    numeric_cols: List[str],
    categorical_cols: List[str],
    numeric_strategy: str = "Median",
    categorical_strategy: str = "Most frequent (Mode)",
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, List[Dict[str, Any]]]:
    """
    Compute imputation statistics (median/mean for numerical, mode for categorical)
    strictly on X_train and replace NaN values in BOTH X_train and X_test using those
    train-only statistics to prevent data leakage.
    """
    X_tr = X_train.copy()
    X_te = X_test.copy()
    y_tr = y_train.copy()
    y_te = y_test.copy()

    report: List[Dict[str, Any]] = []

    num_present = [c for c in numeric_cols if c in X_tr.columns]
    cat_present = [c for c in categorical_cols if c in X_tr.columns]

    # 1. Numerical columns
    if numeric_strategy == "Remove rows":
        if num_present:
            train_mask = X_tr[num_present].notna().all(axis=1)
            test_mask = X_te[num_present].notna().all(axis=1)
            tr_dropped = int((~train_mask).sum())
            te_dropped = int((~test_mask).sum())
            X_tr = X_tr.loc[train_mask]
            y_tr = y_tr.loc[train_mask]
            X_te = X_te.loc[test_mask]
            y_te = y_te.loc[test_mask]
            if tr_dropped > 0 or te_dropped > 0:
                report.append(
                    {
                        "Column": ", ".join(num_present),
                        "Type": "Numerical",
                        "Strategy": "Remove rows",
                        "Train Fill Value": "—",
                        "Train NaNs Replaced / Rows Removed": tr_dropped,
                        "Test NaNs Replaced / Rows Removed": te_dropped,
                    }
                )
    else:
        for col in num_present:
            tr_nans = int(X_tr[col].isna().sum())
            te_nans = int(X_te[col].isna().sum())
            if tr_nans == 0 and te_nans == 0:
                continue

            if numeric_strategy == "Mean":
                fill_val = X_tr[col].mean()
            else:
                fill_val = X_tr[col].median()

            if pd.isna(fill_val):
                continue

            # Preserve integer dtype cleanly if column is nullable Int64 and fill_val is whole
            if pd.api.types.is_integer_dtype(X_tr[col].dtype):
                if float(fill_val).is_integer():
                    fill_val_cast: Any = int(fill_val)
                else:
                    X_tr[col] = X_tr[col].astype("float64")
                    X_te[col] = X_te[col].astype("float64")
                    fill_val_cast = float(fill_val)
            else:
                fill_val_cast = float(fill_val)

            X_tr[col] = X_tr[col].fillna(fill_val_cast)
            X_te[col] = X_te[col].fillna(fill_val_cast)

            report.append(
                {
                    "Column": col,
                    "Type": "Numerical",
                    "Strategy": numeric_strategy,
                    "Train Fill Value": round(float(fill_val), 4),
                    "Train NaNs Replaced / Rows Removed": tr_nans,
                    "Test NaNs Replaced / Rows Removed": te_nans,
                }
            )

    # 2. Categorical columns
    if categorical_strategy == "Remove rows":
        if cat_present:
            train_mask = X_tr[cat_present].notna().all(axis=1)
            test_mask = X_te[cat_present].notna().all(axis=1)
            tr_dropped = int((~train_mask).sum())
            te_dropped = int((~test_mask).sum())
            X_tr = X_tr.loc[train_mask]
            y_tr = y_tr.loc[train_mask]
            X_te = X_te.loc[test_mask]
            y_te = y_te.loc[test_mask]
            if tr_dropped > 0 or te_dropped > 0:
                report.append(
                    {
                        "Column": ", ".join(cat_present),
                        "Type": "Categorical",
                        "Strategy": "Remove rows",
                        "Train Fill Value": "—",
                        "Train NaNs Replaced / Rows Removed": tr_dropped,
                        "Test NaNs Replaced / Rows Removed": te_dropped,
                    }
                )
    else:
        for col in cat_present:
            tr_nans = int(X_tr[col].isna().sum())
            te_nans = int(X_te[col].isna().sum())
            if tr_nans == 0 and te_nans == 0:
                continue

            mode_series = X_tr[col].mode(dropna=True)
            if mode_series.empty:
                continue

            fill_val = mode_series.iloc[0]

            # If CategoricalDtype, ensure fill_val is in categories of X_te too
            if isinstance(X_te[col].dtype, pd.CategoricalDtype):
                if fill_val not in X_te[col].cat.categories:
                    X_te[col] = X_te[col].cat.add_categories([fill_val])

            X_tr[col] = X_tr[col].fillna(fill_val)
            X_te[col] = X_te[col].fillna(fill_val)

            report.append(
                {
                    "Column": col,
                    "Type": "Categorical",
                    "Strategy": "Most frequent (Mode)",
                    "Train Fill Value": str(fill_val),
                    "Train NaNs Replaced / Rows Removed": tr_nans,
                    "Test NaNs Replaced / Rows Removed": te_nans,
                }
            )

    return X_tr, X_te, y_tr, y_te, report
