import math
import os
import sys

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from modules.missing_values import apply_train_only_imputation
from modules.navigation import render_page_nav


def _build_and_fit_preprocessor(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    numeric_cols: list,
    categorical_cols: list,
    num_imputer_strategy: str = "median",
):
    """Build ColumnTransformer, fit strictly on X_train, and transform both X_train and X_test."""
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy=num_imputer_strategy)),
        ("scaler", StandardScaler()),
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False,
        )),
    ])

    transformers = []
    if numeric_cols:
        transformers.append(("numeric", numeric_pipeline, numeric_cols))
    if categorical_cols:
        transformers.append(("categorical", categorical_pipeline, categorical_cols))

    preprocessor = ColumnTransformer(
        transformers=transformers,
        remainder="drop",
    )

    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)

    feature_names = preprocessor.get_feature_names_out()

    X_train_df = pd.DataFrame(
        X_train_processed,
        columns=feature_names,
        index=X_train.index,
    )
    X_test_df = pd.DataFrame(
        X_test_processed,
        columns=feature_names,
        index=X_test.index,
    )

    if list(X_train_df.columns) != list(X_test_df.columns):
        raise ValueError("Training and testing feature columns do not match.")

    return preprocessor, X_train_df, X_test_df


st.title("Data Separation & Preprocessing")

# =====================================
# 0. CHECK DATASET
# =====================================

if "df" not in st.session_state:
    st.warning("Please import a dataset first.")
    st.stop()

data = st.session_state.get("df_processed", st.session_state["df"]).copy()

if data.empty or len(data.columns) < 2:
    st.error("Dataset must contain at least one feature and one target.")
    st.stop()

st.header("1. Select Target Attribute")

cat_target_cols = data.select_dtypes(
    include=["object", "category", "string", "bool"]
).columns.tolist()

if not cat_target_cols:
    st.warning(
        "No categorical columns found in the dataset. Classification requires a categorical target attribute."
    )
    st.stop()

target_col = st.selectbox(
    "Choose the target column (categorical only):",
    cat_target_cols
)

if st.button("Split Dataset (80/20)"):

    # Clear previous results to avoid displaying stale data
    result_keys = [
        "X_train", "X_test", "y_train", "y_test",
        "X_train_scaled", "X_test_scaled",
        "preprocessor", "split_target",
        "numeric_cols", "categorical_cols",
        "imputation_report", "imputation_notice",
        "imputation_error",
        "knn_model", "nb_pipeline", "nb_cat_model", "nb_classes",
        "c45_model", "cart_model",
    ]

    for key in result_keys:
        st.session_state.pop(key, None)

    try:

        # =====================================
        # 1. SEPARATE FEATURES AND TARGET
        # =====================================

        X = data.drop(columns=[target_col]).copy()
        y = data[target_col].copy()

        # Convert numeric-looking text columns
        for col in X.columns:

            if (
                X[col].dtype == "object"
                or pd.api.types.is_string_dtype(X[col])
            ):

                cleaned = (
                    X[col].astype("string")
                    .str.strip()
                    .str.strip('"')
                )

                converted = pd.to_numeric(
                    cleaned,
                    errors="coerce"
                )

                if converted.notna().sum() == X[col].notna().sum():
                    X[col] = converted

        # Remove missing target values
        valid_rows = y.notna()

        X = X.loc[valid_rows]
        y = y.loc[valid_rows]

        if len(X) < 2:
            raise ValueError("Not enough valid samples.")

        if y.nunique() < 2:
            raise ValueError(
                "Classification requires at least two target classes."
            )

        # =====================================
        # 2. TRAIN / TEST SPLIT
        # =====================================

        # Check whether stratification is possible
        n_classes = y.nunique()
        n_test = math.ceil(0.20 * len(y))
        n_train = len(y) - n_test

        can_stratify = (
            y.value_counts().min() >= 2
            and n_test >= n_classes
            and n_train >= n_classes
        )

        stratify_target = y if can_stratify else None

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.20,
            random_state=42,
            stratify=stratify_target
        )

        # =====================================
        # 3. DETECT FEATURE TYPES
        # =====================================

        numeric_cols = X_train.select_dtypes(
            include="number"
        ).columns.tolist()

        categorical_cols = X_train.select_dtypes(
            include=["object", "category", "bool", "string"]
        ).columns.tolist()

        supported_cols = numeric_cols + categorical_cols

        unsupported_cols = [
            col for col in X_train.columns
            if col not in supported_cols
        ]

        if unsupported_cols:
            st.warning(
                "These unsupported columns will be excluded: "
                + ", ".join(unsupported_cols)
            )

        if not supported_cols:
            raise ValueError(
                "No supported numerical or categorical features found."
            )

        # =====================================
        # 4. FIT PREPROCESSOR ON TRAIN / TRANSFORM TEST
        # =====================================

        preprocessor, X_train_processed, X_test_processed = _build_and_fit_preprocessor(
            X_train,
            X_test,
            numeric_cols,
            categorical_cols,
            num_imputer_strategy="median",
        )

        # =====================================
        # 5. SAVE RESULTS
        # =====================================

        st.session_state["X_train"] = X_train
        st.session_state["X_test"] = X_test

        st.session_state["y_train"] = y_train
        st.session_state["y_test"] = y_test

        st.session_state["X_train_scaled"] = X_train_processed
        st.session_state["X_test_scaled"] = X_test_processed

        st.session_state["preprocessor"] = preprocessor

        st.session_state["numeric_cols"] = numeric_cols
        st.session_state["categorical_cols"] = categorical_cols

        st.session_state["split_target"] = target_col

        st.success(
            "Dataset successfully split and preprocessed!"
        )

        if not can_stratify:
            st.warning(
                "Stratification was disabled because the class "
                "distribution or dataset size does not allow it."
            )

    except (ValueError, TypeError) as e:
        st.error(f"Could not process dataset: {e}")


# =====================================
# 6. DISPLAY RESULTS
# =====================================

if st.session_state.get("split_target") == target_col:

    X_train = st.session_state["X_train"]
    X_test = st.session_state["X_test"]

    y_train = st.session_state["y_train"]
    y_test = st.session_state["y_test"]

    numeric_cols = st.session_state["numeric_cols"]
    categorical_cols = st.session_state["categorical_cols"]

    st.header("2. Train / Test Distribution")

    col1, col2 = st.columns(2)

    col1.metric("Training samples", len(X_train))
    col2.metric("Testing samples", len(X_test))

    st.write("Training dimensions:", X_train.shape)
    st.write("Testing dimensions:", X_test.shape)

    # =====================================
    # 3. MISSING VALUES TREATMENT (TRAIN-ONLY FIT)
    # =====================================

    st.header("3. Missing Values Treatment (Train-Only Fit)")
    st.caption(
        "Median / Mean (numerical) and Mode (categorical) are computed strictly on **X_train** "
        "and used to replace NaN values in both **X_train** and **X_test** to prevent data leakage."
    )

    if st.session_state.get("imputation_error"):
        st.error(st.session_state["imputation_error"])

    if st.session_state.get("imputation_notice"):
        st.success(st.session_state["imputation_notice"])

    missing_rows = []
    for col in numeric_cols + categorical_cols:
        tr_miss = int(X_train[col].isna().sum())
        te_miss = int(X_test[col].isna().sum())
        if tr_miss > 0 or te_miss > 0:
            missing_rows.append(
                {
                    "Column": col,
                    "Type": "Numerical" if col in numeric_cols else "Categorical",
                    "Missing in Train": tr_miss,
                    "Missing in Test": te_miss,
                }
            )

    if not missing_rows:
        st.success("No missing values found in training or testing sets.")
    else:
        st.write("Missing values per attribute (before imputation):")
        st.dataframe(
            pd.DataFrame(missing_rows),
            use_container_width=True,
            hide_index=True,
        )

        st.subheader("Choose an imputation method")

        imp_col1, imp_col2 = st.columns(2)
        with imp_col1:
            numeric_strategy = st.selectbox(
                "Numerical attributes",
                ["Median", "Mean", "Remove rows"],
                key="sep_numeric_strategy",
            )
        with imp_col2:
            categorical_strategy = st.selectbox(
                "Categorical attributes",
                ["Most frequent (Mode)", "Remove rows"],
                key="sep_categorical_strategy",
            )

        def _apply_imputation_callback():
            st.session_state["imputation_error"] = None
            num_strat = st.session_state.get("sep_numeric_strategy", "Median")
            cat_strat = st.session_state.get("sep_categorical_strategy", "Most frequent (Mode)")

            try:
                X_tr_new, X_te_new, y_tr_new, y_te_new, report = apply_train_only_imputation(
                    st.session_state["X_train"],
                    st.session_state["X_test"],
                    st.session_state["y_train"],
                    st.session_state["y_test"],
                    st.session_state["numeric_cols"],
                    st.session_state["categorical_cols"],
                    numeric_strategy=num_strat,
                    categorical_strategy=cat_strat,
                )

                if len(X_tr_new) < 2 or len(X_te_new) < 1:
                    raise ValueError(
                        "Removing rows left too few samples in train or test set."
                    )

                sk_num_strategy = "mean" if num_strat == "Mean" else "median"
                new_prep, X_tr_scaled, X_te_scaled = _build_and_fit_preprocessor(
                    X_tr_new,
                    X_te_new,
                    st.session_state["numeric_cols"],
                    st.session_state["categorical_cols"],
                    num_imputer_strategy=sk_num_strategy,
                )

                st.session_state["X_train"] = X_tr_new
                st.session_state["X_test"] = X_te_new
                st.session_state["y_train"] = y_tr_new
                st.session_state["y_test"] = y_te_new
                st.session_state["preprocessor"] = new_prep
                st.session_state["X_train_scaled"] = X_tr_scaled
                st.session_state["X_test_scaled"] = X_te_scaled
                st.session_state["imputation_report"] = report
                st.session_state["imputation_notice"] = (
                    "Missing values treatment applied (fitted strictly on X_train and applied to X_train & X_test)!"
                )
            except (ValueError, TypeError) as e:
                st.session_state["imputation_error"] = f"Imputation failed: {e}"

        st.button(
            "Apply Missing Values Treatment (Fit on Train Only)",
            type="primary",
            key="apply_train_only_imputation_btn",
            on_click=_apply_imputation_callback,
        )

    if st.session_state.get("imputation_report"):
        st.subheader("Applied Imputation Values (Computed on X_train Only)")
        st.dataframe(
            pd.DataFrame(st.session_state["imputation_report"]),
            use_container_width=True,
            hide_index=True,
        )

    # =====================================
    # FEATURE TYPES
    # =====================================

    st.header("4. Feature Types")

    st.write(
        "Numerical features:",
        numeric_cols
    )

    st.write(
        "Categorical features:",
        categorical_cols
    )

    # =====================================
    # PROCESSED DATA
    # =====================================

    st.header("5. Processed Training Data")

    st.dataframe(
        st.session_state["X_train_scaled"].head(),
        use_container_width=True
    )

    st.write(
        "Final training dimensions:",
        st.session_state["X_train_scaled"].shape
    )

    st.header("6. Processed Testing Data")

    st.dataframe(
        st.session_state["X_test_scaled"].head(),
        use_container_width=True
    )

    st.write(
        "Final testing dimensions:",
        st.session_state["X_test_scaled"].shape
    )

render_page_nav(
    prev_page="pages/3_Preprocessing.py",
    prev_label="Preprocessing",
    next_page="pages/5_KNN.py",
    next_label="KNN",
)
