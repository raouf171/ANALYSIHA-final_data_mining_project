
import streamlit as st
import pandas as pd
import numpy as np
import math

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder


st.title("Data Separation & Preprocessing")

# =====================================
# 0. CHECK DATASET
# =====================================

if "df" not in st.session_state:
    st.warning("Please import a dataset first.")
    st.stop()

data = st.session_state["df"].copy()

if data.empty or len(data.columns) < 2:
    st.error("Dataset must contain at least one feature and one target.")
    st.stop()

st.header("1. Select Target Attribute")

target_col = st.selectbox(
    "Choose the target column:",
    data.columns.tolist()
)

if st.button("Split Dataset (80/20)"):

    # Clear previous results to avoid displaying stale data
    result_keys = [
        "X_train", "X_test", "y_train", "y_test",
        "X_train_scaled", "X_test_scaled",
        "preprocessor", "split_target",
        "duplicate_cols", "high_corr_cols",
        "numeric_cols", "categorical_cols"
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
        # 3. REMOVE EXACT DUPLICATE ATTRIBUTES
        # =====================================

        duplicate_cols = X_train.columns[
            X_train.T.duplicated()
        ].tolist()

        X_train = X_train.drop(columns=duplicate_cols)
        X_test = X_test.drop(columns=duplicate_cols)

        # =====================================
        # 4. REMOVE HIGHLY CORRELATED ATTRIBUTES
        # =====================================

        numeric_features = X_train.select_dtypes(
            include="number"
        ).columns.tolist()

        correlation_matrix = X_train[numeric_features].corr().abs()

        threshold = 0.95
        high_corr_set = set()

        columns = correlation_matrix.columns.tolist()

        # Compare each pair once
        for i in range(len(columns)):
            for j in range(i + 1, len(columns)):

                correlation = correlation_matrix.iloc[i, j]

                if correlation > threshold:
                    high_corr_set.add(columns[j])

        # Preserve original column order
        high_corr_cols = [
            col for col in columns
            if col in high_corr_set
        ]

        X_train = X_train.drop(columns=high_corr_cols)
        X_test = X_test.drop(columns=high_corr_cols)

        if X_train.shape[1] == 0:
            raise ValueError(
                "All features were removed. Check your dataset."
            )

        # =====================================
        # 5. DETECT FEATURE TYPES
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
        # 6. NUMERICAL PREPROCESSING
        # =====================================

        numeric_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ])

        # =====================================
        # 7. CATEGORICAL PREPROCESSING
        # =====================================

        categorical_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False
            ))
        ])

        # =====================================
        # 8. COMBINE PREPROCESSING
        # =====================================

        transformers = []

        if numeric_cols:
            transformers.append(
                ("numeric", numeric_pipeline, numeric_cols)
            )

        if categorical_cols:
            transformers.append(
                ("categorical", categorical_pipeline, categorical_cols)
            )

        preprocessor = ColumnTransformer(
            transformers=transformers,
            remainder="drop"
        )

        # =====================================
        # 9. FIT TRAIN / TRANSFORM TEST
        # =====================================

        X_train_processed = preprocessor.fit_transform(X_train)

        X_test_processed = preprocessor.transform(X_test)

        feature_names = preprocessor.get_feature_names_out()

        X_train_processed = pd.DataFrame(
            X_train_processed,
            columns=feature_names,
            index=X_train.index
        )

        X_test_processed = pd.DataFrame(
            X_test_processed,
            columns=feature_names,
            index=X_test.index
        )

        # Check feature consistency
        if list(X_train_processed.columns) != list(X_test_processed.columns):
            raise ValueError(
                "Training and testing feature columns do not match."
            )

        # =====================================
        # 10. SAVE RESULTS
        # =====================================

        st.session_state["X_train"] = X_train
        st.session_state["X_test"] = X_test

        st.session_state["y_train"] = y_train
        st.session_state["y_test"] = y_test

        st.session_state["X_train_scaled"] = X_train_processed
        st.session_state["X_test_scaled"] = X_test_processed

        st.session_state["preprocessor"] = preprocessor

        st.session_state["duplicate_cols"] = duplicate_cols
        st.session_state["high_corr_cols"] = high_corr_cols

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
# 11. DISPLAY RESULTS
# =====================================

if st.session_state.get("split_target") == target_col:

    X_train = st.session_state["X_train"]
    X_test = st.session_state["X_test"]

    y_train = st.session_state["y_train"]
    y_test = st.session_state["y_test"]

    st.header("2. Train / Test Distribution")

    col1, col2 = st.columns(2)

    col1.metric("Training samples", len(X_train))
    col2.metric("Testing samples", len(X_test))

    st.write("Training dimensions:", X_train.shape)
    st.write("Testing dimensions:", X_test.shape)

    # =====================================
    # REDUNDANT ATTRIBUTES
    # =====================================

    st.header("3. Redundant Attribute Removal")

    st.write(
        "Exact duplicate columns removed:",
        st.session_state["duplicate_cols"]
    )

    st.write(
        "Highly correlated columns removed:",
        st.session_state["high_corr_cols"]
    )

    # =====================================
    # FEATURE TYPES
    # =====================================

    st.header("4. Feature Types")

    st.write(
        "Numerical features:",
        st.session_state["numeric_cols"]
    )

    st.write(
        "Categorical features:",
        st.session_state["categorical_cols"]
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

    