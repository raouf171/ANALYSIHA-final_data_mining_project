
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt # graphiques


st.title("🧹 Data Preprocessing")

# 1. LOAD DATASET

if "df" not in st.session_state:
    st.warning("Please import a dataset first.")
    st.stop()

    

# Initialize processed dataset
if "df_processed" not in st.session_state:
    st.session_state["df_processed"] = st.session_state["df"].copy()

df = st.session_state["df_processed"]



st.subheader("Column Data Types")

dtype_info = pd.DataFrame({
    "Column": df.columns,
    "Data Type": df.dtypes.astype(str).values,
    "Unique Values": [
        df[col].nunique() for col in df.columns
    ],
    "Examples": [
        df[col].dropna().unique()[:5].tolist()
        for col in df.columns
    ]
})

st.dataframe(dtype_info, use_container_width=True)



st.info("All operations are applied to a copy of the original dataset.")

# 2. CURRENT DATASET INFORMATION

st.header("1. Current Dataset")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Rows", df.shape[0])

with col2:
    st.metric("Columns", df.shape[1])

with col3:
    st.metric("Missing Values", int(df.isnull().sum().sum()))

st.dataframe(df.head(10), use_container_width=True)

# 3. MISSING VALUES

st.header("2. Missing Values Treatment")

missing = df.isnull().sum()
missing = missing[missing > 0]

if missing.empty:
    st.success("No missing values found.")
else:

    st.write("Missing values per attribute:")

    st.dataframe(
        missing.rename("Missing Values"),
        use_container_width=True
    )

    st.subheader("Choose an imputation method")

    numeric_cols = df.select_dtypes(
        include=np.number
    ).columns.tolist()

    categorical_cols = df.select_dtypes(
        include=["object", "category", "bool"]
    ).columns.tolist()

    col1, col2 = st.columns(2)

    with col1:
        numeric_strategy = st.selectbox(
            "Numerical attributes",
            ["Median", "Mean", "Remove rows"]
        )

    with col2:
        categorical_strategy = st.selectbox(
            "Categorical attributes",
            ["Most frequent (Mode)", "Remove rows"]
        )

if st.button("Apply Missing Values Treatment"):

    new_df = df.copy()

    # Remove rows only for the selected attribute types
    if numeric_strategy == "Remove rows":
        new_df = new_df.dropna(subset=numeric_cols)

    if categorical_strategy == "Remove rows":
        new_df = new_df.dropna(subset=categorical_cols)

    # Impute numerical attributes independently
    if numeric_strategy != "Remove rows":
        for c in numeric_cols:
            if new_df[c].isnull().any():
                strategy = (
                    "median" if numeric_strategy == "Median"
                    else "mean"
                )

                new_df[c] = new_df[c].fillna(
                    new_df[c].agg(strategy)
                )

    # Impute categorical attributes independently
    if categorical_strategy != "Remove rows":
        for c in categorical_cols:
            if new_df[c].isnull().any():
                mode = new_df[c].mode()

                if not mode.empty:
                    new_df[c] = new_df[c].fillna(mode[0])

    st.session_state["df_processed"] = new_df

    st.success("Missing values treatment applied!")
    st.rerun()




# 4. DUPLICATE REMOVAL


st.header("3. Duplicate Detection")

duplicate_count = int(df.duplicated().sum())

st.metric("Duplicate Rows", duplicate_count)

if duplicate_count > 0:

    if st.button("Remove Duplicate Rows"):

        new_df = df.drop_duplicates().copy()

        st.session_state["df_processed"] = new_df

        st.success(
            f"{duplicate_count} duplicate rows removed."
        )

        st.rerun()

else:
    st.success("No duplicate rows found.")





# =====================================
# 5. CATEGORICAL ENCODING
# =====================================

st.header("4. Categorical Encoding")

cat_cols = df.select_dtypes(
    include=["object", "category", "bool"]
).columns.tolist()


# Normalize categorical text values
st.subheader("Category Normalization")

st.write(
    "Standardize categorical text by removing "
    "extra spaces and converting text to lowercase."
)

text_cat_cols = [
    col for col in df.columns
    if df[col].dtype == "object"
    or pd.api.types.is_string_dtype(df[col])
    or isinstance(df[col].dtype, pd.CategoricalDtype)
]

st.write("Detected text columns:", text_cat_cols)

if text_cat_cols:

    if st.button("Normalize Categorical Values", key="normalize_btn"):

        new_df = st.session_state["df_processed"].copy()

        for col in text_cat_cols:
            new_df[col] = (
                new_df[col]
                .astype("string")
                .str.strip()
                .str.lower()
            )

        st.session_state["df_processed"] = new_df

        st.success("Normalization completed!")

        st.dataframe(new_df.head(10))

else:
    st.warning("No categorical text columns detected.")





    # =====================================
# CATEGORICAL ENCODING METHODS
# =====================================

st.subheader("Choose an Encoding Method")

encoding_cols = list(dict.fromkeys(
    text_cat_cols +
    df.select_dtypes(include=["bool"]).columns.tolist()
))

if encoding_cols:

    selected_col = st.selectbox(
        "Select a categorical attribute",
        encoding_cols,
        key="encoding_column"
    )

    encoding_method = st.radio(
        "Choose encoding method",
        ["Ordinal Encoding", "One-Hot Encoding"]
    )

    # ORDINAL ENCODING
    if encoding_method == "Ordinal Encoding":

        st.write("Define the order from lowest to highest.")

        categories = df[selected_col].dropna().unique().tolist()

        ordered_categories = st.multiselect(
            "Order categories",
            options=categories,
            default=categories,
            key="ordinal_categories"
        )

        if st.button("Apply Ordinal Encoding"):

            if len(ordered_categories) != len(categories):
                st.error("Please include every category exactly once.")

            else:
                new_df = df.copy()

                mapping = {
                    category: index
                    for index, category in enumerate(ordered_categories)
                }

                new_df[selected_col] = new_df[selected_col].map(mapping)

                st.session_state["df_processed"] = new_df

                st.success("Ordinal Encoding applied!")
                st.write("Encoding mapping:", mapping)

    # ONE-HOT ENCODING
    else:

        st.write("Create a separate binary column for each category.")

        if st.button("Apply One-Hot Encoding"):

            new_df = pd.get_dummies(
                df,
                columns=[selected_col],
                dtype=int
            )

            st.session_state["df_processed"] = new_df

            st.success("One-Hot Encoding applied!")

else:
    st.info("No categorical attributes available for encoding.")






    # =====================================
# OUTLIER DETECTION
# =====================================

st.header("5. Outlier Detection")

numeric_cols = df.select_dtypes(
    include=np.number
).columns.tolist()

# Exclude binary columns
numeric_cols = [
    col for col in numeric_cols
    if df[col].nunique() > 2
]

if numeric_cols:

    selected_col = st.selectbox(
        "Select a numerical attribute",
        numeric_cols,
        key="outlier_column"
    )

    Q1 = df[selected_col].quantile(0.25)
    Q3 = df[selected_col].quantile(0.75)

    IQR = Q3 - Q1

    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR

    outliers = df[
        (df[selected_col] < lower_bound) |
        (df[selected_col] > upper_bound)
    ]

    col1, col2, col3 = st.columns(3)

    col1.metric("Lower Bound", round(lower_bound, 2))
    col2.metric("Upper Bound", round(upper_bound, 2))
    col3.metric("Outliers", len(outliers))

    fig, ax = plt.subplots(figsize=(10, 3))

    ax.boxplot(df[selected_col].dropna(), vert=False)

    ax.set_title(f"Boxplot of {selected_col}")

    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Detected Outliers")
    st.dataframe(outliers, use_container_width=True)

else:
    st.info("No suitable numerical attributes available.")

st.subheader("Outlier Treatment")

treatment_method = st.radio(
    "Choose a treatment method",
    ["Remove Outlier Rows", "Cap Outliers"]
)

if st.button("Apply Outlier Treatment"):

    new_df = st.session_state["df_processed"].copy()

    if treatment_method == "Remove Outlier Rows":

        new_df = new_df[
            (new_df[selected_col] >= lower_bound) &
            (new_df[selected_col] <= upper_bound)
        ]

    else:

        new_df[selected_col] = new_df[selected_col].clip(
            lower=lower_bound,
            upper=upper_bound
        )

    st.session_state["df_processed"] = new_df

    st.success("Outlier treatment applied successfully!")

    st.rerun()






# =====================================
# FINAL PROCESSED DATASET
# =====================================

st.header("6. Final Processed Dataset")

st.write("Dataset after applying preprocessing techniques.")

st.dataframe(
    st.session_state["df_processed"],
    use_container_width=True
)

col1, col2 = st.columns(2)

col1.metric(
    "Final Rows",
    st.session_state["df_processed"].shape[0]
)

col2.metric(
    "Final Columns",
    st.session_state["df_processed"].shape[1]
)

st.download_button(
    label="Download Processed Dataset",
    data=st.session_state["df_processed"].to_csv(index=False).encode("utf-8"),
    file_name="processed_dataset.csv",
    mime="text/csv"
)





# 5. RESET DATASET

st.divider()

st.subheader("Reset Preprocessing")

if st.button("Reset to Original Dataset"):

    st.session_state["df_processed"] = (
        st.session_state["df"].copy()
    )

    st.success("Dataset restored to its original state.")

    st.rerun()

# =====================================
# 6. FINAL DATASET
# =====================================

st.divider()

st.header("4. Processed Dataset")

df = st.session_state["df_processed"]

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Rows", df.shape[0])

with col2:
    st.metric("Columns", df.shape[1])

with col3:
    st.metric("Remaining Missing Values", int(df.isnull().sum().sum()))

st.dataframe(df.head(10), use_container_width=True)
