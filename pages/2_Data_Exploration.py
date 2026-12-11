
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

st.title("🔍 Data Exploration")

if "df" not in st.session_state:
    st.warning("Please import a dataset")
    st.stop()

df = st.session_state["df"]

st.caption(f"Dataset: {st.session_state.get('dataset_name', 'Unknown')}")

# 1. DATASET OVERVIEW

st.header("1. Dataset Overview")

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric("Rows", df.shape[0])

with col2:
    st.metric("Columns", df.shape[1])

with col3:
    st.metric("Missing Values", int(df.isnull().sum().sum()))

with col4:
    st.metric("Duplicates", int(df.duplicated().sum()))

st.subheader("Dataset Preview")
st.dataframe(df.head(), use_container_width=True)

# =====================================
# 2. DESCRIPTIVE STATISTICS
# =====================================

st.header("2. Descriptive Statistics")

st.dataframe(
    df.describe().T,
    use_container_width=True
)

# 3. COLUMN TYPES

st.header("3. Attributes Information")

info = pd.DataFrame({
    "Data Type": df.dtypes.astype(str),
    "Non-Null Values": df.notnull().sum(),
    "Missing Values": df.isnull().sum(),
})

st.dataframe(info, use_container_width=True)

# 4. MISSING VALUES ANALYSIS

st.header("4. Missing Values Analysis")

missing = df.isnull().sum()
missing = missing[missing > 0]

if missing.empty:
    st.success("No missing values found.")
else:
    missing_df = pd.DataFrame({
        "Missing Values": missing,
        "Percentage (%)": (missing / len(df) * 100).round(2)
    })

    st.dataframe(missing_df)

    fig, ax = plt.subplots(figsize=(10, 4))
    missing.plot(kind="bar", ax=ax)
    ax.set_title("Missing Values per Attribute")
    ax.set_ylabel("Number of Missing Values")
    plt.xticks(rotation=45)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


# =====================================
# 5. NUMERICAL DISTRIBUTIONS
# =====================================

st.header("5. Numerical Attributes Distribution")

num_cols = df.select_dtypes(include=np.number).columns.tolist()

if num_cols:

    fig, ax = plt.subplots(figsize=(12, 8))

    df[num_cols].hist(
        figsize=(12, 8),
        bins=30
    )

    plt.tight_layout()

    st.pyplot(plt.gcf())
    plt.close()

else:
    st.info("No numerical attributes found.")


# 6. CATEGORICAL DISTRIBUTIONS
\
st.header("6. Categorical Attributes Distribution")

cat_cols = df.select_dtypes(
    include=["object", "category", "bool"]
).columns.tolist()

if cat_cols:

    selected_cat = st.selectbox(
        "Select a categorical attribute",
        cat_cols
    )

    st.subheader("Unique Values")

    st.write(df[selected_cat].value_counts(dropna=False))

    fig, ax = plt.subplots(figsize=(9, 4))

    df[selected_cat].astype(str).value_counts().head(20).plot(
        kind="bar",
        ax=ax
    )

    ax.set_title(f"Distribution of {selected_cat}")
    ax.set_ylabel("Frequency")
    plt.xticks(rotation=45)
    plt.tight_layout()

    st.pyplot(fig)
    plt.close(fig)

else:
    st.info("No categorical attributes found.")

# 7. CORRELATION MATRIX

st.header("7. Correlation Matrix")

if len(num_cols) >= 2:

    corr = df[num_cols].corr()

    fig, ax = plt.subplots(figsize=(11, 7))

    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        ax=ax
    )

    ax.set_title("Correlation Matrix")

    st.pyplot(fig)
    plt.close(fig)

else:
    st.info("At least two numerical attributes are required.")

st.success("Data exploration completed.")
