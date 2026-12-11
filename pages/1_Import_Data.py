
import streamlit as st
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from modules.data_loader import load_dataset

st.title("📂 Import Dataset")

st.write(
    "Upload your dataset in CSV, Excel or ARFF format."
)

uploaded_file = st.file_uploader(
    "Choose a dataset",
    type=["csv", "xlsx", "xls", "arff"]
)

if uploaded_file is not None:

    try:
        df = load_dataset(uploaded_file)
        st.session_state["df"] = df.copy()
        st.session_state["dataset_name"] = uploaded_file.name

        st.success("Dataset imported successfully!")

        st.subheader("Les 5 premiers lignes du dataset (df.head())")
        st.dataframe(df.head(), use_container_width=True)

        st.subheader("Dataset Information")

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric("Rows", df.shape[0])

        with col2:
            st.metric("Columns", df.shape[1])

        with col3:
            st.metric("Missing Values", int(df.isnull().sum().sum()))

        st.subheader("Column Types")
        st.dataframe(
            df.dtypes.astype(str).rename("Data Type"),
            use_container_width=True
        )

        st.subheader("Statistical Description")
        st.dataframe(
            df.describe(include="all").T,
            use_container_width=True
        )

    except Exception as e:
        st.error(str(e))
