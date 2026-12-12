
import streamlit as st
from modules.data_loader import load_dataset
from modules.navigation import render_page_nav

st.set_page_config(
    page_title="Data Mining Project",
    layout="wide"
)

st.title(" Data Mining project")

st.markdown("""
### Welcome to our data mining project presented by raouf , oussama and koussai 

An interactive application for:
- Data Importation
- Data Exploration
- Data Preprocessing
- Classification
- Model Evaluation
- Prediction
""")

st.divider()

if "show_uploader" not in st.session_state:
    st.session_state["show_uploader"] = False

with st.container(border=True):
    info_col, btn_col = st.columns([4, 1], vertical_alignment="center")

    with info_col:
        st.markdown("ℹ️ **Upload a dataset to start your Data Mining workflow !**")

    with btn_col:
        if st.button("Upload Data", type="primary", use_container_width=True):
            st.session_state["show_uploader"] = not st.session_state["show_uploader"]

    if st.session_state["show_uploader"]:
        st.divider()
        st.markdown(
            "We accept only **3 formats**: **CSV** (`.csv`), **Excel** (`.xlsx`, `.xls`), and **ARFF** (`.arff`)."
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
                st.session_state["show_uploader"] = False
                st.switch_page("pages/2_Data_Exploration.py")
            except Exception as e:
                st.error(str(e))

st.subheader("Project Overview")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Classification Algorithms", "4")

with col2:
    st.metric("Supported Formats", "3")

with col3:
    st.metric("Main Modules", "6")

render_page_nav(
    next_page="pages/2_Data_Exploration.py",
    next_label="Data Exploration",
)
