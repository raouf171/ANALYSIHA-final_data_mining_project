
import streamlit as st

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

st.info(
    " Upload a dataset to start your Data Mining workflow !"
)

st.subheader("Project Overview")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Classification Algorithms", "4")

with col2:
    st.metric("Supported Formats", "3")

with col3:
    st.metric("Main Modules", "6")
