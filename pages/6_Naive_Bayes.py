import os
import sys
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from modules.mixed_nb import MixedNaiveBayesPipeline
from modules.navigation import render_page_nav
from modules.performance_table import render_performance_table
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    auc,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_curve,
)
from sklearn.preprocessing import label_binarize


st.title("Naïve Bayes — Mixed (GaussianNB + CategoricalNB)")

# --------------------------------------------------
# 1. Check Data
# --------------------------------------------------

required_keys = ["X_train", "X_test", "y_train", "y_test"]

if not all(key in st.session_state for key in required_keys):
    st.warning("Please complete Data Separation first.")
    st.stop()

X_train = st.session_state["X_train"].copy()
X_test = st.session_state["X_test"].copy()
y_train = st.session_state["y_train"].copy()
y_test = st.session_state["y_test"].copy()


# --------------------------------------------------
# 2. Detect Numerical & Categorical Attributes
# --------------------------------------------------

st.subheader("Detected Feature Types")

numeric_cols = X_train.select_dtypes(include="number").columns.tolist()

categorical_cols = [
    col for col in X_train.columns
    if (
        pd.api.types.is_object_dtype(X_train[col])
        or pd.api.types.is_string_dtype(X_train[col])
        or isinstance(X_train[col].dtype, pd.CategoricalDtype)
        or pd.api.types.is_bool_dtype(X_train[col])
    )
]

if not numeric_cols and not categorical_cols:
    st.error("No supported numerical or categorical attributes found in the training data.")
    st.stop()

if numeric_cols and categorical_cols:
    model_mode = "Mixed Naïve Bayes (GaussianNB + CategoricalNB)"
    st.info(
        "**Mixed features detected**: `GaussianNB` will model numerical columns, "
        "`CategoricalNB` will model categorical columns, and their log-likelihoods will be combined "
        "without double-counting the class prior $P(C)$."
    )
elif numeric_cols:
    model_mode = "GaussianNB"
    st.info("**Numerical features only**: using `GaussianNB`.")
else:
    model_mode = "CategoricalNB"
    st.info("**Categorical features only**: using `CategoricalNB`.")

col_info1, col_info2 = st.columns(2)
with col_info1:
    st.write(f"**Numerical attributes ({len(numeric_cols)}):**", numeric_cols)
with col_info2:
    st.write(f"**Categorical attributes ({len(categorical_cols)}):**", categorical_cols)

st.write("Training data dimensions:", X_train.shape)
st.write("Testing data dimensions:", X_test.shape)


# --------------------------------------------------
# 3. Train Naïve Bayes (Self-Contained Saved Pipeline)
# --------------------------------------------------

st.subheader(f"Train {model_mode}")

if st.button(f"Train {model_mode}", key="train_mixed_nb"):
    nb_pipeline = MixedNaiveBayesPipeline().fit(
        X_train, y_train, numeric_cols, categorical_cols
    )
    y_pred = nb_pipeline.predict(X_test)
    y_proba = nb_pipeline.predict_proba(X_test)

    st.session_state["nb_pipeline"] = nb_pipeline
    st.session_state["nb_model_mode"] = nb_pipeline.mode_label
    st.session_state["nb_gnb_model"] = nb_pipeline.gnb
    st.session_state["nb_cat_model"] = nb_pipeline.cnb
    st.session_state["nb_classes"] = nb_pipeline.classes_
    st.session_state["nb_cat_predictions"] = y_pred
    st.session_state["nb_cat_probabilities"] = y_proba
    st.session_state["nb_cat_encoders"] = nb_pipeline.encoders
    st.session_state["nb_cat_category_counts"] = nb_pipeline.category_counts
    st.session_state["nb_eval_y_test"] = y_test.copy()

    st.success(f"{nb_pipeline.mode_label} trained successfully!")


# --------------------------------------------------
# 5. Evaluation
# --------------------------------------------------

if "nb_classes" in st.session_state and "nb_cat_predictions" in st.session_state:

    eval_y_test = st.session_state.get("nb_eval_y_test", y_test)
    y_pred = st.session_state["nb_cat_predictions"]
    y_proba = st.session_state["nb_cat_probabilities"]
    classes = st.session_state["nb_classes"]
    trained_mode = st.session_state.get("nb_model_mode", "Naïve Bayes")

    if len(eval_y_test) != len(y_pred):
        st.warning("Dataset split changed. Please retrain Naïve Bayes.")
        st.stop()

    st.divider()
    st.subheader(f"Model Evaluation — {trained_mode}")

    # Metrics
    accuracy = accuracy_score(eval_y_test, y_pred)

    precision = precision_score(
        eval_y_test,
        y_pred,
        average="weighted",
        zero_division=0,
    )

    recall = recall_score(
        eval_y_test,
        y_pred,
        average="weighted",
        zero_division=0,
    )

    f1 = f1_score(
        eval_y_test,
        y_pred,
        average="weighted",
        zero_division=0,
    )

    render_performance_table(
        accuracy,
        precision,
        recall,
        f1,
        title=f"Tableau des Mesures de Performance — {trained_mode}",
    )

    # --------------------------------------------------
    # 6. Confusion Matrix
    # --------------------------------------------------

    st.subheader("Confusion Matrix")

    cm = confusion_matrix(
        eval_y_test,
        y_pred,
        labels=classes,
    )

    fig, ax = plt.subplots(figsize=(7, 5))

    cm_display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=classes,
    )

    cm_display.plot(
        cmap=plt.cm.Blues,
        ax=ax,
        xticks_rotation=45,
    )

    ax.set_title(f"Matrice de Confusion - {trained_mode}")

    st.pyplot(fig)
    plt.close(fig)

    # --------------------------------------------------
    # 7. ROC Curve and AUC (Micro-average)
    # --------------------------------------------------

    st.subheader("ROC Curve")

    y_test_binarized = label_binarize(
        eval_y_test,
        classes=classes,
    )

    if len(classes) == 2:
        y_score = y_proba[:, 1].reshape(-1, 1)
    else:
        y_score = y_proba

    fpr, tpr, _ = roc_curve(
        y_test_binarized.ravel(),
        y_score.ravel(),
    )

    roc_auc = auc(fpr, tpr)

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.plot(
        fpr,
        tpr,
        linewidth=2,
        color="#1E90FF",
        label=f"{trained_mode} (AUC = {roc_auc:.2f})",
    )

    ax.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        color="gray",
        linewidth=2,
        label="Random (AUC = 0.50)",
    )

    ax.set_xlabel("Taux de Faux Positifs (FPR)", fontsize=14)
    ax.set_ylabel("Taux de Vrais Positifs (TPR)", fontsize=14)
    ax.set_title(f"Global ROC Curve - {trained_mode}", fontsize=16)
    ax.legend(loc="lower right", fontsize=12)
    ax.grid(True)

    st.pyplot(fig)
    plt.close(fig)

render_page_nav(
    prev_page="pages/5_KNN.py",
    prev_label="KNN",
    next_page="pages/7_C45.py",
    next_label="C4.5",
)
