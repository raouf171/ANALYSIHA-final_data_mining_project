
import os
import sys
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import math

sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from modules.navigation import render_page_nav
from modules.performance_table import render_performance_table

from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.base import clone

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_curve,
    auc
)


# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.title("K-Nearest Neighbors (KNN)")

st.write(
    "KNN classification using cross-validation, "
    "performance metrics, confusion matrix and ROC curve."
)

# Check whether Data Separation has been completed
required_keys = [
    "X_train",
    "X_test",
    "y_train",
    "y_test",
    "preprocessor"
]

if not all(key in st.session_state for key in required_keys):
    st.warning(
        "Please complete Data Separation before using KNN."
    )
    st.stop()

X_train = st.session_state["X_train"]
X_test = st.session_state["X_test"]

y_train = st.session_state["y_train"]
y_test = st.session_state["y_test"]

preprocessor = st.session_state["preprocessor"]


# ==========================================
# 2. CHOOSE THE INTERVAL FOR K
# ==========================================

st.divider()
st.subheader("1. Choose the interval for k")

col1, col2 = st.columns(2)

with col1:
    min_k = st.number_input(
        "Minimum k",
        min_value=1,
        value=1,
        step=1
    )

with col2:
    max_k = st.number_input(
        "Maximum k",
        min_value=1,
        value=20,
        step=1
    )


# ==========================================
# 3. CROSS-VALIDATION AND BEST K SELECTION
# ==========================================

st.divider()
st.subheader("2. Find the best k")

min_class_count = y_train.value_counts().min()

# Use 5 folds when possible, otherwise reduce automatically
cv_folds = min(5, int(min_class_count))

if cv_folds < 2:
    st.error(
        "Cross-validation requires at least 2 samples "
        "in every class."
    )
    st.stop()

st.info(f"Using {cv_folds}-fold cross-validation.")

# Maximum k allowed inside the smallest CV training fold
max_k_allowed = len(X_train) - math.ceil(
    len(X_train) / cv_folds
)

if max_k_allowed < 1:
    st.error("Not enough training samples for KNN.")
    st.stop()

if min_k > max_k:
    st.error(
        "Minimum k must be smaller than or equal to maximum k."
    )
    st.stop()

if min_k > max_k_allowed:
    st.error(
        f"Minimum k cannot exceed {max_k_allowed} "
        "for this dataset."
    )
    st.stop()

if max_k > max_k_allowed:
    st.warning(
        f"Maximum k has been limited to {max_k_allowed} "
        "because of the available training samples."
    )


if st.button("Find Best k", type="primary"):

    k_values = np.arange(
        int(min_k),
        min(int(max_k), max_k_allowed) + 1
    )

    accuracies = []

    progress_bar = st.progress(0)

    for i, k in enumerate(k_values):

        # Preprocessing is fitted separately inside each CV fold
        knn_pipeline = Pipeline([
            ("preprocessor", clone(preprocessor)),
            ("knn", KNeighborsClassifier(
                n_neighbors=int(k)
            ))
        ])

        scores = cross_val_score(
            knn_pipeline,
            X_train,
            y_train,
            cv=cv_folds,
            scoring="accuracy"
        )

        accuracies.append(scores.mean())

        progress_bar.progress(
            (i + 1) / len(k_values)
        )

    # Select the k with the highest average accuracy
    best_k = int(k_values[np.argmax(accuracies)])
    best_accuracy = max(accuracies)

    # Save the results
    st.session_state["knn_k_values"] = k_values
    st.session_state["knn_accuracies"] = accuracies
    st.session_state["knn_best_k"] = best_k
    st.session_state["knn_cv_accuracy"] = best_accuracy

    # Train the final model on the complete training set
    knn_model = Pipeline([
        ("preprocessor", clone(preprocessor)),
        ("knn", KNeighborsClassifier(
            n_neighbors=best_k
        ))
    ])

    knn_model.fit(X_train, y_train)

    # Predict on the untouched test set
    y_pred_knn = knn_model.predict(X_test)

    y_score_knn = knn_model.predict_proba(X_test)

    # Save model and predictions
    st.session_state["knn_model"] = knn_model
    st.session_state["knn_predictions"] = y_pred_knn
    st.session_state["knn_probabilities"] = y_score_knn

    st.success("KNN model trained and evaluated successfully!")


# ==========================================
# 4. DISPLAY K SELECTION GRAPH
# ==========================================

if "knn_best_k" in st.session_state:

    st.divider()
    st.subheader("3. Accuracy according to k")

    k_values = st.session_state["knn_k_values"]
    accuracies = st.session_state["knn_accuracies"]

    best_k = st.session_state["knn_best_k"]
    best_accuracy = st.session_state["knn_cv_accuracy"]

    col1, col2 = st.columns(2)

    with col1:
        st.metric("Best k", best_k)

    with col2:
        st.metric(
            "Best CV Accuracy",
            f"{best_accuracy:.4f}"
        )

    # TP graph
    fig, ax = plt.subplots(figsize=(10, 6))

    ax.plot(
        k_values,
        accuracies,
        marker="o",
        linestyle="-",
        color="#1E90FF"
    )

    ax.set_title(
        "Précision en fonction du nombre de voisins (k)",
        fontsize=16
    )

    ax.set_xlabel(
        "Nombre de voisins (k)",
        fontsize=14
    )

    ax.set_ylabel(
        "Précision moyenne",
        fontsize=14
    )

    ax.set_xticks(k_values)
    ax.grid(True)

    st.pyplot(fig)
    plt.close(fig)


# ==========================================
# 5. PERFORMANCE METRICS
# ==========================================

if "knn_model" in st.session_state:

    st.divider()
    st.subheader("4. Performance Metrics")

    knn_model = st.session_state["knn_model"]
    y_pred_knn = st.session_state["knn_predictions"]

    accuracy = accuracy_score(
        y_test,
        y_pred_knn
    )

    precision = precision_score(
        y_test,
        y_pred_knn,
        average="weighted",
        zero_division=0
    )

    recall = recall_score(
        y_test,
        y_pred_knn,
        average="weighted",
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        y_pred_knn,
        average="weighted",
        zero_division=0
    )

    render_performance_table(
        accuracy,
        precision,
        recall,
        f1,
        title=f"Tableau des Mesures de Performance — KNN (k={st.session_state['knn_best_k']})",
    )


    # ==========================================
    # 6. CONFUSION MATRIX
    # ==========================================

    st.divider()
    st.subheader("5. Confusion Matrix")

    classes = knn_model.classes_

    cm = confusion_matrix(
        y_test,
        y_pred_knn,
        labels=classes
    )

    fig, ax = plt.subplots(figsize=(8, 6))

    cm_display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=classes
    )

    cm_display.plot(
        cmap="Blues",
        ax=ax,
        values_format="d"
    )

    ax.set_title(
        f"Confusion Matrix KNN (k={st.session_state['knn_best_k']})",
        fontsize=14
    )

    st.pyplot(fig)
    plt.close(fig)


   
    # ==========================================
    # 7. ROC CURVE AND AUC (MICRO-AVERAGE)
    # ==========================================

    from sklearn.preprocessing import label_binarize

    st.divider()
    st.subheader("6. ROC Curve and AUC")

    y_score = st.session_state["knn_probabilities"]

    # Binarize the true labels
    y_test_binarized = label_binarize(
        y_test,
        classes=classes
    )

    # Binary classification: keep only the positive-class probabilities
    if len(classes) == 2:
        y_score = y_score[:, 1].reshape(-1, 1)

    # Multiclass classification: use all class probabilities
    # Calculate one global ROC curve (Micro-average)
    fpr, tpr, _ = roc_curve(
        y_test_binarized.ravel(),
        y_score.ravel()
    )

    roc_auc = auc(fpr, tpr)

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.plot(
        fpr,
        tpr,
        linewidth=2,
        color="#1E90FF",
        label=f"KNN Micro-average (AUC = {roc_auc:.2f})"
    )

    # Random classifier reference line
    ax.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        color="gray",
        linewidth=2,
        label="Random (AUC = 0.50)"
    )

    ax.set_title(
        f"Global ROC Curve KNN (k={st.session_state['knn_best_k']})",
        fontsize=16
    )

    ax.set_xlabel(
        "Taux de Faux Positifs (FPR)",
        fontsize=14
    )

    ax.set_ylabel(
        "Taux de Vrais Positifs (TPR)",
        fontsize=14
    )

    ax.legend(loc="lower right", fontsize=12)
    ax.grid(True)

    st.pyplot(fig)
    plt.close(fig)


    # Random classifier reference line
    ax.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        color="gray",
        label="Random"
    )

    ax.set_xlabel(
        "Taux de Faux Positifs (FPR)",
        fontsize=12
    )

    ax.set_ylabel(
        "Taux de Vrais Positifs (TPR)",
        fontsize=12
    )

    ax.set_title(
        "ROC Curve for KNN",
        fontsize=16
    )

    ax.legend(loc="lower right")
    ax.grid(True)

    st.pyplot(fig)
    plt.close(fig)

else:

    st.info(
        "Click 'Find Best k' to train the KNN model "
        "and display its evaluation results."
    )

render_page_nav(
    prev_page="pages/4_Data_Separation.py",
    prev_label="Data Separation",
    next_page="pages/6_Naive_Bayes.py",
    next_label="Naive Bayes",
)
