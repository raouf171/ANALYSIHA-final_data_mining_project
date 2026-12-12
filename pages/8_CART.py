import os
import sys
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from modules.navigation import render_page_nav
from modules.performance_table import render_performance_table
from sklearn.base import clone
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    auc,
    f1_score,
    precision_score,
    recall_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import label_binarize
from sklearn.tree import DecisionTreeClassifier, plot_tree


st.title("Decision Tree - CART")

st.write(
    "CART (Classification and Regression Trees) using `DecisionTreeClassifier` "
    "with `criterion='gini'` (indice de Gini)."
)


# ==================================================
# 1. CHECK DATA
# ==================================================

required_keys = [
    "X_train",
    "X_test",
    "y_train",
    "y_test",
    "preprocessor",
]

if not all(key in st.session_state for key in required_keys):
    st.warning("Please complete Data Separation first.")
    st.stop()

X_train = st.session_state["X_train"].copy()
X_test = st.session_state["X_test"].copy()
y_train = st.session_state["y_train"].copy()
y_test = st.session_state["y_test"].copy()
preprocessor = st.session_state["preprocessor"]

if len(X_train) == 0 or len(X_test) == 0:
    st.error("Training or testing data is empty.")
    st.stop()


# ==================================================
# 2. TREE CONFIGURATION
# ==================================================

st.subheader("Tree Configuration")
st.write("Choose the parameters of your CART decision tree.")

col1, col2 = st.columns(2)

with col1:
    min_samples_split = st.slider(
        "Minimum samples required to split a node",
        min_value=2,
        max_value=20,
        value=2,
        key="cart_min_samples_split",
    )

with col2:
    min_samples_leaf = st.slider(
        "Minimum samples required at a leaf node",
        min_value=1,
        max_value=20,
        value=1,
        key="cart_min_samples_leaf",
    )


def create_cart_model(max_depth=None):
    return Pipeline([
        ("preprocessor", clone(preprocessor)),
        (
            "classifier",
            DecisionTreeClassifier(
                criterion="gini",
                max_depth=max_depth,
                min_samples_split=min_samples_split,
                min_samples_leaf=min_samples_leaf,
                random_state=42,
            ),
        ),
    ])


# ==================================================
# 3. DETERMINE MAXIMUM POSSIBLE DEPTH (FULL TREE)
# ==================================================

st.divider()
st.subheader("1. Determine Maximum Possible Depth (CART)")

if st.button("Compute Maximum Depth (CART)", key="cart_compute_max_depth"):
    full_model = create_cart_model(max_depth=None)
    full_model.fit(X_train, y_train)
    full_depth = int(full_model.named_steps["classifier"].get_depth())
    st.session_state["cart_max_depth"] = max(1, full_depth)
    st.success(f"Profondeur maximale possible (CART) = {full_depth}")

if "cart_max_depth" not in st.session_state:
    full_model = create_cart_model(max_depth=None)
    full_model.fit(X_train, y_train)
    st.session_state["cart_max_depth"] = max(
        1, int(full_model.named_steps["classifier"].get_depth())
    )

maximum_depth = st.session_state["cart_max_depth"]
st.info(f"Profondeur maximale possible (CART) : **{maximum_depth}**")


# ==================================================
# 4. CHOOSE DEPTH & TRAIN CART
# ==================================================

st.divider()
st.subheader("2. Evaluate Depths & Train Final CART Model")

chosen_depth = st.slider(
    "Choose tree depth for the final CART model",
    min_value=1,
    max_value=maximum_depth,
    value=min(3, maximum_depth),
    key="cart_chosen_depth",
)

if st.button("Train & Evaluate CART", type="primary", key="train_cart_btn"):
    results = []

    for depth in range(1, maximum_depth + 1):
        clf = create_cart_model(max_depth=depth)
        clf.fit(X_train, y_train)
        preds = clf.predict(X_test)

        acc = accuracy_score(y_test, preds)
        prec = precision_score(y_test, preds, average="weighted", zero_division=0)
        rec = recall_score(y_test, preds, average="weighted", zero_division=0)
        f1 = f1_score(y_test, preds, average="weighted", zero_division=0)

        results.append(
            {
                "Profondeur": depth,
                "Précision": prec,
                "Exactitude": acc,
                "Rappel": rec,
                "F1": f1,
            }
        )

    results_df = pd.DataFrame(results)

    final_model = create_cart_model(max_depth=chosen_depth)
    final_model.fit(X_train, y_train)
    final_predictions = final_model.predict(X_test)
    final_probabilities = final_model.predict_proba(X_test)

    st.session_state["cart_model"] = final_model
    st.session_state["cart_predictions"] = final_predictions
    st.session_state["cart_probabilities"] = final_probabilities
    st.session_state["cart_results"] = results_df
    st.session_state["cart_depth"] = chosen_depth
    st.session_state["cart_eval_y_test"] = y_test.copy()

    st.success(f"Arbre de décision CART généré avec profondeur {chosen_depth} !")


# ==================================================
# 5. EVALUATION & VISUALIZATION
# ==================================================

if "cart_model" in st.session_state:
    model = st.session_state["cart_model"]
    predictions = st.session_state["cart_predictions"]
    probabilities = st.session_state["cart_probabilities"]
    results_df = st.session_state["cart_results"]
    trained_depth = st.session_state["cart_depth"]
    eval_y_test = st.session_state.get("cart_eval_y_test", y_test)

    if len(eval_y_test) != len(predictions):
        st.warning("Dataset split changed. Please retrain CART.")
        st.stop()

    classifier = model.named_steps["classifier"]
    classes = classifier.classes_

    # --------------------------------------------------
    # 5.0 Model Performance (selected depth)
    # --------------------------------------------------

    st.divider()
    st.subheader("Model Performance")

    accuracy = accuracy_score(eval_y_test, predictions)
    precision = precision_score(
        eval_y_test, predictions, average="weighted", zero_division=0
    )
    recall = recall_score(
        eval_y_test, predictions, average="weighted", zero_division=0
    )
    f1 = f1_score(
        eval_y_test, predictions, average="weighted", zero_division=0
    )

    st.write(f"Results for depth = {trained_depth}")

    render_performance_table(
        accuracy,
        precision,
        recall,
        f1,
        title=f"Tableau des Mesures de Performance — CART (Prof. {trained_depth})",
    )

    # --------------------------------------------------
    # 5.1 Metrics vs Depth (same as TP3)
    # --------------------------------------------------

    st.divider()
    st.subheader("Performance Metrics vs Tree Depth (CART)")

    best_row = results_df.loc[results_df["Exactitude"].idxmax()]
    st.info(
        f"Meilleure profondeur CART = **{int(best_row['Profondeur'])}** | "
        f"Exactitude = **{best_row['Exactitude']:.3f}** | "
        f"F1 = **{best_row['F1']:.3f}**"
    )

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.plot(
        results_df["Profondeur"],
        results_df["Précision"],
        marker="o",
        color="blue",
        label="Précision",
    )
    ax.plot(
        results_df["Profondeur"],
        results_df["Exactitude"],
        marker="v",
        color="orange",
        label="Exactitude",
    )
    ax.plot(
        results_df["Profondeur"],
        results_df["Rappel"],
        marker="<",
        color="green",
        label="Rappel",
    )
    ax.plot(
        results_df["Profondeur"],
        results_df["F1"],
        marker=">",
        color="red",
        label="F1",
    )
    ax.set_xlabel("Profondeur de l'arbre")
    ax.set_ylabel("Score")
    ax.set_title(
        "Évolution des métriques de performance en fonction de la profondeur de l'arbre CART"
    )
    ax.set_xticks(results_df["Profondeur"])
    ax.legend()
    ax.grid(True)

    st.pyplot(fig)
    plt.close(fig)

    st.dataframe(results_df.round(3), use_container_width=True, hide_index=True)

    # --------------------------------------------------
    # 5.2 Decision Tree Visualization
    # --------------------------------------------------

    st.divider()
    st.subheader("Decision Tree Visualization (CART)")

    fitted_preprocessor = model.named_steps["preprocessor"]
    feature_names = fitted_preprocessor.get_feature_names_out()
    class_names = [str(c) for c in classes]

    fig, ax = plt.subplots(
        figsize=(
            min(40, max(16, trained_depth * 3)),
            min(25, max(10, trained_depth * 1.5)),
        )
    )
    plot_tree(
        classifier,
        feature_names=feature_names,
        class_names=class_names,
        filled=True,
        rounded=True,
        fontsize=8,
        proportion=False,
        ax=ax,
    )
    ax.set_title(f"Arbre de décision CART (criterion='gini') - Profondeur {trained_depth}")
    st.pyplot(fig)
    plt.close(fig)

    # --------------------------------------------------
    # 5.3 Confusion Matrix (Raw + Normalized side-by-side)
    # --------------------------------------------------

    st.divider()
    st.subheader("Confusion Matrix (CART)")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # 1. Nombres bruts
    ConfusionMatrixDisplay.from_estimator(
        model,
        X_test,
        eval_y_test,
        labels=classes,
        display_labels=classes,
        cmap="Blues",
        normalize=None,
        xticks_rotation=45,
        ax=axes[0],
    )
    axes[0].set_title(
        f"Matrice de Confusion CART (Nombres bruts - Prof. {trained_depth})"
    )

    # 2. Normalisation par ligne
    ConfusionMatrixDisplay.from_estimator(
        model,
        X_test,
        eval_y_test,
        labels=classes,
        display_labels=classes,
        cmap="Blues",
        normalize="true",
        values_format=".2f",
        xticks_rotation=45,
        ax=axes[1],
    )
    axes[1].set_title(
        f"Matrice de Confusion CART (Normalisée - Prof. {trained_depth})"
    )

    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    # --------------------------------------------------
    # 5.4 Global ROC Curve and AUC
    # --------------------------------------------------

    st.divider()
    st.subheader("ROC Curve and AUC (CART)")

    y_test_binarized = label_binarize(eval_y_test, classes=classes)
    if len(classes) == 2:
        y_score = probabilities[:, 1].reshape(-1, 1)
    else:
        y_score = probabilities

    fpr_cart, tpr_cart, _ = roc_curve(y_test_binarized.ravel(), y_score.ravel())
    roc_auc_cart = auc(fpr_cart, tpr_cart)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(
        fpr_cart,
        tpr_cart,
        lw=2,
        color="#2E8B57",
        label=f"CART (AUC = {roc_auc_cart:.2f})",
    )
    ax.plot(
        [0, 1],
        [0, 1],
        color="gray",
        linestyle="--",
        label="Aléatoire (AUC = 0.50)",
    )
    ax.set_title(f"Courbe ROC globale - Arbre de décision CART (Profondeur {trained_depth})")
    ax.set_xlabel("Taux de faux positifs (FPR)")
    ax.set_ylabel("Taux de vrais positifs (TPR)")
    ax.legend(loc="lower right")
    ax.grid(True)

    st.pyplot(fig)
    plt.close(fig)

render_page_nav(
    prev_page="pages/7_C45.py",
    prev_label="C4.5",
    next_page="pages/9_Prediction.py",
    next_label="Prediction",
)
