
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.tree import DecisionTreeClassifier, plot_tree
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

from sklearn.preprocessing import label_binarize


st.title("Decision Tree - C4.5")

st.write(
    "C4.5 approximation using DecisionTreeClassifier "
    "with criterion='entropy'."
)


# ==================================================
# 1. CHECK DATA
# ==================================================

required_keys = [
    "X_train",
    "X_test",
    "y_train",
    "y_test",
    "preprocessor"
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

st.write("Choose the parameters of your decision tree.")

col1, col2 = st.columns(2)

with col1:

    min_samples_split = st.slider(
        "Minimum samples required to split a node",
        min_value=2,
        max_value=20,
        value=2
    )

    min_samples_leaf = st.slider(
        "Minimum samples required in a leaf",
        min_value=1,
        max_value=20,
        value=1
    )

    max_features = st.selectbox(
        "Maximum features considered at each split",
        options=[None, "sqrt", "log2"],
        format_func=lambda x: "All features" if x is None else x
    )

with col2:

    use_max_leaf_nodes = st.checkbox(
        "Limit the maximum number of leaf nodes",
        value=False
    )

    if use_max_leaf_nodes:
        max_leaf_nodes = st.slider(
            "Maximum leaf nodes",
            min_value=2,
            max_value=100,
            value=20
        )
    else:
        max_leaf_nodes = None

    min_impurity_decrease = st.number_input(
        "Minimum impurity decrease",
        min_value=0.0,
        max_value=1.0,
        value=0.0,
        step=0.001,
        format="%.3f"
    )

    class_weight_option = st.selectbox(
        "Class weight",
        options=["None", "Balanced"]
    )

class_weight = (
    None if class_weight_option == "None"
    else "balanced"
)


# ==================================================
# 3. FIND MAXIMUM POSSIBLE DEPTH
# ==================================================

st.divider()
st.subheader("Maximum Tree Depth")

if st.button("Calculate Maximum Depth"):

    baseline_tree = Pipeline([
        ("preprocessor", clone(preprocessor)),
        ("classifier", DecisionTreeClassifier(
            criterion="entropy",
            random_state=42,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            max_features=max_features,
            max_leaf_nodes=max_leaf_nodes,
            min_impurity_decrease=min_impurity_decrease,
            class_weight=class_weight
        ))
    ])

    baseline_tree.fit(X_train, y_train)

    maximum_depth = baseline_tree.named_steps[
        "classifier"
    ].get_depth()

    maximum_depth = max(1, maximum_depth)

    st.session_state["c45_max_depth"] = maximum_depth
    st.success(f"Maximum possible depth: {maximum_depth}")


# ==================================================
# 4. CHOOSE TREE DEPTH
# ==================================================

if "c45_max_depth" not in st.session_state:
    st.info("First calculate the maximum possible depth.")
    st.stop()

maximum_depth = st.session_state["c45_max_depth"]

st.subheader("Choose Tree Depth")

chosen_depth = st.slider(
    "Desired tree depth",
    min_value=1,
    max_value=maximum_depth,
    value=min(3, maximum_depth)
)

st.write(f"Selected depth: **{chosen_depth}**")


# ==================================================
# 5. HELPER FUNCTION
# ==================================================

def create_c45_model(depth):

    return Pipeline([
        ("preprocessor", clone(preprocessor)),
        ("classifier", DecisionTreeClassifier(
            criterion="entropy",
            max_depth=depth,
            random_state=42,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            max_features=max_features,
            max_leaf_nodes=max_leaf_nodes,
            min_impurity_decrease=min_impurity_decrease,
            class_weight=class_weight
        ))
    ])


# ==================================================
# 6. TRAIN AND EVALUATE
# ==================================================

st.divider()

if st.button("Train C4.5 Decision Tree", type="primary"):

    results = []

    progress_bar = st.progress(0)

    # Evaluate different depths, as in the TP
    for depth in range(1, maximum_depth + 1):

        model = create_c45_model(depth)

        model.fit(X_train, y_train)

        predictions = model.predict(X_test)

        accuracy = accuracy_score(y_test, predictions)

        precision = precision_score(
            y_test,
            predictions,
            average="weighted",
            zero_division=0
        )

        recall = recall_score(
            y_test,
            predictions,
            average="weighted",
            zero_division=0
        )

        f1 = f1_score(
            y_test,
            predictions,
            average="weighted",
            zero_division=0
        )

        results.append({
            "Profondeur": depth,
            "Précision": precision,
            "Exactitude": accuracy,
            "Rappel": recall,
            "F1": f1
        })

        progress_bar.progress(
            depth / maximum_depth
        )

    results_df = pd.DataFrame(results)

    # Train the final model using the chosen depth
    final_model = create_c45_model(chosen_depth)

    final_model.fit(X_train, y_train)

    final_predictions = final_model.predict(X_test)

    final_probabilities = final_model.predict_proba(X_test)

    # Save results
    st.session_state["c45_model"] = final_model
    st.session_state["c45_predictions"] = final_predictions
    st.session_state["c45_probabilities"] = final_probabilities
    st.session_state["c45_results"] = results_df
    st.session_state["c45_depth"] = chosen_depth

    st.success("C4.5 model trained successfully!")


# ==================================================
# 7. DISPLAY RESULTS
# ==================================================

if "c45_model" in st.session_state:

    model = st.session_state["c45_model"]
    predictions = st.session_state["c45_predictions"]
    probabilities = st.session_state["c45_probabilities"]
    results_df = st.session_state["c45_results"]
    trained_depth = st.session_state["c45_depth"]

    classes = model.named_steps["classifier"].classes_

    st.divider()
    st.subheader("Model Performance")


    # --------------------------------------------------
    # 7.1 Metrics for selected depth
    # --------------------------------------------------

    accuracy = accuracy_score(y_test, predictions)

    precision = precision_score(
        y_test,
        predictions,
        average="weighted",
        zero_division=0
    )

    recall = recall_score(
        y_test,
        predictions,
        average="weighted",
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        predictions,
        average="weighted",
        zero_division=0
    )

    metrics_df = pd.DataFrame({
        "Metric": [
            "Accuracy",
            "Precision",
            "Recall",
            "F1-Score"
        ],
        "Value": [
            accuracy,
            precision,
            recall,
            f1
        ]
    })

    st.write(f"Results for depth = {trained_depth}")

    st.dataframe(
        metrics_df.style.format({"Value": "{:.4f}"}),
        use_container_width=True,
        hide_index=True
    )


    # --------------------------------------------------
    # 7.2 Metrics vs Depth (TP)
    # --------------------------------------------------

    st.subheader("Metrics Evolution According to Tree Depth")

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.plot(
        results_df["Profondeur"],
        results_df["Précision"],
        marker="o",
        color="blue",
        label="Précision"
    )

    ax.plot(
        results_df["Profondeur"],
        results_df["Exactitude"],
        marker="v",
        color="orange",
        label="Exactitude"
    )

    ax.plot(
        results_df["Profondeur"],
        results_df["Rappel"],
        marker="o",
        color="green",
        label="Rappel"
    )

    ax.plot(
        results_df["Profondeur"],
        results_df["F1"],
        marker=">",
        color="red",
        label="F1"
    )

    ax.set_xlabel("Profondeur de l'arbre")
    ax.set_ylabel("Score")
    ax.set_title(
        "Évolution des métriques de performance "
        "en fonction de la profondeur"
    )

    ax.legend()
    ax.grid(True)

    st.pyplot(fig)
    plt.close(fig)


    # --------------------------------------------------
    # 7.3 Decision Tree Visualization
    # --------------------------------------------------

    st.divider()
    st.subheader("Decision Tree Visualization")

    classifier = model.named_steps["classifier"]
    fitted_preprocessor = model.named_steps["preprocessor"]

    feature_names = fitted_preprocessor.get_feature_names_out()

    class_names = [
        str(class_name)
        for class_name in classifier.classes_
    ]

    fig, ax = plt.subplots(
        figsize=(
            min(40, max(16, trained_depth * 3)),
            min(25, max(10, trained_depth * 1.5))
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
        ax=ax
    )

    ax.set_title(
        f"C4.5 Decision Tree - Depth {trained_depth}"
    )

    st.pyplot(fig)
    plt.close(fig)


    # --------------------------------------------------
    # 7.4 Confusion Matrix
    # --------------------------------------------------

    st.divider()
    st.subheader("Confusion Matrix")

    normalization = st.radio(
        "Confusion matrix display",
        options=["Raw counts", "Normalized"],
        horizontal=True
    )

    normalize_option = (
        "true" if normalization == "Normalized"
        else None
    )

    cm = confusion_matrix(
        y_test,
        predictions,
        labels=classes,
        normalize=normalize_option
    )

    fig, ax = plt.subplots(figsize=(8, 6))

    cm_display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=classes
    )

    cm_display.plot(
        cmap=plt.cm.Blues,
        ax=ax,
        xticks_rotation=45,
        values_format=".2f" if normalize_option else "d"
    )

    ax.set_title("Confusion Matrix - C4.5")

    st.pyplot(fig)
    plt.close(fig)


    # --------------------------------------------------
    # 7.5 ROC Curve and AUC
    # --------------------------------------------------

    st.divider()
    st.subheader("ROC Curve and AUC")

    fig, ax = plt.subplots(figsize=(8, 6))

    if len(classes) == 2:

        y_binary = (
            np.asarray(y_test) == classes[1]
        ).astype(int)

        if len(np.unique(y_binary)) == 2:

            fpr, tpr, thresholds = roc_curve(
                y_binary,
                probabilities[:, 1]
            )

            roc_auc = auc(fpr, tpr)

            ax.plot(
                fpr,
                tpr,
                color="#1E90FF",
                label=f"ROC (AUC = {roc_auc:.2f})"
            )

            ax.plot(
                [0, 1],
                [0, 1],
                color="gray",
                linestyle="--",
                label="Random"
            )

            ax.set_title("ROC Curve - C4.5 (Binary)")

            ax.set_xlabel("False Positive Rate (FPR)")
            ax.set_ylabel("True Positive Rate (TPR)")

            ax.legend(loc="lower right")
            ax.grid(True)

            st.pyplot(fig)

        else:
            st.info(
                "ROC cannot be calculated because the test set "
                "contains only one class."
            )

    else:

        y_binary = label_binarize(
            y_test,
            classes=classes
        )

        plotted_curves = 0

        for i, class_name in enumerate(classes):

            if len(np.unique(y_binary[:, i])) < 2:
                continue

            fpr, tpr, thresholds = roc_curve(
                y_binary[:, i],
                probabilities[:, i]
            )

            roc_auc = auc(fpr, tpr)

            ax.plot(
                fpr,
                tpr,
                label=f"Class {class_name} (AUC = {roc_auc:.2f})"
            )

            plotted_curves += 1

        if plotted_curves > 0:

            ax.plot(
                [0, 1],
                [0, 1],
                color="gray",
                linestyle="--",
                label="Random"
            )

            ax.set_title("ROC Curve - C4.5 (Multi-class)")

            ax.set_xlabel("False Positive Rate (FPR)")
            ax.set_ylabel("True Positive Rate (TPR)")

            ax.legend(loc="lower right")
            ax.grid(True)

            st.pyplot(fig)

        else:
            st.info("ROC curves cannot be calculated for this test set.")

    plt.close(fig)
