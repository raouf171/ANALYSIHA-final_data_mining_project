
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.naive_bayes import CategoricalNB
from sklearn.preprocessing import LabelEncoder, label_binarize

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


st.title("Naïve Bayes - CategoricalNB")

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
# 2. Select Categorical Attributes
# --------------------------------------------------

st.subheader("Categorical Attributes")

categorical_cols = [
    col for col in X_train.columns
    if (
        pd.api.types.is_object_dtype(X_train[col])
        or pd.api.types.is_string_dtype(X_train[col])
        or isinstance(X_train[col].dtype, pd.CategoricalDtype)
        or pd.api.types.is_bool_dtype(X_train[col])
    )
]

if not categorical_cols:
    st.error("No categorical attributes found in the training data.")
    st.stop()

st.write("Detected categorical attributes:")
st.write(categorical_cols)

st.write("Training data dimensions:", X_train[categorical_cols].shape)
st.write("Testing data dimensions:", X_test[categorical_cols].shape)


# --------------------------------------------------
# 3. Encode Categorical Attributes
# --------------------------------------------------

def encode_categorical_data(X_train, X_test, columns):

    X_train_encoded = X_train[columns].copy()
    X_test_encoded = X_test[columns].copy()

    encoders = {}
    category_counts = []

    for col in columns:

        # Convert values to strings
        X_train_encoded[col] = X_train_encoded[col].astype("string")
        X_test_encoded[col] = X_test_encoded[col].astype("string")

        # Replace missing values using training mode
        mode_values = X_train_encoded[col].mode(dropna=True)

        if len(mode_values) > 0:
            fill_value = mode_values.iloc[0]
        else:
            fill_value = "__MISSING__"

        X_train_encoded[col] = X_train_encoded[col].fillna(fill_value)
        X_test_encoded[col] = X_test_encoded[col].fillna(fill_value)

        # Label Encoding, following the TP
        encoder = LabelEncoder()
        X_train_encoded[col] = encoder.fit_transform(
            X_train_encoded[col]
        )

        # Handle categories not seen during training
        mapping = {
            category: index
            for index, category in enumerate(encoder.classes_)
        }

        X_test_encoded[col] = (
            X_test_encoded[col]
            .map(mapping)
            .fillna(len(encoder.classes_))
            .astype(int)
        )

        encoders[col] = encoder

        # Include one extra category for unseen test values
        category_counts.append(len(encoder.classes_) + 1)

    return (
        X_train_encoded.astype(int),
        X_test_encoded.astype(int),
        encoders,
        category_counts
    )


# --------------------------------------------------
# 4. Train CategoricalNB
# --------------------------------------------------

st.subheader("Categorical Naïve Bayes")

if st.button("Train CategoricalNB", key="train_categorical_nb"):

    (
        X_train_cat,
        X_test_cat,
        encoders,
        category_counts
    ) = encode_categorical_data(
        X_train,
        X_test,
        categorical_cols
    )

    nb_model = CategoricalNB(
        min_categories=np.array(category_counts)
    )

    nb_model.fit(X_train_cat, y_train)

    y_pred = nb_model.predict(X_test_cat)
    y_proba = nb_model.predict_proba(X_test_cat)

    st.session_state["nb_cat_model"] = nb_model
    st.session_state["nb_cat_X_test"] = X_test_cat
    st.session_state["nb_cat_y_test"] = y_test
    st.session_state["nb_cat_predictions"] = y_pred
    st.session_state["nb_cat_probabilities"] = y_proba
    st.session_state["nb_cat_encoders"] = encoders
    st.session_state["nb_cat_category_counts"] = category_counts

    st.success("CategoricalNB trained successfully!")


# --------------------------------------------------
# 5. Evaluation
# --------------------------------------------------

if "nb_cat_model" in st.session_state:

    y_pred = st.session_state["nb_cat_predictions"]
    y_proba = st.session_state["nb_cat_probabilities"]

    classes = st.session_state["nb_cat_model"].classes_

    st.divider()
    st.subheader("Model Evaluation")

    # Metrics
    accuracy = accuracy_score(y_test, y_pred)

    precision = precision_score(
        y_test,
        y_pred,
        average="weighted",
        zero_division=0
    )

    recall = recall_score(
        y_test,
        y_pred,
        average="weighted",
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        y_pred,
        average="weighted",
        zero_division=0
    )

    metrics_df = pd.DataFrame({
        "Mesure": [
            "Accuracy",
            "Precision",
            "Recall",
            "F1-Score"
        ],
        "Valeur": [
            accuracy,
            precision,
            recall,
            f1
        ]
    })

    # Metrics table
    fig, ax = plt.subplots(figsize=(8, 4))

    ax.axis("tight")
    ax.axis("off")

    table = ax.table(
        cellText=metrics_df.values,
        colLabels=metrics_df.columns,
        loc="center",
        cellLoc="center"
    )

    table.auto_set_font_size(False)
    table.set_fontsize(14)
    table.auto_set_column_width(col=list(range(2)))
    table.scale(2, 2)

    colors = ["#ADD8E6", "#7AC9F1", "#4BB4FF", "#1E90FF"]

    for i, color in enumerate(colors):
        for j in range(2):
            table[(i + 1, j)].set_facecolor(color)

    plt.title(
        "Tableau des Mesures de Performance Naïve Bayes",
        fontsize=14,
        pad=20
    )

    st.pyplot(fig)
    plt.close(fig)

    # --------------------------------------------------
    # 6. Confusion Matrix
    # --------------------------------------------------

    st.subheader("Confusion Matrix")

    cm = confusion_matrix(
        y_test,
        y_pred,
        labels=classes
    )

    fig, ax = plt.subplots(figsize=(7, 5))

    cm_display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=classes
    )

    cm_display.plot(
        cmap=plt.cm.Blues,
        ax=ax,
        xticks_rotation=45
    )

    ax.set_title("Matrice de Confusion - CategoricalNB")

    st.pyplot(fig)
    plt.close(fig)

    # --------------------------------------------------
    # 7. ROC Curve and AUC
    # --------------------------------------------------

    st.subheader("ROC Curve")

    fig, ax = plt.subplots(figsize=(8, 6))

    if len(classes) == 2:

        positive_class = classes[1]

        y_binary = (
            np.asarray(y_test) == positive_class
        ).astype(int)

        if len(np.unique(y_binary)) == 2:

            fpr, tpr, thresholds = roc_curve(
                y_binary,
                y_proba[:, 1]
            )

            roc_auc = auc(fpr, tpr)

            ax.plot(
                fpr,
                tpr,
                label=f"Courbe ROC (AUC = {roc_auc:.2f})",
                color="#4682B4"
            )

            ax.plot(
                [0, 1],
                [0, 1],
                linestyle="--",
                color="gray",
                label="Aléatoire"
            )

            ax.set_xlabel("Taux de Faux Positifs (FPR)")
            ax.set_ylabel("Taux de Vrais Positifs (TPR)")
            ax.set_title("Courbe ROC pour CategoricalNB")
            ax.legend()
            ax.grid(True)

            st.pyplot(fig)

        else:
            st.info(
                "ROC cannot be calculated because the test set "
                "contains only one class."
            )

    else:

        y_test_binary = label_binarize(
            y_test,
            classes=classes
        )

        plotted_curves = 0

        for i, class_name in enumerate(classes):

            if len(np.unique(y_test_binary[:, i])) < 2:
                continue

            fpr, tpr, thresholds = roc_curve(
                y_test_binary[:, i],
                y_proba[:, i]
            )

            roc_auc = auc(fpr, tpr)

            ax.plot(
                fpr,
                tpr,
                label=f"{class_name} (AUC = {roc_auc:.2f})"
            )

            plotted_curves += 1

        if plotted_curves > 0:

            ax.plot(
                [0, 1],
                [0, 1],
                linestyle="--",
                color="gray",
                label="Aléatoire"
            )

            ax.set_xlabel("Taux de Faux Positifs (FPR)")
            ax.set_ylabel("Taux de Vrais Positifs (TPR)")
            ax.set_title("ROC One-vs-Rest - CategoricalNB")
            ax.legend()
            ax.grid(True)

            st.pyplot(fig)

        else:
            st.info("ROC curves cannot be calculated for this test set.")

    plt.close(fig)
