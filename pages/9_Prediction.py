import os
import sys
from collections import Counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from modules.navigation import render_page_nav


st.title("🔮 Prediction & Model Comparison")
st.write(
    "Predict the class of a new observation using one or multiple trained models. "
    "Each model uses **its own saved preprocessing pipeline** independently."
)

# ==================================================
# 1. CHECK DATA & DISCOVER TRAINED PIPELINES
# ==================================================

if "X_train" not in st.session_state or "split_target" not in st.session_state:
    st.warning("Please complete Data Separation and train at least one model first.")
    render_page_nav(prev_page="pages/8_CART.py", prev_label="CART")
    st.stop()

X_train: pd.DataFrame = st.session_state["X_train"]
target_col: str = st.session_state["split_target"]
numeric_cols = st.session_state.get(
    "numeric_cols", X_train.select_dtypes(include="number").columns.tolist()
)
categorical_cols = st.session_state.get(
    "categorical_cols",
    X_train.select_dtypes(include=["object", "category", "bool", "string"]).columns.tolist(),
)
feature_cols = [c for c in X_train.columns if c in numeric_cols or c in categorical_cols]

st.caption(f"Target attribute: **`{target_col}`** · Features: **{len(feature_cols)}**")

# Collect each model's own saved pipeline
model_registry = {}

if "knn_model" in st.session_state:
    best_k = st.session_state.get("knn_best_k", "?")
    model_registry["KNN"] = {
        "pipeline": st.session_state["knn_model"],
        "details": f"k = {best_k}",
        "pipeline_desc": "ColumnTransformer (Imputer + StandardScaler / OneHotEncoder) → KNN",
    }

if "nb_pipeline" in st.session_state:
    nb_pipe = st.session_state["nb_pipeline"]
    model_registry["Naïve Bayes"] = {
        "pipeline": nb_pipe,
        "details": nb_pipe.mode_label,
        "pipeline_desc": "MixedNaiveBayesPipeline (GaussianNB raw num + CategoricalNB IDs)",
    }

if "c45_model" in st.session_state:
    c45_d = st.session_state.get("c45_depth", "?")
    model_registry["C4.5"] = {
        "pipeline": st.session_state["c45_model"],
        "details": f"Prof. {c45_d} (entropy)",
        "pipeline_desc": "ColumnTransformer (Imputer + StandardScaler / OneHotEncoder) → C4.5",
    }

if "cart_model" in st.session_state:
    cart_d = st.session_state.get("cart_depth", "?")
    model_registry["CART"] = {
        "pipeline": st.session_state["cart_model"],
        "details": f"Prof. {cart_d} (gini)",
        "pipeline_desc": "ColumnTransformer (Imputer + StandardScaler / OneHotEncoder) → CART",
    }

# Status overview bar
st.subheader("Trained Models Status")
status_cols = st.columns(4)
all_model_names = ["KNN", "Naïve Bayes", "C4.5", "CART"]
for idx, name in enumerate(all_model_names):
    with status_cols[idx]:
        with st.container(border=True):
            if name in model_registry:
                st.markdown(f"**✅ {name}**")
                st.caption(model_registry[name]["details"])
            else:
                st.markdown(f"**⏳ {name}**")
                st.caption("Not trained yet")

if not model_registry:
    st.warning(
        "No trained model found yet. Train at least one model (KNN, Naïve Bayes, C4.5, or CART) "
        "before making predictions."
    )
    render_page_nav(prev_page="pages/8_CART.py", prev_label="CART")
    st.stop()


# ==================================================
# 2. CHOOSE TRAINED MODEL(S)
# ==================================================

st.divider()
st.subheader("1. Choisir le(s) modèle(s) entraîné(s)")

available_models = list(model_registry.keys())
selected_models = st.multiselect(
    "Sélectionnez un ou plusieurs modèles (sélection multiple pour comparer leurs prédictions) :",
    options=available_models,
    default=available_models,
    key="pred_selected_models",
)

if not selected_models:
    st.info("Sélectionnez au moins un modèle entraîné pour faire une prédiction.")
    render_page_nav(prev_page="pages/8_CART.py", prev_label="CART")
    st.stop()


# ==================================================
# 3. ENTER A NEW OBSERVATION
# ==================================================

st.divider()
st.subheader("2. Saisir une nouvelle observation")

with st.form("new_observation_form"):
    input_values = {}
    cols_per_row = 3

    for row_start in range(0, len(feature_cols), cols_per_row):
        row_cols = st.columns(cols_per_row)
        for offset, col_name in enumerate(feature_cols[row_start : row_start + cols_per_row]):
            series = X_train[col_name]
            with row_cols[offset]:
                if col_name in numeric_cols:
                    non_null = series.dropna()
                    median_val = float(non_null.median()) if len(non_null) > 0 else 0.0
                    is_int = pd.api.types.is_integer_dtype(series.dtype)
                    if is_int:
                        input_values[col_name] = st.number_input(
                            f"{col_name} (int)",
                            value=int(round(median_val)),
                            step=1,
                            key=f"obs_num_{col_name}",
                        )
                    else:
                        input_values[col_name] = st.number_input(
                            f"{col_name} (float)",
                            value=round(median_val, 4),
                            format="%.4f",
                            key=f"obs_num_{col_name}",
                        )
                elif pd.api.types.is_bool_dtype(series.dtype):
                    input_values[col_name] = st.selectbox(
                        f"{col_name} (bool)",
                        options=[True, False],
                        key=f"obs_bool_{col_name}",
                    )
                else:
                    unique_vals = sorted(
                        series.dropna().astype(str).unique().tolist()
                    )
                    if not unique_vals:
                        unique_vals = [""]
                    input_values[col_name] = st.selectbox(
                        f"{col_name} (cat)",
                        options=unique_vals,
                        key=f"obs_cat_{col_name}",
                    )

    submitted = st.form_submit_button("🔮 Predict", type="primary", use_container_width=True)


# ==================================================
# 4. PREDICT & COMPARE RESULTS
# ==================================================

if submitted:
    # Build 1-row raw observation DataFrame matching X_train columns
    X_new = pd.DataFrame([input_values], columns=feature_cols)

    st.divider()
    st.subheader("3. Résultat de la prédiction")

    st.caption("Observation saisie :")
    st.dataframe(X_new, use_container_width=True, hide_index=True)

    predictions_out = []
    all_classes_set = []

    for m_name in selected_models:
        entry = model_registry[m_name]
        pipe = entry["pipeline"]
        try:
            pred_label = pipe.predict(X_new)[0]
            proba_vec = pipe.predict_proba(X_new)[0]
            classes = list(pipe.classes_)
            for c in classes:
                if c not in all_classes_set:
                    all_classes_set.append(c)

            proba_map = {str(c): float(p) for c, p in zip(classes, proba_vec)}
            confidence = float(np.max(proba_vec))

            predictions_out.append(
                {
                    "model": m_name,
                    "details": entry["details"],
                    "pipeline_desc": entry["pipeline_desc"],
                    "predicted_class": str(pred_label),
                    "confidence": confidence,
                    "proba_map": proba_map,
                }
            )
        except Exception as exc:
            st.error(f"Erreur lors de la prédiction avec {m_name} : {exc}")

    if predictions_out:
        # Single-model view
        if len(predictions_out) == 1:
            res = predictions_out[0]
            st.success(
                f"**{res['model']}** ({res['details']}) → Classe prédite pour `{target_col}` : "
                f"**{res['predicted_class']}** (Confiance : **{res['confidence'] * 100:.1f}%**)"
            )
            st.caption(f"Pipeline utilisé : `{res['pipeline_desc']}`")

            proba_df = pd.DataFrame(
                [
                    {"Classe": cls, "Probabilité (%)": round(prob * 100, 2)}
                    for cls, prob in res["proba_map"].items()
                ]
            ).sort_values("Probabilité (%)", ascending=False)

            c_tbl, c_plt = st.columns([1.2, 1.8])
            with c_tbl:
                st.dataframe(proba_df, use_container_width=True, hide_index=True)
            with c_plt:
                fig, ax = plt.subplots(figsize=(6, 3.5))
                ax.barh(proba_df["Classe"], proba_df["Probabilité (%)"], color="#1E90FF")
                ax.set_xlim(0, 105)
                ax.set_xlabel("Probabilité (%)")
                ax.set_title(f"Probabilités prédites — {res['model']}")
                ax.invert_yaxis()
                ax.grid(axis="x", linestyle="--", alpha=0.5)
                plt.tight_layout()
                st.pyplot(fig)
                plt.close(fig)

        # Multi-model comparison view
        else:
            votes = Counter(r["predicted_class"] for r in predictions_out)
            top_class, top_count = votes.most_common(1)[0]
            total_m = len(predictions_out)

            if top_count == total_m:
                st.success(
                    f"✅ **Unanimité ({total_m}/{total_m} modèles)** : tous les modèles prédisent "
                    f"**{top_class}** pour `{target_col}` !"
                )
            else:
                tied = [cls for cls, cnt in votes.items() if cnt == top_count]
                if len(tied) > 1:
                    st.warning(
                        f"⚖️ **Égalité** entre les modèles : {', '.join(f'**{c}**' for c in tied)} "
                        f"({top_count} vote(s) chacun)."
                    )
                else:
                    st.info(
                        f"⚖️ **Vote majoritaire ({top_count}/{total_m} modèles)** : **{top_class}**"
                    )

            # Comparison table
            class_labels = [str(c) for c in all_classes_set]
            comp_rows = []
            for r in predictions_out:
                row = {
                    "Modèle": f"{r['model']} ({r['details']})",
                    "Classe prédite": r["predicted_class"],
                    "Confiance (%)": round(r["confidence"] * 100, 2),
                }
                for cls in class_labels:
                    row[f"P({cls}) %"] = round(r["proba_map"].get(cls, 0.0) * 100, 2)
                comp_rows.append(row)

            st.subheader("Tableau comparatif des prédictions")
            st.dataframe(pd.DataFrame(comp_rows), use_container_width=True, hide_index=True)

            # Grouped bar chart of probabilities across models
            st.subheader("Comparaison des probabilités par modèle")
            chart_df = pd.DataFrame(
                {
                    r["model"]: [r["proba_map"].get(cls, 0.0) * 100 for cls in class_labels]
                    for r in predictions_out
                },
                index=class_labels,
            )

            fig, ax = plt.subplots(figsize=(9, 4.5))
            chart_df.plot(kind="bar", ax=ax)
            ax.set_ylabel("Probabilité (%)")
            ax.set_xlabel(f"Classes de {target_col}")
            ax.set_ylim(0, 105)
            ax.set_title("Probabilités prédites par modèle sur la même observation")
            plt.xticks(rotation=15)
            ax.grid(axis="y", linestyle="--", alpha=0.5)
            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

            with st.expander("Pipelines de prétraitement utilisés par chaque modèle"):
                for r in predictions_out:
                    st.markdown(f"- **{r['model']}**: `{r['pipeline_desc']}`")

render_page_nav(
    prev_page="pages/8_CART.py",
    prev_label="CART",
)
