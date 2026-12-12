
import os
import sys
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt # graphiques
import seaborn as sns

sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from modules.general_info import drop_columns_from_df
from modules.navigation import render_page_nav


st.title("🧹 Data Preprocessing")

# 1. LOAD DATASET

if "df" not in st.session_state:
    st.warning("Please import a dataset first.")
    st.stop()

    

# Initialize processed dataset
if "df_processed" not in st.session_state:
    st.session_state["df_processed"] = st.session_state["df"].copy()

df = st.session_state["df_processed"]



st.subheader("Column Data Types")

dtype_info = pd.DataFrame({
    "Column": df.columns,
    "Data Type": df.dtypes.astype(str).values,
    "Unique Values": [
        df[col].nunique() for col in df.columns
    ],
    "Examples": [
        df[col].dropna().unique()[:5].tolist()
        for col in df.columns
    ]
})

st.dataframe(dtype_info, use_container_width=True)



st.info("All operations are applied to a copy of the original dataset.")

# 2. CURRENT DATASET INFORMATION

st.header("1. Current Dataset")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Rows", df.shape[0])

with col2:
    st.metric("Columns", df.shape[1])

with col3:
    st.metric("Missing Values", int(df.isnull().sum().sum()))

st.dataframe(df.head(10), use_container_width=True)

st.info(
    "Missing Values Treatment is performed after the Train/Test split in **Data Separation** "
    "(median/mean/mode fitted strictly on training data) to prevent data leakage."
)

# =====================================
# 2. CATEGORICAL ENCODING
# =====================================

st.header("2. Categorical Encoding")
st.caption(
    "Choose an encoding method for each categorical column below (optional — KNN, C4.5, and CART "
    "already encode automatically in their pipelines, and Naïve Bayes works best on unencoded categories)."
)

encoding_cols = [
    col for col in df.columns
    if df[col].dtype == "object"
    or pd.api.types.is_string_dtype(df[col])
    or isinstance(df[col].dtype, pd.CategoricalDtype)
    or pd.api.types.is_bool_dtype(df[col])
]

if st.session_state.get("enc_notice"):
    st.success(st.session_state["enc_notice"])
    st.session_state["enc_notice"] = None

if encoding_cols:
    enc_methods = {}
    ordinal_orders = {}

    with st.container(border=True):
        h_cols = st.columns([2.0, 1.0, 2.2, 2.2])
        h_cols[0].markdown("**Column**")
        h_cols[1].markdown("**Unique**")
        h_cols[2].markdown("**Examples**")
        h_cols[3].markdown("**Encoding Method**")

        for col in encoding_cols:
            unique_vals = df[col].dropna().unique().tolist()
            examples_str = ", ".join(str(v) for v in unique_vals[:4])
            if len(unique_vals) > 4:
                examples_str += ", …"

            r_cols = st.columns([2.0, 1.0, 2.2, 2.2], vertical_alignment="center")
            r_cols[0].markdown(f"`{col}`")
            r_cols[1].markdown(f"{len(unique_vals)}")
            r_cols[2].caption(examples_str if examples_str else "—")

            with r_cols[3]:
                method = st.selectbox(
                    f"Method for {col}",
                    options=[
                        "None (Keep categorical)",
                        "Ordinal Encoding",
                        "One-Hot Encoding",
                    ],
                    label_visibility="collapsed",
                    key=f"enc_method_{col}",
                )
                enc_methods[col] = method

            if method == "Ordinal Encoding":
                ordinal_orders[col] = st.multiselect(
                    f"Order categories for `{col}` (lowest → highest):",
                    options=unique_vals,
                    default=unique_vals,
                    key=f"enc_order_{col}",
                )

        if st.button("Encode", type="primary", key="apply_batch_encoding_btn"):
            selected_to_encode = {
                c: m for c, m in enc_methods.items() if m != "None (Keep categorical)"
            }
            if not selected_to_encode:
                st.info("Select an encoding method for at least one column.")
            else:
                # Validate ordinal orders before modifying
                validation_error = None
                for c, m in selected_to_encode.items():
                    if m == "Ordinal Encoding":
                        expected_cats = df[c].dropna().unique().tolist()
                        chosen_cats = ordinal_orders.get(c, [])
                        if len(chosen_cats) != len(expected_cats):
                            validation_error = (
                                f"Column '{c}': please include every category exactly once in the order."
                            )
                            break

                if validation_error:
                    st.error(validation_error)
                else:
                    new_df = st.session_state["df_processed"].copy()
                    applied_log = []

                    # Apply Ordinal Encoding first
                    for c, m in selected_to_encode.items():
                        if m == "Ordinal Encoding":
                            mapping = {
                                cat: idx for idx, cat in enumerate(ordinal_orders[c])
                            }
                            new_df[c] = new_df[c].map(mapping)
                            applied_log.append(f"{c} (Ordinal)")

                    # Apply One-Hot Encoding
                    ohe_cols = [
                        c for c, m in selected_to_encode.items() if m == "One-Hot Encoding"
                    ]
                    if ohe_cols:
                        new_df = pd.get_dummies(new_df, columns=ohe_cols, dtype=int)
                        for c in ohe_cols:
                            applied_log.append(f"{c} (One-Hot)")

                    st.session_state["df_processed"] = new_df
                    st.session_state["enc_notice"] = (
                        "Encoding applied to: " + ", ".join(applied_log)
                    )
                    st.rerun()
else:
    st.info("No categorical attributes available for encoding.")






    # =====================================
# OUTLIER DETECTION
# =====================================

st.header("3. Outlier Detection")

numeric_cols = df.select_dtypes(
    include=np.number
).columns.tolist()

# Exclude binary columns
numeric_cols = [
    col for col in numeric_cols
    if df[col].nunique() > 2
]

if numeric_cols:

    selected_col = st.selectbox(
        "Select a numerical attribute",
        numeric_cols,
        key="outlier_column"
    )

    Q1 = df[selected_col].quantile(0.25)
    Q3 = df[selected_col].quantile(0.75)

    IQR = Q3 - Q1

    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR

    outliers = df[
        (df[selected_col] < lower_bound) |
        (df[selected_col] > upper_bound)
    ]

    col1, col2, col3 = st.columns(3)

    col1.metric("Lower Bound", round(lower_bound, 2))
    col2.metric("Upper Bound", round(upper_bound, 2))
    col3.metric("Outliers", len(outliers))

    fig, ax = plt.subplots(figsize=(10, 3))

    ax.boxplot(df[selected_col].dropna(), vert=False)

    ax.set_title(f"Boxplot of {selected_col}")

    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Detected Outliers")
    st.dataframe(outliers, use_container_width=True)

else:
    st.info("No suitable numerical attributes available.")

st.subheader("Outlier Treatment")

treatment_method = st.radio(
    "Choose a treatment method",
    ["Remove Outlier Rows", "Cap Outliers"]
)

if st.button("Apply Outlier Treatment"):

    new_df = st.session_state["df_processed"].copy()

    if treatment_method == "Remove Outlier Rows":

        new_df = new_df[
            (new_df[selected_col] >= lower_bound) &
            (new_df[selected_col] <= upper_bound)
        ]

    else:

        new_df[selected_col] = new_df[selected_col].clip(
            lower=lower_bound,
            upper=upper_bound
        )

    st.session_state["df_processed"] = new_df

    st.success("Outlier treatment applied successfully!")

    st.rerun()






# =====================================
# 4. DESCRIPTIVE STATISTICS
# =====================================

st.header("4. Descriptive Statistics")

st.dataframe(
    df.describe().T,
    use_container_width=True
)

# =====================================
# 5. NUMERICAL ATTRIBUTES DISTRIBUTION
# =====================================

dataset_key = st.session_state.get("dataset_name", "Unknown")

st.header("5. Numerical Attributes Distribution")

num_cols_dist = df.select_dtypes(include=np.number).columns.tolist()

if num_cols_dist:
    fig, ax = plt.subplots(figsize=(12, 8))
    df[num_cols_dist].hist(figsize=(12, 8), bins=30)
    plt.tight_layout()
    st.pyplot(plt.gcf())
    plt.close()
else:
    st.info("No numerical attributes found.")

# =====================================
# 6. CATEGORICAL ATTRIBUTES DISTRIBUTION
# =====================================

st.header("6. Categorical Attributes Distribution")
st.caption(
    "Distribution des modalités (valeur unique, effectif et pourcentage) pour tous les attributs catégoriels"
)

cat_cols_dist = df.select_dtypes(
    include=["object", "category", "string", "bool"]
).columns.tolist()

if cat_cols_dist:
    for row_start in range(0, len(cat_cols_dist), 2):
        grid_cols = st.columns(2)
        for offset, col_name in enumerate(cat_cols_dist[row_start : row_start + 2]):
            total_rows_cat = int(len(df))
            missing_count = int(df[col_name].isna().sum())
            missing_pct = round((missing_count / total_rows_cat) * 100, 1) if total_rows_cat > 0 else 0.0
            series = df[col_name].dropna()
            non_null = int(len(series))
            vc = series.value_counts()
            total_unique = int(len(vc))
            top_vc = vc.head(20)
            truncated = total_unique > 20

            with grid_cols[offset]:
                with st.container(border=True):
                    hdr_l, hdr_r = st.columns([1.8, 2.5], vertical_alignment="center")
                    with hdr_l:
                        st.markdown(f"**`{col_name}`**")
                    with hdr_r:
                        plural = "s" if total_unique > 1 else ""
                        miss_color = "#dc2626" if missing_count > 0 else "#16a34a"
                        st.markdown(
                            f"<div style='text-align:right;font-size:0.82em;line-height:1.4;'>"
                            f"Total : <b>{non_null:,}</b> · <b>{total_unique}</b> valeur{plural} unique{plural}<br>"
                            f"<span style='color:{miss_color};'>Manquantes : <b>{missing_count:,} ({missing_pct}%)</b></span>"
                            f"</div>",
                            unsafe_allow_html=True,
                        )

                    list_container = (
                        st.container(height=280, border=False)
                        if len(top_vc) > 5
                        else st.container(border=False)
                    )
                    with list_container:
                        for val, cnt in top_vc.items():
                            cnt_int = int(cnt)
                            pct = round((cnt_int / non_null) * 100, 1) if non_null > 0 else 0.0
                            val_l, val_r = st.columns([3, 1.5])
                            val_l.markdown(f"`{val}`")
                            val_r.markdown(
                                f"<div style='text-align:right;font-family:monospace;font-size:0.85em;'>"
                                f"<b>{cnt_int:,}</b> <span style='opacity:0.7;'>({pct}%)</span></div>",
                                unsafe_allow_html=True,
                            )
                            st.progress(min(max(pct / 100.0, 0.0), 1.0))

                    if truncated:
                        st.caption(
                            f"Affichage du top 20 sur {total_unique} valeurs uniques."
                        )
else:
    st.info("No categorical attributes found.")

# =====================================
# 7. CORRELATION MATRIX
# =====================================

st.header("7. Correlation Matrix")

if len(num_cols_dist) >= 2:
    corr = df[num_cols_dist].corr()

    fig, ax = plt.subplots(figsize=(11, 7))
    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        ax=ax,
    )
    ax.set_title("Correlation Matrix")
    st.pyplot(fig)
    plt.close(fig)

    # Collinear / Highly Correlated Columns Drop Suggestions
    if st.session_state.get("_corr_dataset_key") != dataset_key:
        st.session_state["_corr_dataset_key"] = dataset_key
        st.session_state["dismissed_corr_pairs"] = []
        st.session_state["corr_completed_drops"] = []
        st.session_state["corr_drop_notice"] = None

    def _drop_corr_col_cb(pair_info, col_to_drop):
        updated_df, dropped = drop_columns_from_df(
            st.session_state["df_processed"], [col_to_drop]
        )
        if dropped:
            st.session_state["df_processed"] = updated_df
            st.session_state["corr_completed_drops"].append(
                {
                    "key": pair_info["key"],
                    "col_a": pair_info["col_a"],
                    "col_b": pair_info["col_b"],
                    "r": pair_info["r"],
                    "dropped_col": col_to_drop,
                }
            )
            st.session_state["corr_drop_notice"] = (
                f"Colonne '{col_to_drop}' supprimée."
            )

    def _ignore_corr_pair_cb(pair_key):
        if pair_key not in st.session_state["dismissed_corr_pairs"]:
            st.session_state["dismissed_corr_pairs"].append(pair_key)

    st.subheader("⚠️ Suggestions de suppression — Colonnes fortement corrélées")
    corr_threshold = st.radio(
        "Seuil |r| :",
        options=[0.80, 0.85, 0.90, 0.95],
        index=1,
        format_func=lambda x: f"{x:.2f}",
        horizontal=True,
        key="corr_threshold_radio",
    )

    if st.session_state.get("corr_drop_notice"):
        cn_col, cx_col = st.columns([10, 1], vertical_alignment="center")
        with cn_col:
            st.success(st.session_state["corr_drop_notice"])
        with cx_col:
            st.button(
                "✖",
                key="close_corr_notice_btn",
                on_click=lambda: st.session_state.__setitem__("corr_drop_notice", None),
            )

    dismissed_corr = st.session_state.get("dismissed_corr_pairs", [])
    completed_corr_drops = st.session_state.get("corr_completed_drops", [])

    correlated_pairs = []
    corr_cols = corr.columns.tolist()
    for i in range(len(corr_cols)):
        for j in range(i + 1, len(corr_cols)):
            r_val = corr.iloc[i, j]
            if pd.notna(r_val) and np.isfinite(r_val) and abs(float(r_val)) >= corr_threshold:
                col_a = str(corr_cols[i])
                col_b = str(corr_cols[j])
                pair_key = f"{col_a}__{col_b}"
                if pair_key not in dismissed_corr:
                    correlated_pairs.append(
                        {
                            "key": pair_key,
                            "col_a": col_a,
                            "col_b": col_b,
                            "r": float(r_val),
                            "abs_r": abs(float(r_val)),
                        }
                    )
    correlated_pairs.sort(key=lambda item: item["abs_r"], reverse=True)

    if not correlated_pairs and not completed_corr_drops:
        st.success(
            f"✅ Aucune paire fortement corrélée détectée au seuil |r| ≥ {corr_threshold:.2f}."
        )
    else:
        if correlated_pairs:
            st.caption(
                "Les variables redondantes peuvent dégrader KNN et Naive Bayes. "
                "Choisissez quelle colonne supprimer dans chaque paire (aucune suppression automatique) :"
            )

        for p_idx, pair in enumerate(correlated_pairs):
            with st.container(border=True):
                p_info, p_btn_a, p_btn_b, p_ign = st.columns(
                    [3.0, 1.8, 1.8, 1.0], vertical_alignment="center"
                )
                r_color = "red" if pair["r"] > 0 else "blue"
                p_info.markdown(
                    f"`{pair['col_a']}` ↔ `{pair['col_b']}` · :{r_color}[**r = {pair['r']:.2f}**]"
                )
                with p_btn_a:
                    st.button(
                        f"🗑️ Drop {pair['col_a']}",
                        key=f"corr_drop_a_{p_idx}_{pair['key']}",
                        use_container_width=True,
                        on_click=_drop_corr_col_cb,
                        args=(pair, pair["col_a"]),
                    )
                with p_btn_b:
                    st.button(
                        f"🗑️ Drop {pair['col_b']}",
                        key=f"corr_drop_b_{p_idx}_{pair['key']}",
                        type="primary",
                        use_container_width=True,
                        on_click=_drop_corr_col_cb,
                        args=(pair, pair["col_b"]),
                    )
                with p_ign:
                    st.button(
                        "Ignorer",
                        key=f"corr_ign_{p_idx}_{pair['key']}",
                        use_container_width=True,
                        on_click=_ignore_corr_pair_cb,
                        args=(pair["key"],),
                    )

        for item in completed_corr_drops:
            with st.container(border=True):
                c_left, c_right = st.columns([3.5, 2.0], vertical_alignment="center")
                a_disp = (
                    f"~~`{item['col_a']}`~~"
                    if item["dropped_col"] == item["col_a"]
                    else f"`{item['col_a']}`"
                )
                b_disp = (
                    f"~~`{item['col_b']}`~~"
                    if item["dropped_col"] == item["col_b"]
                    else f"`{item['col_b']}`"
                )
                c_left.markdown(f"{a_disp} ↔ {b_disp} · `r = {item['r']:.2f}`")
                c_right.markdown(
                    f":green[✅ Done · '{item['dropped_col']}' supprimée]"
                )
else:
    st.info("At least two numerical attributes are required.")

# RESET DATASET

st.divider()

st.subheader("Reset Preprocessing")

if st.button("Reset to Original Dataset"):

    st.session_state["df_processed"] = (
        st.session_state["df"].copy()
    )

    st.success("Dataset restored to its original state.")

    st.rerun()

# =====================================
# 6. FINAL DATASET
# =====================================

st.divider()

st.header("4. Processed Dataset")

df = st.session_state["df_processed"]

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Rows", df.shape[0])

with col2:
    st.metric("Columns", df.shape[1])

with col3:
    st.metric("Remaining Missing Values", int(df.isnull().sum().sum()))

st.dataframe(df.head(10), use_container_width=True)

render_page_nav(
    prev_page="pages/2_Data_Exploration.py",
    prev_label="Data Exploration",
    next_page="pages/4_Data_Separation.py",
    next_label="Data Separation",
)
