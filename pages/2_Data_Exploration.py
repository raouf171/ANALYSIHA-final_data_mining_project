
import os
import sys
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from modules.general_info import drop_columns_from_df, get_general_info
from modules.text_normalization import apply_lowercase_strings, preview_lowercase_strings
from modules.type_correction_ui import render_type_correction_section

st.title("🔍 Data Exploration")

if "df" not in st.session_state:
    st.warning("Please import a dataset")
    st.stop()

df = st.session_state["df"]

st.caption(f"Dataset: {st.session_state.get('dataset_name', 'Unknown')}")

# 1. DATASET OVERVIEW

st.header("1. Dataset Overview")

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric("Rows", df.shape[0])

with col2:
    st.metric("Columns", df.shape[1])

with col3:
    st.metric("Missing Values", int(df.isnull().sum().sum()))

with col4:
    st.metric("Duplicates", int(df.duplicated().sum()))

st.subheader("Dataset Preview")
st.dataframe(df.head(), use_container_width=True)

# =====================================
# INFORMATIONS GÉNÉRALES (TYPES & VALEURS NON NULLES)
# =====================================

dataset_key = st.session_state.get("dataset_name", "Unknown")
if st.session_state.get("_gen_info_dataset_key") != dataset_key:
    st.session_state["_gen_info_dataset_key"] = dataset_key
    st.session_state["dismissed_drop_cols"] = []
    st.session_state["dropped_info_rows"] = []
    st.session_state["dropped_notice"] = None
    st.session_state["show_raw_df_info"] = False

st.header("Informations générales (types & valeurs non nulles)")
st.caption(
    "Nombre de valeurs non nulles, valeurs manquantes, type par colonne et alertes de suppression"
)

info_data = get_general_info(df)
dismissed_drops = st.session_state.get("dismissed_drop_cols", [])
dropped_rows = st.session_state.get("dropped_info_rows", [])
active_drop_suggestions = [
    s for s in info_data["drop_suggestions"] if s["column"] not in dismissed_drops
]


def _handle_drop_columns(cols_to_drop):
    if not cols_to_drop:
        return
    current_info = get_general_info(st.session_state["df"])
    snapshot = [c for c in current_info["columns"] if c["column"] in cols_to_drop]
    updated_df, dropped = drop_columns_from_df(st.session_state["df"], cols_to_drop)
    if dropped:
        st.session_state["df"] = updated_df
        existing_names = {r["column"] for r in st.session_state["dropped_info_rows"]}
        for row in snapshot:
            if row["column"] in dropped and row["column"] not in existing_names:
                st.session_state["dropped_info_rows"].append(row)
        st.session_state["dropped_notice"] = (
            f"{len(dropped)} colonne(s) supprimée(s) : {', '.join(dropped)}"
        )


def _ignore_drop_col(col_name: str):
    if col_name not in st.session_state["dismissed_drop_cols"]:
        st.session_state["dismissed_drop_cols"].append(col_name)


if active_drop_suggestions:
    alert_col, drop_all_col = st.columns([4, 1.5], vertical_alignment="center")
    with alert_col:
        n_sugg = len(active_drop_suggestions)
        plural = "s" if n_sugg > 1 else ""
        st.warning(
            f"**{n_sugg} colonne{plural} suggérée{plural} à la suppression**\n\n"
            'Règles détectées : nom "Unnamed", > 60% de valeurs vides, ou une seule valeur unique. '
            "Aucune suppression automatique — confirmez ci-dessous."
        )
    with drop_all_col:
        st.button(
            f"🗑️ Supprimer toutes les suggestions ({len(active_drop_suggestions)})",
            type="primary",
            use_container_width=True,
            key="drop_all_suggestions_btn",
            on_click=_handle_drop_columns,
            args=([s["column"] for s in active_drop_suggestions],),
        )

if st.session_state.get("dropped_notice"):
    notice_col, close_col = st.columns([10, 1], vertical_alignment="center")
    with notice_col:
        st.success(st.session_state["dropped_notice"])
    with close_col:
        st.button(
            "✖",
            key="close_dropped_notice_btn",
            on_click=lambda: st.session_state.__setitem__("dropped_notice", None),
        )

toggle_label = (
    "Voir tableau structuré"
    if st.session_state["show_raw_df_info"]
    else "Voir sortie console df.info()"
)
st.button(
    toggle_label,
    key="toggle_raw_df_info_btn",
    on_click=lambda: st.session_state.__setitem__(
        "show_raw_df_info", not st.session_state["show_raw_df_info"]
    ),
)

if st.session_state["show_raw_df_info"]:
    st.code(info_data["raw"], language="text")
else:
    with st.container(border=True):
        h_cols = st.columns([0.5, 2.0, 1.5, 1.6, 1.2, 3.2])
        h_cols[0].markdown("**#**")
        h_cols[1].markdown("**Colonne**")
        h_cols[2].markdown("**Non-Null Count**")
        h_cols[3].markdown("**Valeurs Manquantes**")
        h_cols[4].markdown("**Dtype**")
        h_cols[5].markdown("**Alerte / Action**")

        for col_info in info_data["columns"]:
            col_name = col_info["column"]
            is_suggested = (
                bool(col_info["suggest_drop"]) and col_name not in dismissed_drops
            )
            r_cols = st.columns([0.5, 2.0, 1.5, 1.6, 1.2, 3.2], vertical_alignment="center")
            r_cols[0].markdown(f"`{col_info['index']}`")
            r_cols[1].markdown(f"`{col_name}`")
            r_cols[2].markdown(f"{col_info['non_null_count']:,} non-null")
            if col_info["null_count"] > 0:
                r_cols[3].markdown(
                    f":red[{col_info['null_count']:,} ({col_info['null_pct']}%)]"
                )
            else:
                r_cols[3].markdown(":green[0 (0%)]")
            r_cols[4].markdown(f"`{col_info['dtype']}`")

            with r_cols[5]:
                if is_suggested:
                    reasons_text = " · ".join(
                        f"⚠️ {reason}" for reason in col_info["drop_reasons"]
                    )
                    st.caption(reasons_text)
                    btn_c1, btn_c2 = st.columns(2)
                    with btn_c1:
                        st.button(
                            "🗑️ Supprimer",
                            key=f"drop_col_{col_name}",
                            type="primary",
                            use_container_width=True,
                            on_click=_handle_drop_columns,
                            args=([col_name],),
                        )
                    with btn_c2:
                        st.button(
                            "Ignorer",
                            key=f"ignore_col_{col_name}",
                            use_container_width=True,
                            on_click=_ignore_drop_col,
                            args=(col_name,),
                        )
                else:
                    st.markdown(":gray[OK]")

        for dropped_col in dropped_rows:
            r_cols = st.columns([0.5, 2.0, 1.5, 1.6, 1.2, 3.2], vertical_alignment="center")
            r_cols[0].markdown("—")
            r_cols[1].markdown(f"~~`{dropped_col['column']}`~~")
            r_cols[2].markdown(f":gray[{dropped_col['non_null_count']:,} non-null]")
            r_cols[3].markdown(
                f":gray[{dropped_col['null_count']:,} ({dropped_col['null_pct']}%)]"
            )
            r_cols[4].markdown(f"`{dropped_col['dtype']}`")
            r_cols[5].markdown(":green[✅ Done · Supprimée]")

# =====================================
# CORRECTION DES TYPES AVANT L'ÉTAPE STATISTIQUES
# =====================================

render_type_correction_section()

# =====================================
# NORMALISATION EN MINUSCULES (STR -> LOWERCASE)
# =====================================

if st.session_state.get("_lower_dataset_key") != dataset_key:
    st.session_state["_lower_dataset_key"] = dataset_key
    st.session_state["lower_applied_report"] = None


def _apply_lowercase_callback():
    cleaned_df, report_applied = apply_lowercase_strings(st.session_state["df"])
    st.session_state["df"] = cleaned_df
    st.session_state["lower_applied_report"] = report_applied


lower_report = preview_lowercase_strings(df)

if lower_report["text_columns_count"] > 0:
    st.header("🔡 Normalisation en minuscules (str → lowercase)")
    st.caption(
        "Uniformise les colonnes textuelles et catégorielles (ex. `Alger` → `alger`) pour éviter les doublons de casse."
    )

    applied_lower_report = st.session_state.get("lower_applied_report")
    is_all_lower = lower_report["all_lowercase"]

    if is_all_lower:
        st.success("✅ All string data are in lowercase")
        if applied_lower_report and applied_lower_report["total_modified_cells"] > 0:
            mod_cols = [c for c in applied_lower_report["columns"] if c["modified_count"] > 0]
            st.caption(
                f"{applied_lower_report['total_modified_cells']:,} value(s) converted to lowercase across {len(mod_cols)} column(s)."
            )
            for row_start in range(0, len(mod_cols), 2):
                g_cols = st.columns(2)
                for offset, col_info in enumerate(mod_cols[row_start : row_start + 2]):
                    with g_cols[offset]:
                        with st.container(border=True):
                            st.markdown(
                                f"**`{col_info['column']}`** · :green[{col_info['modified_count']} modified]"
                            )
                            if col_info["samples"]:
                                st.dataframe(
                                    pd.DataFrame(col_info["samples"][:6]),
                                    use_container_width=True,
                                    hide_index=True,
                                )
        else:
            n_tc = lower_report["text_columns_count"]
            st.caption(
                f"All {n_tc} string/categorical column{'s are' if n_tc > 1 else ' is'} already in lowercase — 0 values needed modification."
            )
    else:
        n_cells = lower_report["total_modified_cells"]
        mod_cols = [c for c in lower_report["columns"] if c["modified_count"] > 0]

        lw_info, lw_btn = st.columns([4, 1.8], vertical_alignment="center")
        with lw_info:
            st.warning(
                f"**{n_cells:,} cell{'s' if n_cells > 1 else ''} with uppercase** across **{len(mod_cols)}** column{'s' if len(mod_cols) > 1 else ''}."
            )
        with lw_btn:
            st.button(
                "🔡 Convert all strings to lowercase",
                type="primary",
                use_container_width=True,
                key="apply_lowercase_btn",
                on_click=_apply_lowercase_callback,
            )

        for row_start in range(0, len(mod_cols), 2):
            g_cols = st.columns(2)
            for offset, col_info in enumerate(mod_cols[row_start : row_start + 2]):
                with g_cols[offset]:
                    with st.container(border=True):
                        st.markdown(
                            f"**`{col_info['column']}`** · :orange[{col_info['modified_count']} to modify]"
                        )
                        if col_info["samples"]:
                            st.dataframe(
                                pd.DataFrame(col_info["samples"][:6]),
                                use_container_width=True,
                                hide_index=True,
                            )

# =====================================
# SUPPRESSION DES LIGNES DUPLIQUÉES
# =====================================

if st.session_state.get("_dup_dataset_key") != dataset_key:
    st.session_state["_dup_dataset_key"] = dataset_key
    st.session_state["dup_removed_notice"] = None


def _delete_duplicates_callback():
    cur_df = st.session_state["df"]
    n_dup = int(cur_df.duplicated(keep="first").sum())
    if n_dup > 0:
        plural_str = "s" if n_dup > 1 else ""
        st.session_state["df"] = cur_df.drop_duplicates(keep="first").reset_index(drop=True)
        st.session_state["dup_removed_notice"] = (
            f"✅ {n_dup} ligne{plural_str} dupliquée{plural_str} supprimée{plural_str} avec succès."
        )


st.header("🧹 Détection et suppression des lignes dupliquées")
st.caption(
    "Recherche automatique des doublons exacts — aperçu des lignes concernées avant confirmation de suppression."
)

if st.session_state.get("dup_removed_notice"):
    n_col, x_col = st.columns([10, 1], vertical_alignment="center")
    with n_col:
        st.success(st.session_state["dup_removed_notice"])
    with x_col:
        st.button(
            "✖",
            key="close_dup_notice_btn",
            on_click=lambda: st.session_state.__setitem__("dup_removed_notice", None),
        )

dup_to_remove = int(df.duplicated(keep="first").sum())
dup_all_mask = df.duplicated(keep=False)

if dup_to_remove == 0:
    st.success("✅ Aucune ligne dupliquée détectée dans le dataset.")
else:
    dup_df = df[dup_all_mask].copy()
    dup_df.insert(0, "Row Index", dup_df.index)
    dup_df["Statut"] = [
        "Doublon (à supprimer)" if is_dup else "Original (conservé)"
        for is_dup in df.duplicated(keep="first")[dup_all_mask]
    ]

    warn_col, btn_col = st.columns([4, 1.8], vertical_alignment="center")
    with warn_col:
        plural = "s" if dup_to_remove > 1 else ""
        st.warning(
            f"**{dup_to_remove} ligne{plural} dupliquée{plural} détectée{plural}** "
            f"({int(dup_all_mask.sum())} lignes impliquées au total). "
            "Aucune suppression automatique — vérifiez les doublons ci-dessous puis confirmez."
        )
    with btn_col:
        st.button(
            f"🗑️ Supprimer les doublons ({dup_to_remove})",
            type="primary",
            use_container_width=True,
            key="confirm_delete_duplicates_btn",
            on_click=_delete_duplicates_callback,
        )

    st.dataframe(dup_df, use_container_width=True, hide_index=True)

# =====================================
# 2. DESCRIPTIVE STATISTICS
# =====================================

st.header("2. Descriptive Statistics")

st.dataframe(
    df.describe().T,
    use_container_width=True
)

# =====================================
# 3. NUMERICAL DISTRIBUTIONS
# =====================================

st.header("3. Numerical Attributes Distribution")

num_cols = df.select_dtypes(include=np.number).columns.tolist()

if num_cols:

    fig, ax = plt.subplots(figsize=(12, 8))

    df[num_cols].hist(
        figsize=(12, 8),
        bins=30
    )

    plt.tight_layout()

    st.pyplot(plt.gcf())
    plt.close()

else:
    st.info("No numerical attributes found.")


# 4. CATEGORICAL DISTRIBUTIONS
st.header("4. Categorical Attributes Distribution")
st.caption(
    "Distribution des modalités (valeur unique, effectif et pourcentage) pour tous les attributs catégoriels"
)

cat_cols = df.select_dtypes(
    include=["object", "category", "string", "bool"]
).columns.tolist()

if cat_cols:
    for row_start in range(0, len(cat_cols), 2):
        grid_cols = st.columns(2)
        for offset, col_name in enumerate(cat_cols[row_start : row_start + 2]):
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

# 5. CORRELATION MATRIX

st.header("5. Correlation Matrix")

if len(num_cols) >= 2:

    corr = df[num_cols].corr()

    fig, ax = plt.subplots(figsize=(11, 7))

    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        ax=ax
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
            if st.button("✖", key="close_corr_notice_btn"):
                st.session_state["corr_drop_notice"] = None
                st.rerun()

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
                    if st.button(
                        f"🗑️ Drop {pair['col_a']}",
                        key=f"corr_drop_a_{p_idx}_{pair['key']}",
                        use_container_width=True,
                    ):
                        updated_df, dropped = drop_columns_from_df(
                            st.session_state["df"], [pair["col_a"]]
                        )
                        if dropped:
                            st.session_state["df"] = updated_df
                            st.session_state["corr_completed_drops"].append(
                                {
                                    "key": pair["key"],
                                    "col_a": pair["col_a"],
                                    "col_b": pair["col_b"],
                                    "r": pair["r"],
                                    "dropped_col": pair["col_a"],
                                }
                            )
                            st.session_state["corr_drop_notice"] = (
                                f"Colonne '{pair['col_a']}' supprimée."
                            )
                            st.rerun()
                with p_btn_b:
                    if st.button(
                        f"🗑️ Drop {pair['col_b']}",
                        key=f"corr_drop_b_{p_idx}_{pair['key']}",
                        type="primary",
                        use_container_width=True,
                    ):
                        updated_df, dropped = drop_columns_from_df(
                            st.session_state["df"], [pair["col_b"]]
                        )
                        if dropped:
                            st.session_state["df"] = updated_df
                            st.session_state["corr_completed_drops"].append(
                                {
                                    "key": pair["key"],
                                    "col_a": pair["col_a"],
                                    "col_b": pair["col_b"],
                                    "r": pair["r"],
                                    "dropped_col": pair["col_b"],
                                }
                            )
                            st.session_state["corr_drop_notice"] = (
                                f"Colonne '{pair['col_b']}' supprimée."
                            )
                            st.rerun()
                with p_ign:
                    if st.button(
                        "Ignorer",
                        key=f"corr_ign_{p_idx}_{pair['key']}",
                        use_container_width=True,
                    ):
                        st.session_state["dismissed_corr_pairs"].append(pair["key"])
                        st.rerun()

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

st.success("Data exploration completed.")
