
import os
import sys
import streamlit as st
import pandas as pd
import numpy as np

sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from modules.general_info import drop_columns_from_df, get_general_info
from modules.navigation import render_page_nav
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
    st.header("🔡 Normalisation du texte (minuscules & suppression des espaces en trop)")
    st.caption(
        "Uniformise les colonnes textuelles et catégorielles en supprimant les espaces en trop et en convertissant en minuscules "
        "(ex. `  Alger   Centre ` → `alger centre`) pour éviter les doublons."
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

st.success("Data exploration completed.")

render_page_nav(
    prev_page="app.py",
    prev_label="Home",
    next_page="pages/3_Preprocessing.py",
    next_label="Preprocessing",
)
