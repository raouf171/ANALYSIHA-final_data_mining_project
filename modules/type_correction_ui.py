import pandas as pd
import streamlit as st

from modules.type_correction import (
    SUPPORTED_TYPES,
    apply_type_corrections,
    preview_unit_stripping,
    scan_incompatible,
    suggest_types,
)


def _init_wizard_state(dataset_key: str, suggestions: list) -> None:
    if st.session_state.get("_tc_dataset_key") != dataset_key:
        st.session_state["_tc_dataset_key"] = dataset_key
        st.session_state["tc_stage"] = "A"
        st.session_state["tc_decisions"] = {}
        st.session_state["tc_dayfirst"] = True
        st.session_state["tc_cleaned_version"] = 0
        st.session_state["tc_apply_summary"] = None

    decisions = st.session_state["tc_decisions"]
    for s in suggestions:
        col = s["column"]
        if col not in decisions:
            decisions[col] = {
                "column": col,
                "status": "pending",
                "target_type": s["suggested_type"],
                "strip_wrappers": True,
                "strip_units": True,
                "invalid_strategy": "nan",
                "replacements": {},
            }


def _render_stepper(current_stage: str, has_applied: bool) -> None:
    stages = [
        ("A", "Suggestions", "Approve / Decline"),
        ("B", "Clean Values", "Wrappers, Units & Incompatible"),
        ("C", "Apply", "Cast & Save"),
    ]
    order = ["A", "B", "C"]
    cur_idx = order.index(current_stage)
    cols = st.columns(3)
    for idx, (sid, label, short) in enumerate(stages):
        is_current = sid == current_stage
        is_past = idx < cur_idx or (sid == "C" and has_applied)
        with cols[idx]:
            with st.container(border=True):
                if is_current:
                    st.markdown(f"**🔵 Étape {sid} — {label}**")
                elif is_past:
                    st.markdown(f"**✅ Étape {sid} — {label}**")
                else:
                    st.markdown(f"⚪ Étape {sid} — {label}")
                st.caption(short)


@st.fragment
def render_type_correction_section() -> None:
    df = st.session_state["df"]
    dataset_key = st.session_state.get("dataset_name", "Unknown")

    st.header("🛠️ Correction des types avant l'étape Statistiques")
    st.caption(
        "Corrigez les types (wrappers, unités, valeurs incompatibles) avant de passer à l'étape Statistiques."
    )

    suggestions = suggest_types(df)
    _init_wizard_state(dataset_key, suggestions)

    cleaned_version = st.session_state.get("tc_cleaned_version", 0)
    if cleaned_version > 0:
        st.success(f"✅ Types corrigés (v{cleaned_version})")

    stage = st.session_state["tc_stage"]
    decisions = st.session_state["tc_decisions"]
    apply_summary = st.session_state.get("tc_apply_summary")

    # Filter decisions to columns still present in df
    valid_cols = set(df.columns.astype(str))
    for k in list(decisions.keys()):
        if k not in valid_cols:
            del decisions[k]

    _render_stepper(stage, bool(apply_summary))

    # =========================================================
    # STAGE A: Suggestions (Approve / Decline / Override)
    # =========================================================
    if stage == "A":
        if not suggestions:
            st.success(
                "Aucune correction de type nécessaire — tous les types de colonnes sont déjà cohérents."
            )
            if apply_summary:
                st.subheader("Dernier résumé des corrections appliquées")
                summary_df = pd.DataFrame(apply_summary)
                if "wrappers_stripped" in summary_df.columns and (summary_df["wrappers_stripped"] == 0).all():
                    summary_df = summary_df.drop(columns=["wrappers_stripped"])
                if "units_stripped" in summary_df.columns and (summary_df["units_stripped"] == 0).all():
                    summary_df = summary_df.drop(columns=["units_stripped"])
                st.dataframe(summary_df, use_container_width=True)
            return

        def _approve_high_conf():
            for s in suggestions:
                if s["confidence"] >= 0.8 and s["needs_change"]:
                    st.session_state["tc_decisions"][s["column"]]["status"] = "approved"
            st.session_state["tc_apply_summary"] = None

        def _reset_all():
            for s in suggestions:
                st.session_state["tc_decisions"][s["column"]] = {
                    "column": s["column"],
                    "status": "pending",
                    "target_type": s["suggested_type"],
                    "strip_wrappers": True,
                    "strip_units": True,
                    "invalid_strategy": "nan",
                    "replacements": {},
                }
            st.session_state["tc_apply_summary"] = None

        def _set_status(col_name: str, new_status: str):
            st.session_state["tc_decisions"][col_name]["status"] = new_status
            st.session_state["tc_apply_summary"] = None

        def _on_target_change(col_name: str, widget_key: str):
            new_t = st.session_state[widget_key]
            d = st.session_state["tc_decisions"][col_name]
            d["target_type"] = new_t
            d["status"] = "approved"
            d["replacements"] = {}
            st.session_state["tc_apply_summary"] = None

        act_c1, act_c2, _ = st.columns([2, 1.5, 3])
        with act_c1:
            st.button(
                "✅ Approuver haute confiance (≥ 80%)",
                key="tc_approve_high_conf",
                use_container_width=True,
                on_click=_approve_high_conf,
            )
        with act_c2:
            st.button(
                "↻ Tout réinitialiser",
                key="tc_reset_all",
                use_container_width=True,
                on_click=_reset_all,
            )

        with st.container(border=True):
            h_cols = st.columns([1.8, 1.0, 1.4, 1.1, 2.2, 1.7])
            h_cols[0].markdown("**Colonne**")
            h_cols[1].markdown("**Type actuel**")
            h_cols[2].markdown("**Type cible**")
            h_cols[3].markdown("**Source / Conf.**")
            h_cols[4].markdown("**Aperçu / Indices**")
            h_cols[5].markdown("**Décision**")

            for idx, s in enumerate(suggestions):
                col_name = s["column"]
                dec = decisions[col_name]
                r_cols = st.columns([1.8, 1.0, 1.4, 1.1, 2.2, 1.7], vertical_alignment="center")

                r_cols[0].markdown(f"`{col_name}`")
                r_cols[1].markdown(f"`{s['current_dtype']}`")

                with r_cols[2]:
                    cur_target = dec["target_type"]
                    target_idx = (
                        SUPPORTED_TYPES.index(cur_target)
                        if cur_target in SUPPORTED_TYPES
                        else 0
                    )
                    sel_key = f"tc_target_{idx}_{col_name}"
                    st.selectbox(
                        f"Type cible {col_name}",
                        options=list(SUPPORTED_TYPES),
                        index=target_idx,
                        label_visibility="collapsed",
                        key=sel_key,
                        on_change=_on_target_change,
                        args=(col_name, sel_key),
                    )

                conf_pct = int(round(s["confidence"] * 100))
                r_cols[3].markdown(f"`{s['source']}` ({conf_pct}%)")

                with r_cols[4]:
                    hints = []
                    if s.get("unit_category"):
                        hints.append(f"Unité: `{s['unit_category']}`")
                    if s.get("detected_wrappers"):
                        w_str = ", ".join(s["detected_wrappers"].keys())
                        hints.append(f"Wrappers: `{w_str}`")
                    if hints:
                        st.caption(" · ".join(hints))
                    samples = [v for v in (s.get("sample_values") or []) if v is not None][:3]
                    if samples:
                        st.caption("Ex: " + ", ".join(f"`{v}`" for v in samples))

                with r_cols[5]:
                    status = dec["status"]
                    b1, b2 = st.columns(2)
                    with b1:
                        st.button(
                            "✔" if status != "approved" else "✔ OK",
                            key=f"tc_app_{idx}_{col_name}",
                            type="primary" if status == "approved" else "secondary",
                            use_container_width=True,
                            on_click=_set_status,
                            args=(col_name, "approved"),
                        )
                    with b2:
                        st.button(
                            "✖" if status != "declined" else "✖ Non",
                            key=f"tc_dec_{idx}_{col_name}",
                            type="primary" if status == "declined" else "secondary",
                            use_container_width=True,
                            on_click=_set_status,
                            args=(col_name, "declined"),
                        )

        approved = [d for d in decisions.values() if d["status"] == "approved"]
        nav_l, nav_r = st.columns([4, 2])
        with nav_l:
            st.caption(f"{len(approved)} colonne(s) approuvée(s) sur {len(suggestions)} suggestion(s).")
        with nav_r:
            st.button(
                "Continuer vers Nettoyage (Étape B) →",
                type="primary",
                disabled=len(approved) == 0,
                use_container_width=True,
                key="tc_go_b",
                on_click=lambda: st.session_state.__setitem__("tc_stage", "B"),
            )

    # =========================================================
    # STAGE B: Clean Values (Wrappers, Units & Incompatible)
    # =========================================================
    elif stage == "B":
        approved = [d for d in decisions.values() if d["status"] == "approved"]
        if not approved:
            st.warning("Approuvez au moins une colonne à l'étape A avant de continuer.")
            st.button(
                "← Retour à l'étape A",
                key="tc_back_a_empty",
                on_click=lambda: st.session_state.__setitem__("tc_stage", "A"),
            )
            return

        # Date format toggle if any approved column targets datetime
        has_datetime = any(d["target_type"] == "datetime" for d in approved)
        if has_datetime:
            st.session_state["tc_dayfirst"] = st.checkbox(
                "Interpréter les dates avec le jour en premier (DD/MM/YYYY)",
                value=st.session_state.get("tc_dayfirst", True),
                key="tc_dayfirst_chk",
            )

        dayfirst = st.session_state.get("tc_dayfirst", True)

        def _toggle_decision_flag(col_name: str, field: str, widget_key: str):
            st.session_state["tc_decisions"][col_name][field] = st.session_state[widget_key]
            st.session_state["tc_apply_summary"] = None

        # 1. Wrappers & Units preview (only show when wrappers or units are actually detected)
        units_spec = [
            {
                "name": d["column"],
                "target_type": d["target_type"],
                "strip_wrappers": d["strip_wrappers"],
            }
            for d in approved
        ]
        units_preview = preview_unit_stripping(df, units_spec)
        items_with_cleaning = [
            item
            for item in units_preview
            if item["wrappers_stripped_count"] > 0
            or (item["unit_category"] and item["stripped_count"] > 0)
        ]

        if items_with_cleaning:
            st.subheader("1. Nettoyage des wrappers et des unités")
            for idx, item in enumerate(items_with_cleaning):
                col_name = item["column"]
                dec = decisions[col_name]
                has_wrappers = (
                    item["target_type"] in ("int", "float")
                    and item["wrappers_stripped_count"] > 0
                )
                has_units = bool(item["unit_category"]) and item["stripped_count"] > 0

                with st.container(border=True):
                    st.markdown(f"**`{col_name}`** → `{item['target_type']}`")
                    if has_wrappers and has_units:
                        opt_c1, opt_c2 = st.columns(2)
                    else:
                        opt_c1 = opt_c2 = st.container()

                    if has_wrappers:
                        with opt_c1:
                            sw_key = f"tc_sw_{idx}_{col_name}"
                            st.checkbox(
                                f"Supprimer les wrappers ({item['wrappers_stripped_count']} valeur(s))",
                                value=dec["strip_wrappers"],
                                key=sw_key,
                                on_change=_toggle_decision_flag,
                                args=(col_name, "strip_wrappers", sw_key),
                            )

                    if has_units:
                        with opt_c2:
                            su_key = f"tc_su_{idx}_{col_name}"
                            st.checkbox(
                                f"Supprimer les unités — `{item['unit_category']}` ({item['stripped_count']} valeur(s))",
                                value=dec["strip_units"],
                                key=su_key,
                                on_change=_toggle_decision_flag,
                                args=(col_name, "strip_units", su_key),
                            )

                    if has_units:
                        if item["mixed_units"]:
                            units_str = ", ".join(
                                f"{u} ({cnt})" for u, cnt in item["unit_counts"].items()
                            )
                            st.warning(f"⚠️ Unités mixtes détectées : {units_str}")
                        elif item["unit_counts"]:
                            units_str = ", ".join(
                                f"{u} ({cnt})" for u, cnt in item["unit_counts"].items()
                            )
                            st.caption(f"Unités détectées : {units_str}")

                    if has_wrappers and item["wrapper_samples"]:
                        with st.expander(f"Aperçu wrappers ({len(item['wrapper_samples'])})"):
                            st.dataframe(
                                pd.DataFrame(item["wrapper_samples"]),
                                use_container_width=True,
                            )
                    if has_units and item["samples"]:
                        with st.expander(f"Aperçu suppression d'unités ({len(item['samples'])})"):
                            st.dataframe(
                                pd.DataFrame(item["samples"]),
                                use_container_width=True,
                            )

        # 2. Incompatible values scan
        st.subheader(
            "2. Valeurs incompatibles & tokens nuls"
            if items_with_cleaning
            else "Valeurs incompatibles & tokens nuls"
        )
        scan_spec = [
            {
                "name": d["column"],
                "target_type": d["target_type"],
                "strip_wrappers": d["strip_wrappers"],
                "strip_units": d["strip_units"],
            }
            for d in approved
        ]
        scan_results = scan_incompatible(df, scan_spec, dayfirst=dayfirst)

        for idx, scan in enumerate(scan_results):
            col_name = scan["column"]
            dec = decisions[col_name]
            with st.container(border=True):
                st.markdown(
                    f"**`{col_name}`** → `{scan['target_type']}` · "
                    f"Déjà manquantes : `{scan['already_missing']}` · "
                    f"Incompatibles / null-like : `{scan['total_invalid']}` ({scan['invalid_pct']}%)"
                )

                if scan["total_invalid"] == 0:
                    st.success("Aucune valeur incompatible détectée.")
                else:
                    if scan["null_like"]:
                        nl_text = ", ".join(
                            f"`{x['value']}` ({x['count']})" for x in scan["null_like"][:10]
                        )
                        st.caption(f"Tokens null-like détectés : {nl_text}")

                    if scan["other_invalid"]:
                        inv_text = ", ".join(
                            f"`{x['value']}` ({x['count']})" for x in scan["other_invalid"][:10]
                        )
                        st.warning(f"Valeurs incompatibles : {inv_text}")

                    strat = st.radio(
                        f"Stratégie pour {col_name}",
                        options=["nan", "manual"],
                        format_func=lambda v: (
                            "Convertir en NaN (automatique)"
                            if v == "nan"
                            else "Remplacement manuel"
                        ),
                        index=0 if dec["invalid_strategy"] == "nan" else 1,
                        horizontal=True,
                        key=f"tc_strat_{idx}_{col_name}",
                    )
                    dec["invalid_strategy"] = strat

                    if strat == "manual":
                        all_bad = [x["value"] for x in scan["other_invalid"]] + [
                            x["value"] for x in scan["null_like"]
                        ]
                        st.caption("Laissez vide pour convertir la valeur en NaN.")
                        for b_idx, bad_val in enumerate(all_bad[:25]):
                            cur_rep = dec["replacements"].get(bad_val, "")
                            new_rep = st.text_input(
                                f"Remplacer `{bad_val}` par :",
                                value="" if cur_rep is None else str(cur_rep),
                                key=f"tc_rep_{idx}_{b_idx}_{col_name}_{bad_val}",
                            )
                            dec["replacements"][bad_val] = new_rep

        nav_l, _, nav_r = st.columns([2, 2, 2])
        with nav_l:
            st.button(
                "← Retour (Étape A)",
                use_container_width=True,
                key="tc_b_to_a",
                on_click=lambda: st.session_state.__setitem__("tc_stage", "A"),
            )
        with nav_r:
            st.button(
                "Continuer vers Application (Étape C) →",
                type="primary",
                use_container_width=True,
                key="tc_b_to_c",
                on_click=lambda: st.session_state.__setitem__("tc_stage", "C"),
            )

    # =========================================================
    # STAGE C: Apply (Cast & Save)
    # =========================================================
    elif stage == "C":
        approved = [d for d in decisions.values() if d["status"] == "approved"]
        dayfirst = st.session_state.get("tc_dayfirst", True)

        if approved and not apply_summary:
            st.subheader("Récapitulatif des corrections à appliquer")
            units_preview = preview_unit_stripping(
                df,
                [
                    {
                        "name": d["column"],
                        "target_type": d["target_type"],
                        "strip_wrappers": d["strip_wrappers"],
                    }
                    for d in approved
                ],
            )
            preview_by_col = {item["column"]: item for item in units_preview}
            any_wrappers = any(
                preview_by_col.get(d["column"], {}).get("wrappers_stripped_count", 0) > 0
                for d in approved
            )
            any_units = any(
                preview_by_col.get(d["column"], {}).get("stripped_count", 0) > 0
                for d in approved
            )

            plan_rows = []
            for d in approved:
                item = preview_by_col.get(d["column"], {})
                row = {
                    "Colonne": d["column"],
                    "Type cible": d["target_type"],
                }
                if any_wrappers:
                    w_cnt = item.get("wrappers_stripped_count", 0)
                    row["Suppr. wrappers"] = (
                        f"Oui ({w_cnt})" if (w_cnt > 0 and d["strip_wrappers"]) else ("Non" if w_cnt > 0 else "—")
                    )
                if any_units:
                    u_cnt = item.get("stripped_count", 0)
                    row["Suppr. unités"] = (
                        f"Oui ({u_cnt})" if (u_cnt > 0 and d["strip_units"]) else ("Non" if u_cnt > 0 else "—")
                    )
                row["Stratégie invalides"] = (
                    "Remplacement manuel"
                    if d["invalid_strategy"] == "manual"
                    else "Auto NaN"
                )
                plan_rows.append(row)

            st.dataframe(pd.DataFrame(plan_rows), use_container_width=True)

            if st.button(
                "✅ Appliquer les corrections de types",
                type="primary",
                key="tc_apply_btn",
            ):
                columns_spec = [
                    {
                        "name": d["column"],
                        "target_type": d["target_type"],
                        "strip_wrappers": d["strip_wrappers"],
                        "strip_units": d["strip_units"],
                        "invalid_strategy": d["invalid_strategy"],
                        "replacements": d["replacements"],
                    }
                    for d in approved
                ]
                cleaned_df, summary = apply_type_corrections(
                    st.session_state["df"], columns_spec, dayfirst=dayfirst
                )
                st.session_state["df"] = cleaned_df
                st.session_state["tc_cleaned_version"] = (
                    st.session_state.get("tc_cleaned_version", 0) + 1
                )
                st.session_state["tc_apply_summary"] = summary
                st.rerun(scope="app")

        if apply_summary:
            st.subheader("Résultat des corrections appliquées")
            summary_df = pd.DataFrame(apply_summary)
            if "wrappers_stripped" in summary_df.columns and (summary_df["wrappers_stripped"] == 0).all():
                summary_df = summary_df.drop(columns=["wrappers_stripped"])
            if "units_stripped" in summary_df.columns and (summary_df["units_stripped"] == 0).all():
                summary_df = summary_df.drop(columns=["units_stripped"])
            st.dataframe(summary_df, use_container_width=True)

        def _back_to_a():
            st.session_state["tc_stage"] = "A"
            st.session_state["tc_decisions"] = {}

        nav_l, _, nav_r = st.columns([2, 2, 2])
        with nav_l:
            st.button(
                "← Retour (Étape B)",
                use_container_width=True,
                key="tc_c_to_b",
                on_click=lambda: st.session_state.__setitem__("tc_stage", "B"),
            )
        with nav_r:
            st.button(
                "↻ Retour aux suggestions (Étape A)",
                use_container_width=True,
                key="tc_c_to_a",
                on_click=_back_to_a,
            )
