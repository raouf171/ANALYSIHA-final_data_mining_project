import streamlit as st


def render_page_nav(
    prev_page: str | None = None,
    prev_label: str | None = None,
    next_page: str | None = None,
    next_label: str | None = None,
) -> None:
    """Render Back / Next navigation buttons at the bottom of a page."""
    st.divider()
    left_col, _, right_col = st.columns([2.2, 3.6, 2.2])

    with left_col:
        if prev_page:
            label = f"← Back: {prev_label}" if prev_label else "← Back"
            if st.button(label, use_container_width=True, key=f"nav_back_{prev_page}"):
                st.switch_page(prev_page)

    with right_col:
        if next_page:
            label = f"Next: {next_label} →" if next_label else "Next →"
            if st.button(
                label,
                type="primary",
                use_container_width=True,
                key=f"nav_next_{next_page}",
            ):
                st.switch_page(next_page)
