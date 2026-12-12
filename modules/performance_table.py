import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st


def render_performance_table(
    accuracy: float,
    precision: float,
    recall: float,
    f1: float,
    title: str = "Tableau des Mesures de Performance",
) -> None:
    """Render the styled blue-gradient Model Performance table matching Naive Bayes."""
    metrics_df = pd.DataFrame({
        "Mesure": [
            "Accuracy",
            "Precision",
            "Recall",
            "F1-Score",
        ],
        "Valeur": [
            f"{accuracy:.4f}",
            f"{precision:.4f}",
            f"{recall:.4f}",
            f"{f1:.4f}",
        ],
    })

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.axis("tight")
    ax.axis("off")

    table = ax.table(
        cellText=metrics_df.values,
        colLabels=metrics_df.columns,
        loc="center",
        cellLoc="center",
    )

    table.auto_set_font_size(False)
    table.set_fontsize(14)
    table.auto_set_column_width(col=list(range(2)))
    table.scale(2, 2)

    colors = ["#ADD8E6", "#7AC9F1", "#4BB4FF", "#1E90FF"]
    for i, color in enumerate(colors):
        for j in range(2):
            table[(i + 1, j)].set_facecolor(color)

    ax.set_title(title, fontsize=14, pad=20)

    st.pyplot(fig)
    plt.close(fig)
