
from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st


# =====================================================
# WARNA DASHBOARD
# =====================================================

TEAL = "#0F8B7D"
RED = "#DC5555"
DARK = "#102A35"


# =====================================================
# BANNER DATA SIMULASI
# =====================================================

def render_synthetic_banner(is_synthetic: bool) -> None:
    """Menampilkan peringatan jika menggunakan data simulasi."""

    if is_synthetic:
        st.warning(
            "Sebagian data yang digunakan merupakan data simulasi. "
            "Hasil analisis bukan representasi data kredit aktual."
        )


# =====================================================
# GRAFIK SHAP
# =====================================================

def plot_applicant_shap_bar(
    exp_df: pd.DataFrame,
    top_n: int = 10
):
    """Membuat grafik kontribusi SHAP untuk analisis risiko pemohon."""

    subset = exp_df.head(top_n).iloc[::-1]

    colors = [
        RED if value >= 0 else TEAL
        for value in subset["shap_value"]
    ]

    fig, ax = plt.subplots(figsize=(9, 5))

    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    ax.barh(
        subset["feature"],
        subset["shap_value"],
        color=colors,
        height=0.65
    )

    ax.axvline(
        0,
        color=DARK,
        linewidth=1.2
    )

    ax.set_xlabel(
        "Kontribusi terhadap Risiko",
        fontsize=10,
        color=DARK
    )

    ax.set_title(
        "Faktor yang Memengaruhi Risiko Kredit",
        fontsize=14,
        fontweight="bold",
        color=DARK,
        pad=15
    )

    ax.tick_params(
        axis="both",
        labelsize=9,
        colors=DARK
    )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)

    ax.grid(
        axis="x",
        linestyle="--",
        alpha=0.2
    )

    fig.tight_layout()

    return fig


# =====================================================
# METRIC CARD
# =====================================================

def render_metric_card(
    title: str,
    value: str,
    description: str = ""
) -> None:
    """Menampilkan kartu statistik modern."""

    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{title}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-caption">{description}</div>
        </div>
        """,
        unsafe_allow_html=True
    )


# =====================================================
# FOOTER
# =====================================================

def render_footer() -> None:
    """Menampilkan footer dashboard."""

    st.markdown(
        """
        <div class="footer">
            AI Credit Risk Prediction |
            Machine Learning & Data Analytics
        </div>
        """,
        unsafe_allow_html=True
    )
