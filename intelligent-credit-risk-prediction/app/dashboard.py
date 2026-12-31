
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

from config import FEATURE_COLUMNS, MODELS_DIR, REPORTS_DIR, TARGET_COLUMN
from src.data_loader import load_credit_data


# =====================================================
# KONFIGURASI
# =====================================================

TEAL = "#0F8B7D"
DARK = "#102A35"
RED = "#DC5555"
AMBER = "#E6A23C"
BG = "#F5F8FA"

LABELS = {
    "person_age": "Umur",
    "person_income": "Pendapatan per tahun",
    "person_emp_length": "Lama bekerja (tahun)",
    "loan_amnt": "Jumlah pinjaman",
    "loan_int_rate": "Suku bunga (%)",
    "loan_percent_income": "Rasio pinjaman / pendapatan",
    "previous_defaults": "Pernah gagal bayar",
    "credit_score": "Skor kredit",
}

st.set_page_config(
    page_title="AI Credit Risk Prediction",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =====================================================
# DESAIN DASHBOARD
# =====================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: #F5F8FA;
}

[data-testid="stSidebar"] {
    background: #102A35;
}

[data-testid="stSidebar"] * {
    color: #FFFFFF;
}

[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
    color: #D6E5E8;
}

.main-title {
    font-size: 32px;
    font-weight: 800;
    color: #102A35;
    margin-bottom: 4px;
}

.subtitle {
    font-size: 14px;
    color: #718096;
    margin-bottom: 25px;
}

.section-title {
    font-size: 21px;
    font-weight: 700;
    color: #102A35;
    margin-top: 15px;
    margin-bottom: 12px;
}

.metric-card {
    background: white;
    padding: 20px;
    border-radius: 14px;
    border: 1px solid #E5ECEF;
    box-shadow: 0 3px 12px rgba(0,0,0,0.03);
}

.metric-label {
    color: #718096;
    font-size: 13px;
}

.metric-value {
    font-size: 27px;
    font-weight: 800;
    color: #102A35;
}

.metric-caption {
    color: #8A9AA3;
    font-size: 12px;
}

[data-testid="stMetric"] {
    background: white;
    padding: 17px;
    border-radius: 13px;
    border: 1px solid #E5ECEF;
}

div.stButton > button,
div.stFormSubmitButton > button {
    background: #0F8B7D;
    color: white;
    border-radius: 9px;
    border: none;
    font-weight: 600;
    padding: 10px 20px;
}

div.stButton > button:hover,
div.stFormSubmitButton > button:hover {
    background: #08685E;
    color: white;
}

div[data-testid="stForm"] {
    background: white;
    padding: 22px;
    border: 1px solid #E5ECEF;
    border-radius: 14px;
}

div[data-testid="stDataFrame"] {
    border-radius: 12px;
}

.risk-box {
    background: white;
    padding: 24px;
    border-radius: 15px;
    border: 1px solid #E5ECEF;
    margin: 15px 0;
}

.risk-number {
    font-size: 38px;
    font-weight: 800;
}

.footer {
    text-align: center;
    color: #8999A1;
    font-size: 12px;
    padding: 25px 0 10px;
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# LOAD MODEL DAN DATA
# =====================================================

@st.cache_resource
def load_models(stamp):
    model_path = MODELS_DIR / "v2"

    bundle = joblib.load(model_path / "bundle.joblib")
    split = joblib.load(model_path / "split.joblib")

    return bundle, split


@st.cache_data
def load_data():
    df, synthetic = load_credit_data()
    return df[FEATURE_COLUMNS + [TARGET_COLUMN]], synthetic


@st.cache_data
def test_probs(stamp):
    bundle, split = load_models(stamp)

    Xt = bundle["fe"].transform(split[1])
    probs = bundle["final"].predict_proba(Xt)[:, 1]

    return probs, np.asarray(split[3])


path = MODELS_DIR / "v2" / "bundle.joblib"

if not path.exists():
    st.error(
        "Model belum ditemukan. Jalankan notebook pelatihan "
        "model terlebih dahulu."
    )
    st.stop()

stamp = path.stat().st_mtime

bundle, split = load_models(stamp)
df, synthetic = load_data()

threshold = float(bundle["threshold"])


# =====================================================
# SIDEBAR
# =====================================================

with st.sidebar:

    st.markdown("## 💳 Credit AI")
    st.caption("Intelligent Risk Assessment")

    st.markdown("---")

    page = st.radio(
        "MENU UTAMA",
        [
            "🏠 Dashboard",
            "🔍 Cek Pemohon",
            "📊 Performa Model",
            "📁 Data Pinjaman"
        ]
    )

    st.markdown("---")

    st.markdown("### Model Aktif")
    st.success(str(bundle["best_name"]))

    st.caption("Model Machine Learning terkalibrasi")

    st.markdown("---")
    st.caption("AI Credit Risk Prediction")
    st.caption("Machine Learning Project")


# =====================================================
# HEADER
# =====================================================

st.markdown(
    '<div class="main-title">AI Credit Risk Prediction</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Intelligent Machine Learning System for Credit Risk Assessment'
    '</div>',
    unsafe_allow_html=True
)

if synthetic or split[4]:
    st.warning(
        "Sebagian tampilan menggunakan data simulasi. "
        "Hasil bukan representasi data kredit nyata."
    )


# =====================================================
# DASHBOARD UTAMA
# =====================================================

if page == "🏠 Dashboard":

    st.markdown("### Ringkasan Sistem")

    a, b, c, d = st.columns(4)

    a.metric("Total Data", f"{len(df):,}")
    b.metric("Jumlah Fitur", len(FEATURE_COLUMNS))
    c.metric(
        "Tingkat Gagal Bayar",
        f"{df[TARGET_COLUMN].mean():.1%}"
    )
    d.metric("Threshold Model", f"{threshold:.1%}")

    st.markdown("---")

    left, right = st.columns([1.4, 1])

    with left:
        st.markdown("### Distribusi Status Kredit")

        status = pd.DataFrame({
            "Status": ["Lancar", "Gagal Bayar"],
            "Jumlah": [
                int((df[TARGET_COLUMN] == 0).sum()),
                int((df[TARGET_COLUMN] == 1).sum())
            ]
        })

        chart = alt.Chart(status).mark_bar(
            cornerRadiusTopLeft=6,
            cornerRadiusTopRight=6
        ).encode(
            x=alt.X("Status:N", title=None),
            y=alt.Y("Jumlah:Q", title="Jumlah pemohon"),
            color=alt.Color(
                "Status:N",
                scale=alt.Scale(
                    domain=["Lancar", "Gagal Bayar"],
                    range=[TEAL, RED]
                ),
                legend=None
            ),
            tooltip=["Status", "Jumlah"]
        ).properties(height=280)

        st.altair_chart(chart, use_container_width=True)

    with right:
        st.markdown("### Informasi Model")

        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-label">Algoritma Terbaik</div>
                <div class="metric-value" style="font-size:22px">
                    {bundle['best_name']}
                </div>
                <br>
                <div class="metric-label">Threshold Prediksi</div>
                <div class="metric-value">{threshold:.1%}</div>
                <br>
                <div class="metric-label">Jumlah Fitur</div>
                <div class="metric-value">{len(FEATURE_COLUMNS)}</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    st.markdown("### Gambaran Sistem")

    st.info(
        "Sistem ini menggunakan Machine Learning untuk "
        "memperkirakan kemungkinan gagal bayar berdasarkan "
        "karakteristik dan riwayat pemohon pinjaman."
    )


# =====================================================
# CEK PEMOHON
# =====================================================

elif page == "🔍 Cek Pemohon":

    st.markdown("### Analisis Risiko Pemohon")
    st.caption(
        "Masukkan informasi pemohon untuk melakukan prediksi risiko kredit."
    )

    with st.form("pemohon"):

        st.markdown("#### Informasi Pribadi")

        col1, col2, col3 = st.columns(3)

        age = col1.number_input(
            "Umur",
            min_value=18,
            max_value=100,
            value=30
        )

        income = col1.number_input(
            "Pendapatan per tahun",
            min_value=1000,
            max_value=10000000,
            value=50000,
            step=1000
        )

        emp = col2.number_input(
            "Lama bekerja (tahun)",
            min_value=0.0,
            max_value=60.0,
            value=5.0,
            step=0.5
        )

        credit_score = col2.number_input(
            "Skor kredit",
            min_value=300,
            max_value=850,
            value=650
        )

        prev = col3.selectbox(
            "Pernah gagal bayar?",
            ["Tidak", "Ya"]
        )

        st.markdown("---")
        st.markdown("#### Informasi Pinjaman")

        col4, col5 = st.columns(2)

        amount = col4.number_input(
            "Jumlah pinjaman",
            min_value=500,
            max_value=1000000,
            value=10000,
            step=500
        )

        rate = col5.number_input(
            "Suku bunga (%)",
            min_value=1.0,
            max_value=40.0,
            value=11.0,
            step=0.1
        )

        st.markdown("---")

        go = st.form_submit_button(
            "🔍 Analisis Risiko Kredit",
            type="primary",
            use_container_width=True
        )

    if go:

        if income <= 0:
            st.error("Pendapatan harus lebih besar dari nol.")
            st.stop()

        row = {
            "person_age": age,
            "person_income": income,
            "person_emp_length": emp,
            "loan_amnt": amount,
            "loan_int_rate": rate,
            "loan_percent_income": amount / income,
            "previous_defaults": int(prev == "Ya"),
            "credit_score": credit_score
        }

        missing = [
            feature for feature in FEATURE_COLUMNS
            if feature not in row
        ]

        if missing:
            st.error(
                "Fitur berikut belum tersedia pada form: "
                + ", ".join(missing)
            )
            st.stop()

        X = pd.DataFrame([row])[FEATURE_COLUMNS]

        try:
            Xt = bundle["fe"].transform(X)

            prob = float(
                bundle["final"].predict_proba(Xt)[0, 1]
            )

            risky = prob >= threshold

            st.markdown("---")
            st.markdown("### Hasil Prediksi")

            col1, col2 = st.columns([1, 1])

            color = RED if risky else TEAL

            with col1:

                st.markdown(
                    f"""
                    <div class="risk-box">
                        <div class="metric-label">
                            PROBABILITAS GAGAL BAYAR
                        </div>
                        <div class="risk-number"
                             style="color:{color}">
                            {prob:.1%}
                        </div>
                        <div class="metric-label">
                            Skor prediksi model
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

            with col2:

                if risky:
                    st.error("RISIKO TINGGI")
                    st.write(
                        "Prediksi berada pada atau di atas "
                        "threshold model. Pemohon perlu ditinjau lebih lanjut."
                    )
                else:
                    st.success("DI BAWAH THRESHOLD")
                    st.write(
                        "Prediksi berada di bawah threshold model. "
                        "Tetap lakukan pemeriksaan kelayakan kredit."
                    )

            st.markdown("#### Posisi Skor Risiko")

            gauge = pd.DataFrame({
                "Kategori": ["Probabilitas", "Sisa"],
                "Nilai": [prob * 100, (1 - prob) * 100]
            })

            st.progress(prob)

            st.caption(
                f"Threshold model: {threshold:.1%}. "
                "Threshold bukan jaminan persetujuan atau penolakan kredit."
            )

            st.markdown("---")
            st.markdown("### Faktor yang Memengaruhi Prediksi")

            try:
                import shap

                pipe = bundle["models"]["XGBoost"]
                prep = pipe.named_steps["prep"]

                names = [
                    LABELS.get(
                        n.split("__")[-1],
                        n.split("__")[-1]
                    )
                    for n in prep.get_feature_names_out()
                ]

                transformed = prep.transform(X)

                data = pd.DataFrame(
                    transformed,
                    columns=names
                )

                values = shap.TreeExplainer(
                    pipe.named_steps["clf"]
                )(data).values[0]

                if values.ndim > 1:
                    values = values[:, -1]

                top = pd.DataFrame({
                    "Fitur": names,
                    "Pengaruh": values
                })

                top = (
                    top.reindex(
                        top.Pengaruh.abs()
                        .sort_values(ascending=False).index
                    )
                    .head(8)
                )

                chart = alt.Chart(top).mark_bar().encode(
                    x=alt.X(
                        "Pengaruh:Q",
                        title="Pengaruh terhadap output model"
                    ),
                    y=alt.Y(
                        "Fitur:N",
                        sort="-x",
                        title=None
                    ),
                    color=alt.condition(
                        "datum.Pengaruh > 0",
                        alt.value(RED),
                        alt.value(TEAL)
                    ),
                    tooltip=["Fitur", "Pengaruh"]
                ).properties(height=300)

                st.altair_chart(
                    chart,
                    use_container_width=True
                )

                st.caption(
                    "Merah menunjukkan kontribusi positif dan hijau "
                    "kontribusi negatif terhadap output model XGBoost. "
                    "Interpretasi bergantung pada konfigurasi model."
                )

            except Exception as exc:
                st.info(
                    f"Penjelasan SHAP tidak tersedia: {exc}"
                )

            st.caption(
                "Hasil ini merupakan estimasi model untuk bahan "
                "pertimbangan, bukan keputusan kredit otomatis."
            )

        except Exception as exc:
            st.error(f"Prediksi gagal: {exc}")


# =====================================================
# PERFORMA MODEL
# =====================================================

elif page == "📊 Performa Model":

    st.markdown("### Evaluasi Performa Machine Learning")
    st.caption("Analisis performa model menggunakan data pengujian.")

    probs, y = test_probs(stamp)

    t = st.slider(
        "Threshold risiko",
        min_value=0.01,
        max_value=0.99,
        value=float(np.clip(round(threshold, 2), 0.01, 0.99)),
        step=0.01
    )

    pred = probs >= t

    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())

    recall = tp / max(tp + fn, 1)
    precision = tp / max(tp + fp, 1)
    accuracy = (tp + tn) / max(len(y), 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-10)

    a, b, c, d = st.columns(4)

    a.metric("Recall", f"{recall:.1%}")
    b.metric("Precision", f"{precision:.1%}")
    c.metric("Accuracy", f"{accuracy:.1%}")
    d.metric("F1-Score", f"{f1:.1%}")

    st.markdown("---")
    st.markdown("### Confusion Matrix")

    matrix = pd.DataFrame(
        [
            [tn, fp],
            [fn, tp]
        ],
        index=["Aktual Lancar", "Aktual Gagal Bayar"],
        columns=["Prediksi Lancar", "Prediksi Gagal Bayar"]
    )

    st.dataframe(
        matrix.style.background_gradient(cmap="Blues"),
        use_container_width=True
    )

    st.caption(
        "TN: benar memprediksi lancar. FP: lancar diprediksi gagal. "
        "FN: gagal diprediksi lancar. TP: benar memprediksi gagal."
    )

    st.markdown("---")
    st.markdown("### Perbandingan Model")

    report = REPORTS_DIR / "evaluation_v2.csv"

    if report.exists():

        comparison = pd.read_csv(
            report,
            index_col=0
        )

        st.dataframe(
            comparison,
            use_container_width=True
        )

        numeric = comparison.select_dtypes(
            include=np.number
        )

        if not numeric.empty:

            plot_data = (
                numeric.reset_index()
                .melt(
                    id_vars=numeric.index.name or "index",
                    var_name="Metrik",
                    value_name="Nilai"
                )
            )

            st.markdown(
                "Perbandingan angka evaluasi tersedia pada tabel di atas."
            )

    else:
        st.warning(
            "File evaluation_v2.csv belum ditemukan."
        )


# =====================================================
# DATA PINJAMAN
# =====================================================

elif page == "📁 Data Pinjaman":

    st.markdown("### Eksplorasi Data Kredit")
    st.caption(
        "Analisis karakteristik pemohon dan tingkat gagal bayar."
    )

    a, b, c = st.columns(3)

    a.metric("Total Data", f"{len(df):,}")
    b.metric("Jumlah Fitur", len(FEATURE_COLUMNS))
    c.metric(
        "Tingkat Gagal Bayar",
        f"{df[TARGET_COLUMN].mean():.1%}"
    )

    st.markdown("---")

    feature = st.selectbox(
        "Analisis berdasarkan fitur",
        FEATURE_COLUMNS,
        format_func=lambda f: LABELS.get(f, f)
    )

    values = df[feature]

    if values.nunique() <= 8:
        groups = values
    else:
        groups = pd.qcut(
            values,
            8,
            duplicates="drop"
        )

    chart_data = (
        df.assign(Kelompok=groups)
        .groupby("Kelompok", observed=True)[TARGET_COLUMN]
        .agg(
            rate="mean",
            jumlah="size"
        )
        .reset_index()
    )

    chart_data["Kelompok"] = (
        chart_data["Kelompok"].astype(str)
    )

    chart = alt.Chart(chart_data).mark_bar(
        color=TEAL,
        cornerRadiusTopLeft=5,
        cornerRadiusTopRight=5
    ).encode(
        x=alt.X(
            "Kelompok:N",
            sort=None,
            title=LABELS.get(feature, feature),
            axis=alt.Axis(labelAngle=-30)
        ),
        y=alt.Y(
            "rate:Q",
            title="Tingkat gagal bayar",
            axis=alt.Axis(format="%")
        ),
        tooltip=[
            "Kelompok",
            alt.Tooltip("rate:Q", format=".1%"),
            "jumlah"
        ]
    ).properties(height=350)

    st.altair_chart(
        chart,
        use_container_width=True
    )

    st.markdown("---")
    st.markdown("### Tabel Data Pinjaman")

    search = st.text_input(
        "Cari data berdasarkan nilai fitur",
        placeholder="Masukkan kata pencarian..."
    )

    display_df = df.copy()

    if search:
        mask = display_df.astype(str).apply(
            lambda col: col.str.contains(
                search,
                case=False,
                na=False
            )
        ).any(axis=1)

        display_df = display_df[mask]

    st.dataframe(
        display_df.head(500),
        use_container_width=True,
        hide_index=True
    )

    csv = display_df.to_csv(index=False).encode("utf-8")

    st.download_button(
        "⬇️ Download Data CSV",
        data=csv,
        file_name="credit_risk_data.csv",
        mime="text/csv"
    )


# =====================================================
# FOOTER
# =====================================================

st.markdown("""
<div class="footer">
    AI Credit Risk Prediction |
    Machine Learning & Data Analytics
</div>
""", unsafe_allow_html=True)
