# Intelligent Credit Risk Prediction

Sistem prediksi risiko gagal bayar pinjaman (*loan default*) end-to-end berbasis **Logistic Regression**, **Random Forest**, **XGBoost**, **SHAP (Explainable AI)**, dan **Streamlit**.

## Fitur Utama
- Anti-leakage pipeline: *stratified train-test split* sebelum *feature engineering*, *imputation*, *scaling*, dan *SMOTE* (hanya di dalam *fold training*).
- Perbandingan metrik fokus deteksi gagal bayar: **PR-AUC**, **Recall**, **F1-Score**, **ROC-AUC**, **Precision**, **Accuracy**, dan **Confusion Matrix**.
- Explainable AI global (SHAP Summary Plot) dan lokal (kontribusi fitur per nasabah).
- Dashboard Streamlit 7 halaman.

## Catatan Dataset
Jika `data/raw/credit_risk.csv` belum tersedia, proyek otomatis menggunakan **data simulasi/sintetis** dan menampilkan banner peringatan.