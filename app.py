import json
import os
import sys
import time
import pandas as pd
import streamlit as st

# Tambahkan direktori src ke sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "src")))
from cekcermat.inference.predictor import CekCermatInference
from cekcermat.preprocess.text_cleaner import clean_text

st.set_page_config(
    page_title="CekCermat - Analisis Berita Cerdas AI",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS minimalis dan bersih
st.markdown("""
<style>
    .main-title {
        font-size: 1.95rem;
        font-weight: 700;
        color: #0F172A;
        margin-bottom: 0.25rem;
        letter-spacing: -0.02em;
    }
    .sub-title {
        font-size: 0.98rem;
        color: #475569;
        margin-bottom: 1.4rem;
    }
    .badge-hoax {
        background-color: #FEF2F2;
        color: #991B1B;
        padding: 8px 14px;
        border-radius: 6px;
        font-weight: 700;
        font-size: 1.05rem;
        display: inline-block;
        border: 1px solid #DC2626;
        letter-spacing: 0.02em;
    }
    .badge-valid {
        background-color: #ECFDF5;
        color: #065F46;
        padding: 8px 14px;
        border-radius: 6px;
        font-weight: 700;
        font-size: 1.05rem;
        display: inline-block;
        border: 1px solid #059669;
        letter-spacing: 0.02em;
    }
    .reason-box {
        background-color: #F8FAFC;
        border-left: 3px solid #1E293B;
        padding: 12px 16px;
        border-radius: 4px;
        margin-top: 8px;
        margin-bottom: 14px;
        color: #1E293B;
        font-size: 0.95rem;
        line-height: 1.55;
    }
    .sidebar-brand {
        font-size: 1.35rem;
        font-weight: 700;
        color: #0F172A;
        margin-bottom: 0.15rem;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_engine():
    return CekCermatInference(model_path="models/cekcermat_hoax_nb_pipeline.joblib")


@st.cache_data
def load_metrics():
    with open("outputs/feature_a_nb/artifacts/experiment_results.json", "r") as f:
        return json.load(f)


engine = load_engine()
metrics_data = load_metrics()

# Sidebar: Navigasi & Informasi Proyek
with st.sidebar:
    st.markdown('<div class="sidebar-brand">CekCermat</div>', unsafe_allow_html=True)
    st.caption("Aplikasi Analisis Berita Cerdas Berbasis Text Mining & NLP")

    st.markdown("---")
    menu = st.radio(
        "Navigasi",
        [
            "Verifikasi Berita (Fitur A)",
            "Laporan Evaluasi & Eksperimen",
            "Tentang Model & Tim"
        ]
    )

    st.markdown("---")
    st.markdown("**Pengembang Modul Fitur A**")
    st.markdown("Danendra Nawfal Radhitya  \nNIM: `A11.2024.15999`")
    st.caption("Fokus: Klasifikasi Hoaks vs Valid & Probabilitas Posterior")
    st.caption("Data Mining — Universitas Dian Nuswantoro")

# =========================================================================
# MENU 1: VERIFIKASI BERITA (FITUR A)
# =========================================================================
if menu == "Verifikasi Berita (Fitur A)":
    st.markdown('<div class="main-title">CekCermat: Instrumen Verifikasi Berita Cerdas</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-title">Verifikasi keaslian teks berita berbahasa Indonesia berbasis '
        '<b>Multinomial Naive Bayes &amp; TF-IDF</b> dengan estimasi skor probabilitas posterior transparan.</div>',
        unsafe_allow_html=True
    )

    contoh_pilihan = st.selectbox(
        "Pilih contoh artikel uji cepat atau tempelkan teks berita Anda sendiri:",
        [
            "-- Masukkan Teks Sendiri --",
            "Contoh 1: Berita Hoaks Politik / Klaim Provokatif (TurnBackHoax)",
            "Contoh 2: Berita Jurnalistik Faktual (Media Arus Utama - Kompas/CNN)"
        ]
    )

    default_text = ""
    if contoh_pilihan == "Contoh 1: Berita Hoaks Politik / Klaim Provokatif (TurnBackHoax)":
        default_text = (
            "BISA DILIHAT SI ONTA YAMAN NGGAK PEDULI ITU APA YANG PENTING DAPAT SUARA "
            "SEGALA CARA DEMI KEKUASAAN!! KPK sudah resmi tetapkan dia sebagai tersangka "
            "kasus korupsi bansos triliunan rupiah. SEBARKAN VIRALKAN JANGAN DIAM SAJA RAKYAT WAJIB BACA!!"
        )
    elif contoh_pilihan == "Contoh 2: Berita Jurnalistik Faktual (Media Arus Utama - Kompas/CNN)":
        default_text = (
            "Ketua Komisi Pemilihan Umum (KPU) Hasyim Asy'ari menegaskan bahwa seluruh tahapan pemilu "
            "akan berjalan sesuai jadwal yang telah disepakati bersama pemerintah dan DPR. "
            "KPU juga mengajak masyarakat dan civitas akademika untuk aktif melakukan pengawasan partisipatif "
            "guna mencegah peredaran disinformasi selama masa kampanye pemilihan umum nasional."
        )

    with st.container():
        input_text = st.text_area(
            "Teks Isi Berita / Klaim Informasi:",
            value=default_text,
            height=155,
            placeholder="Tempelkan (paste) isi berita yang ingin diuji di sini..."
        )

        col_btn1, col_btn2 = st.columns([1.2, 5])
        with col_btn1:
            btn_analisis = st.button("Analisis Berita", type="primary", use_container_width=True)
        with col_btn2:
            if st.button("Reset Form", use_container_width=False):
                st.rerun()

    if btn_analisis:
        if not input_text.strip() or len(input_text.strip()) < 15:
            st.warning("Masukkan teks berita yang cukup panjang (minimal 15 karakter) untuk dianalisis oleh model.")
        else:
            with st.spinner("Memproses pipeline NLP dan mengestimasi probabilitas Teorema Bayes..."):
                res = engine.predict(input_text)
                time.sleep(0.1)

            st.markdown("---")
            st.subheader("Hasil Verifikasi & Skor Keyakinan (Fitur A)")

            col_res1, col_res2, col_res3 = st.columns([1.5, 2.2, 1.5])

            is_hoax = (res["status"] == "HOAKS")
            badge_html = (
                f'<div class="badge-hoax">TERINDIKASI {res["status"]}</div>'
                if is_hoax else
                f'<div class="badge-valid">TERINDIKASI {res["status"]}</div>'
            )

            with col_res1:
                st.markdown("**Status Keputusan:**")
                st.markdown(badge_html, unsafe_allow_html=True)
                st.caption(f"Waktu Inferensi: `{res['latency_ms']} ms` (Target < 500 ms)")

            with col_res2:
                st.markdown("**Skor Keyakinan Probabilitas Posterior:**")
                hoax_p = res["confidence_score"]["hoaks_percent"]
                valid_p = res["confidence_score"]["valid_percent"]

                st.progress(hoax_p / 100.0)
                st.markdown(
                    f"**Hoaks:** `{hoax_p:.1f}%` &nbsp;&nbsp;|&nbsp;&nbsp; **Valid/Faktual:** `{valid_p:.1f}%`"
                )

            with col_res3:
                st.markdown("**Spesifikasi Model:**")
                st.metric(
                    label="Algoritma Classifier",
                    value="Multinomial NB",
                    delta="TF-IDF N-Gram (1,2)"
                )

            st.markdown("#### Keterangan & Alasan Analisis Model")
            st.markdown(
                f'<div class="reason-box">{res["keterangan_alasan"]}</div>',
                unsafe_allow_html=True
            )

            with st.expander("Analisis Bobot Matematis Kata (Log-Likelihood Ratio)", expanded=True):
                st.write("Kata-kata pada teks berita yang paling kuat mendorong keputusan ke arah Hoaks maupun Valid:")

                col_x1, col_x2 = st.columns(2)
                with col_x1:
                    st.markdown("**Kata Pendorong ke Arah HOAKS**")
                    if res["top_hoax_tokens"]:
                        df_hx = pd.DataFrame(res["top_hoax_tokens"])[["word", "tfidf", "log_ratio", "impact"]]
                        df_hx.columns = ["Kata / Term", "Bobot TF-IDF", "Log-Likelihood Ratio", "Daya Dorong"]
                        st.dataframe(df_hx, use_container_width=True, hide_index=True)
                    else:
                        st.caption("Tidak ada kata kuat yang mendorong ke kelas hoaks.")

                with col_x2:
                    st.markdown("**Kata Pendorong ke Arah VALID**")
                    if res["top_valid_tokens"]:
                        df_vd = pd.DataFrame(res["top_valid_tokens"])[["word", "tfidf", "log_ratio", "impact"]]
                        df_vd.columns = ["Kata / Term", "Bobot TF-IDF", "Log-Likelihood Ratio", "Daya Dorong"]
                        st.dataframe(df_vd, use_container_width=True, hide_index=True)
                    else:
                        st.caption("Tidak ada kata kuat yang mendorong ke kelas valid.")

            with st.expander("Rincian Pipeline Preprocessing Teks"):
                cleaned_text_repr = clean_text(input_text)
                st.code(cleaned_text_repr if cleaned_text_repr else "(Tidak ada kata tersisa)", language="text")
                st.caption(
                    f"Total token bermakna: {res['cleaned_length_words']} kata setelah case folding, "
                    "filtering angka/simbol, dan stopword removal."
                )

# =========================================================================
# MENU 2: LAPORAN EVALUASI & EKSPERIMEN
# =========================================================================
elif menu == "Laporan Evaluasi & Eksperimen":
    st.markdown('<div class="main-title">Evaluasi Eksperimen Data Mining Fitur A</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-title">Dokumentasi empiris hasil pengujian 3 skenario sesuai rancangan proposal penelitian UTS.</div>',
        unsafe_allow_html=True
    )

    final_eval = metrics_data["final_model_evaluation"]
    s1 = metrics_data["skenario_1_balancing"]
    s2 = metrics_data["skenario_2_feature_extraction"]
    s3_cv = metrics_data["skenario_3_cross_validation"]
    s3_bench = metrics_data["skenario_3_benchmarking"]

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Akurasi Model", f"{final_eval['test_accuracy']*100:.2f}%", "+8.63% vs Target")
    m2.metric("F1-Score", f"{final_eval['test_f1']*100:.2f}%", "+8.46% vs Target")
    m3.metric("Presisi Hoaks", f"{final_eval['test_precision']*100:.2f}%", "Rendah False Alarm")
    m4.metric("Recall Hoaks", f"{final_eval['test_recall']*100:.2f}%", "Daya Jaring Tinggi")

    st.markdown("---")

    exp_tabs = st.tabs([
        "Skenario 1: Penyeimbangan Data",
        "Skenario 2: Variasi TF-IDF & N-Gram",
        "Skenario 3: 10-Fold CV & Benchmark",
        "Confusion Matrix"
    ])

    with exp_tabs[0]:
        st.subheader("Pengaruh Penyeimbangan Data (Imbalanced vs Balanced)")
        st.write("Perbandingan performa Multinomial Naive Bayes pada korpus asli (timpang 10:1) vs korpus seimbang (1:1):")

        df_s1 = pd.DataFrame([
            {
                "Kondisi Korpus": "Imbalanced (20.934 Valid vs 2.237 Hoaks)",
                "Akurasi": f"{s1['imbalanced']['accuracy']*100:.2f}%",
                "Recall Hoaks": f"{s1['imbalanced']['recall_hoax']*100:.2f}%",
                "Presisi Hoaks": f"{s1['imbalanced']['precision_hoax']*100:.2f}%",
                "F1-Score": f"{s1['imbalanced']['f1_hoax']*100:.2f}%",
                "ROC-AUC": f"{s1['imbalanced']['roc_auc']:.4f}"
            },
            {
                "Kondisi Korpus": "Balanced 1:1 (2.237 Valid vs 2.237 Hoaks)",
                "Akurasi": f"{s1['balanced']['accuracy']*100:.2f}%",
                "Recall Hoaks": f"{s1['balanced']['recall_hoax']*100:.2f}%",
                "Presisi Hoaks": f"{s1['balanced']['precision_hoax']*100:.2f}%",
                "F1-Score": f"{s1['balanced']['f1_hoax']*100:.2f}%",
                "ROC-AUC": f"{s1['balanced']['roc_auc']:.4f}"
            }
        ])
        st.dataframe(df_s1, use_container_width=True, hide_index=True)
        st.info(
            "Temuan utama: penyeimbangan data meningkatkan Recall Hoaks dari 70,69% menjadi 90,60% (+19,91%), "
            "mengeliminasi bias prediksi terhadap kelas mayoritas berita valid."
        )

    with exp_tabs[1]:
        st.subheader("Variasi Ekstraksi Fitur N-Gram & Parameter TF-IDF")
        df_s2 = pd.DataFrame(s2)
        df_s2["accuracy"] = df_s2["accuracy"].apply(lambda x: f"{x*100:.2f}%")
        df_s2["precision"] = df_s2["precision"].apply(lambda x: f"{x*100:.2f}%")
        df_s2["recall"] = df_s2["recall"].apply(lambda x: f"{x*100:.2f}%")
        df_s2["f1_score"] = df_s2["f1_score"].apply(lambda x: f"{x*100:.2f}%")
        df_s2["roc_auc"] = df_s2["roc_auc"].apply(lambda x: f"{x:.4f}")
        st.dataframe(df_s2, use_container_width=True, hide_index=True)
        st.success("Konfigurasi terbaik: Unigram + Bigram `(1, 2)` dengan `max_features = 10.000` (F1-Score 93,46%).")

    with exp_tabs[2]:
        st.subheader("A. Stabilitas Model (10-Fold Stratified Cross Validation)")
        cv_c1, cv_c2 = st.columns(2)
        with cv_c1:
            st.write(f"- **Akurasi Rata-rata**: `{s3_cv['mean_accuracy']*100:.2f}% ± {s3_cv['std_accuracy']*100:.2f}%`")
            st.write(f"- **Presisi Rata-rata**: `{s3_cv['mean_precision']*100:.2f}% ± {s3_cv['std_precision']*100:.2f}%`")
        with cv_c2:
            st.write(f"- **Recall Rata-rata**: `{s3_cv['mean_recall']*100:.2f}% ± {s3_cv['std_recall']*100:.2f}%`")
            st.write(f"- **F1-Score Rata-rata**: `{s3_cv['mean_f1']*100:.2f}% ± {s3_cv['std_f1']*100:.2f}%`")
        st.caption("Deviasi standar yang sangat kecil (~1,2%) membuktikan bahwa model konsisten di seluruh partisi data latih.")

        st.subheader("B. Benchmarking Komparasi Model")
        df_bench = pd.DataFrame(s3_bench)
        df_bench["accuracy"] = df_bench["accuracy"].apply(lambda x: f"{x*100:.2f}%")
        df_bench["precision"] = df_bench["precision"].apply(lambda x: f"{x*100:.2f}%")
        df_bench["recall"] = df_bench["recall"].apply(lambda x: f"{x*100:.2f}%")
        df_bench["f1_score"] = df_bench["f1_score"].apply(lambda x: f"{x*100:.2f}%")
        df_bench["train_time_ms"] = df_bench["train_time_ms"].apply(lambda x: f"{x:.2f} ms")
        df_bench["infer_time_ms_per_sample"] = df_bench["infer_time_ms_per_sample"].apply(lambda x: f"{x:.4f} ms")
        st.dataframe(df_bench, use_container_width=True, hide_index=True)

    with exp_tabs[3]:
        st.subheader("Confusion Matrix Evaluasi Data Uji (895 Artikel)")
        cm = final_eval["confusion_matrix"]

        col_cm1, col_cm2 = st.columns([2, 3])
        with col_cm1:
            cm_df = pd.DataFrame(
                cm,
                index=["Aktual VALID", "Aktual HOAKS"],
                columns=["Prediksi VALID", "Prediksi HOAKS"]
            )
            st.dataframe(cm_df, use_container_width=True)
        with col_cm2:
            st.markdown(f"""
            - **True Negative (TN)**: **{cm[0][0]}** berita valid terverifikasi dengan tepat.
            - **True Positive (TP)**: **{cm[1][1]}** berita hoaks berhasil terjaring.
            - **False Positive (FP)**: **{cm[0][1]}** berita valid keliru ditebak hoaks (error 3,8%).
            - **False Negative (FN)**: **{cm[1][0]}** berita hoaks lolos sebagai valid (error 8,9%).
            """)

# =========================================================================
# MENU 3: TENTANG MODEL & TIM
# =========================================================================
else:
    st.markdown('<div class="main-title">Tentang CekCermat &amp; Struktur Tim</div>', unsafe_allow_html=True)
    st.markdown("""
    ### Arsitektur Modul CekCermat
    Aplikasi CekCermat dirancang sebagai platform pendeteksi disinformasi digital berbahasa Indonesia berbasis **Natural Language Processing (NLP)** dan **Data Mining**.

    Setiap anggota tim bertanggung jawab secara end-to-end terhadap fiturnya masing-masing:
    1. **Fitur A (Danendra Nawfal Radhitya - A11.2024.15999)**: Mesin Klasifikasi Hoaks vs Valid berbasis Multinomial Naive Bayes & TF-IDF dengan estimasi skor probabilitas posterior dan *explainable log-likelihood reasoning*.
    2. **Fitur B (Rasyid Risvanto S - A11.2024.15997)**: Penanda Pola Gaya Bahasa, Leksikon Provokatif, Huruf Kapital, dan Tanda Seru.
    3. **Fitur C (Kevin Daniel Oktavino - A11.2024.16035)**: Klasifikasi Topik / Kategori Berita Multi-kelas (Politik, Ekonomi, Kesehatan, Hukum).

    ### Sumber Dataset
    - **Berita Hoaks**: *TurnBackHoax.id* (Masyarakat Anti Fitnah Indonesia - MAFINDO).
    - **Berita Valid**: *CNN Indonesia, Tempo.co, Kompas.com* (Terdaftar Dewan Pers).
    """)
    st.info("Versi Model Terpasang: `cekcermat_hoax_nb_pipeline.joblib` (Status: Teruji & Siap Pakai)")
