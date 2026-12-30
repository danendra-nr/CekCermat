import time
import joblib
import numpy as np
from cekcermat.preprocess.text_cleaner import clean_text

class CekCermatInference:
    def __init__(self, model_path="models/cekcermat_hoax_nb_pipeline.joblib"):
        print(f"[INFO] Memuat pipeline model dari {model_path}...")
        self.pipeline = joblib.load(model_path)
        self.vectorizer = self.pipeline.named_steps['tfidf']
        self.classifier = self.pipeline.named_steps['classifier']
        self.feature_names = np.array(self.vectorizer.get_feature_names_out())
        
        # Log-probabilities: log P(w | Valid) dan log P(w | Hoaks)
        # Class 0: Valid, Class 1: Hoaks
        self.log_prob_valid = self.classifier.feature_log_prob_[0]
        self.log_prob_hoax = self.classifier.feature_log_prob_[1]
        # Log ratio: positif berarti lebih condong ke Hoaks, negatif ke Valid
        self.log_ratio = self.log_prob_hoax - self.log_prob_valid
        print("[INFO] Model & bobot Naive Bayes berhasil dimuat.")

    def explain_prediction(self, cleaned_text: str, top_k=6):
        """
        Menghasilkan penjelasan berbasis Teorema Bayes & bobot TF-IDF:
        Menemukan kata-kata pada teks input yang memiliki kontribusi log-ratio
        tertinggi ke arah Hoaks maupun ke arah Valid.
        """
        if not cleaned_text.strip():
            return {"top_hoax_words": [], "top_valid_words": []}

        # Transformasikan ke vektor TF-IDF
        vec = self.vectorizer.transform([cleaned_text])
        non_zero_indices = vec.indices
        tfidf_values = vec.data

        if len(non_zero_indices) == 0:
            return {"top_hoax_words": [], "top_valid_words": []}

        # Kontribusi kata = bobot TF-IDF * log likelihood ratio
        contributions = []
        for idx, val in zip(non_zero_indices, tfidf_values):
            word = self.feature_names[idx]
            ratio = self.log_ratio[idx]
            impact = val * ratio  # Jika impact > 0 condong ke hoaks, jika < 0 condong ke valid
            contributions.append({
                "word": word,
                "tfidf": round(float(val), 4),
                "log_ratio": round(float(ratio), 4),
                "impact": round(float(impact), 4)
            })

        # Urutkan berdasarkan impact
        contributions.sort(key=lambda x: x["impact"], reverse=True)
        
        hoax_contributors = [c for c in contributions if c["impact"] > 0][:top_k]
        valid_contributors = [c for c in sorted(contributions, key=lambda x: x["impact"]) if c["impact"] < 0][:top_k]

        return {
            "top_hoax_words": hoax_contributors,
            "top_valid_words": valid_contributors
        }

    def generate_narrative_explanation(self, prob_hoax: float, pred_label: int, top_words_hoax: list, top_words_valid: list) -> str:
        """
        Menghasilkan keterangan/alasan ilmiah murni berdasarkan interpretasi probabilitas posterior Naive Bayes.
        """
        pct = prob_hoax * 100
        if pred_label == 1:
            if pct >= 85:
                alasan = (
                    f"**Tingkat Keyakinan Sangat Kuat ({pct:.1f}%)**: Teks berita memiliki bobot TF-IDF leksikal "
                    f"yang sangat identik dengan pola persebaran data hoaks politik Mafindo. "
                )
            else:
                alasan = (
                    f"**Tingkat Keyakinan Cukup Kuat ({pct:.1f}%)**: Model mengidentifikasi probabilitas posterior "
                    f"di atas ambang batas 50%, menunjukkan kecenderungan karakteristik teks tidak berimbang atau terfabrikasi. "
                )
            if top_words_hoax:
                words = [f"'{w['word']}'" for w in top_words_hoax[:3]]
                alasan += f"Token dengan bobot determinasi terbesar yang mengarahkan keputusan ke kelas Hoaks antara lain: {', '.join(words)}."
        else:
            pct_valid = (1 - prob_hoax) * 100
            if pct_valid >= 85:
                alasan = (
                    f"**Tingkat Keyakinan Valid Sangat Tinggi ({pct_valid:.1f}%)**: Struktur kosakata teks "
                    f"memiliki kesesuaian kuat dengan pola frekuensi artikel berita jurnalistik arus utama (CNN/Kompas/Tempo). "
                )
            else:
                alasan = (
                    f"**Tingkat Keyakinan Valid ({pct_valid:.1f}%)**: Distribusi term teks lebih dominan berada pada "
                    f"wilayah distribusi berita faktual daripada ruang vektor hoaks. "
                )
            if top_words_valid:
                words = [f"'{w['word']}'" for w in top_words_valid[:3]]
                alasan += f"Token dengan kontribusi terbesar yang mempertahankan status Valid antara lain: {', '.join(words)}."

        return alasan

    def predict(self, raw_text: str):
        start_time = time.time()
        
        # 1. Preprocessing input
        cleaned = clean_text(raw_text)
        
        # 2. Prediksi probabilitas
        probs = self.pipeline.predict_proba([cleaned])[0]
        prob_valid = float(probs[0])
        prob_hoax = float(probs[1])
        
        pred_label = 1 if prob_hoax >= 0.5 else 0
        status = "HOAKS" if pred_label == 1 else "VALID"
        
        # 3. Analisis XAI Naive Bayes
        explanation_data = self.explain_prediction(cleaned)
        narrative = self.generate_narrative_explanation(
            prob_hoax, pred_label,
            explanation_data["top_hoax_words"],
            explanation_data["top_valid_words"]
        )
        
        latency_ms = (time.time() - start_time) * 1000
        
        result = {
            "status": status,
            "prediction": pred_label,
            "confidence_score": {
                "hoaks_percent": round(prob_hoax * 100, 2),
                "valid_percent": round(prob_valid * 100, 2)
            },
            "confidence_display": f"Hoaks {prob_hoax*100:.1f}% | Valid {prob_valid*100:.1f}%",
            "keterangan_alasan": narrative,
            "top_hoax_tokens": explanation_data["top_hoax_words"],
            "top_valid_tokens": explanation_data["top_valid_words"],
            "latency_ms": round(latency_ms, 2),
            "cleaned_length_words": len(cleaned.split()),
            "meets_latency_target": latency_ms < 500.0
        }
        return result

if __name__ == "__main__":
    engine = CekCermatInference()
    sample = "KPU tetapkan jadwal resmi pemilu dan mengajak universitas ikut mengawasi jalannya demokrasi."
    print(engine.predict(sample))
