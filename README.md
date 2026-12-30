# CekCermat

**Indonesian Fake News Detection with Explainable Multinomial Naive Bayes & TF-IDF**

CekCermat is a lightweight, end-to-end NLP application for detecting Indonesian political hoax articles. Instead of returning a rigid binary label, it outputs calibrated **posterior probability scores**, **inference latency**, and **Bayesian log-likelihood token explanations** through an interactive **Streamlit** web interface and CLI.

---

## Key Features

- **Real-Time Hoax Detection:** Classifies Indonesian news text as `HOAKS` or `VALID` in ~1–8 ms per article using a serialized `scikit-learn` TF-IDF + Multinomial Naive Bayes pipeline.
- **Transparent Probability Scores:** Displays posterior confidence percentages (`Hoaks % | Valid %`) rather than hard labels alone.
- **Explainable Predictions (Token Impact):** Computes `TF-IDF × log(P(w|Hoaks) / P(w|Valid))` to highlight the exact words pushing each prediction toward `HOAKS` or `VALID`.
- **Reproducible Experiment Pipeline:** Includes YAML configs and CLI scripts covering text preprocessing, class balancing, n-gram sweeps, 10-fold stratified cross-validation, and model benchmarking.
- **Clean Streamlit Dashboard:** Interactive verification tool plus a built-in evaluation view reading directly from `outputs/feature_a_nb/artifacts/experiment_results.json`.

---

## Preview

| Hoax Detection | Valid News Detection |
| :---: | :---: |
| ![Hoax Detection Result](docs/screenshots/streamlit_hoax_result.png) | ![Valid News Detection Result](docs/screenshots/streamlit_valid_result.png) |

![Experiment Evaluation Dashboard](docs/screenshots/streamlit_eval_dashboard.png)

---

## Model Performance

Trained and evaluated on the **Indonesian Fact and Hoax Political News** corpus (23,171 cleaned articles: 20,934 factual articles from *CNN Indonesia*, *Kompas*, and *Tempo*; 2,237 political hoax articles from *TurnBackHoax.id / MAFINDO*). Final pipeline uses **1:1 balanced sampling (4,474 articles)**, **Unigram + Bigram TF-IDF (`max_features=10,000`)**, and **Multinomial Naive Bayes (`alpha=1.0`)**.

### Test Set Summary (895 Stratified Held-Out Articles)

| Metric | Score |
| :--- | :---: |
| **Accuracy** | **93.63%** |
| **Precision (Hoaks)** | **95.99%** |
| **Recall (Hoaks)** | **91.05%** |
| **F1-Score (Hoaks)** | **93.46%** |
| **ROC-AUC** | **0.9855** |
| **10-Fold Stratified CV F1** | **93.35% ± 1.26%** |
| **Inference Latency** | **~1–8 ms / article** |

### Impact of Class Balancing (10:1 Imbalanced vs 1:1 Balanced)

| Dataset Setup | Accuracy | Precision (Hoaks) | Recall (Hoaks) | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Imbalanced (20,934 Valid : 2,237 Hoaks) | 96.59% | 92.13% | 70.69% | 80.00% | 0.9822 |
| **Balanced 1:1 (2,237 Valid : 2,237 Hoaks)** | **93.41%** | **95.97%** | **90.60%** | **93.21%** | **0.9844** |

> Balancing lifted Hoaks **Recall by +19.91%** and **F1-Score by +13.21%**, eliminating majority-class bias.

### Algorithm Benchmark (Same Balanced Split & TF-IDF Features)

| Model | Accuracy | Precision | Recall | F1-Score | Train Time |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Multinomial Naive Bayes (Selected)** | 93.63% | 95.99% | 91.05% | 93.46% | **4.98 ms** |
| Logistic Regression | 95.31% | 95.30% | 95.30% | 95.30% | 57.89 ms |
| Linear SVM (`LinearSVC`) | 96.54% | 96.43% | 96.64% | 96.54% | 32.48 ms |

Multinomial Naive Bayes is selected for production inference because it outputs natural posterior probabilities without extra Platt scaling and retrains ~6.5× faster than Linear SVM and ~11.6× faster than Logistic Regression.

<p align="center">
  <img src="outputs/feature_a_nb/figures/fig_s3_cv_bench.png" alt="10-Fold CV and Benchmarking" width="62%">
  <img src="outputs/feature_a_nb/figures/fig_confusion_matrix.png" alt="Confusion Matrix" width="35%">
</p>

---

## Project Structure

```text
CekCermat/
├── app.py                                    # Streamlit web application
├── configs/
│   ├── 01_prepare_data.yaml                  # Data filtering & balancing config
│   └── 02_train_experiments.yaml             # Experiment sweep & CV config
├── notebooks/
│   ├── 01_eda_and_preprocessing.ipynb        # Dataset EDA & preprocessing demo
│   └── 02_modeling_and_evaluation.ipynb      # Evaluation, CV, confusion matrix & XAI demo
├── scripts/
│   ├── 01_prepare_data.py                    # Stage 01: cleaning, deduplication & balancing
│   ├── 02_train_experiments.py               # Stage 02: experiments, CV, benchmark & export
│   └── 03_predict.py                         # Stage 03: CLI inference (JSON output)
├── src/cekcermat/
│   ├── preprocess/text_cleaner.py            # Indonesian NLP preprocessing (Sastrawi)
│   ├── train/experiments.py                  # Training, sweep, CV & benchmark pipeline
│   ├── eval/metrics.py                       # Classification & CV metric helpers
│   ├── inference/predictor.py                # Prediction engine + token log-ratio explainer
│   └── utils/io.py                           # YAML/JSON I/O helpers
├── data/
│   └── README.md                             # Dataset placement guide (raw data ignored)
├── models/
│   └── cekcermat_hoax_nb_pipeline.joblib     # Serialized TF-IDF + MultinomialNB pipeline
├── outputs/feature_a_nb/
│   ├── artifacts/experiment_results.json     # Full evaluation metrics
│   └── figures/                              # Generated evaluation plots
├── docs/screenshots/                         # Streamlit UI screenshots
├── pyproject.toml
├── requirements.txt
└── LICENSE
```

---

## Quick Start

### 1. Clone & Install

```bash
git clone https://github.com/danendra-nr/CekCermat.git
cd CekCermat
python3 -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -r requirements.txt
pip install -e .
```

### 2. Run the Streamlit App

```bash
streamlit run app.py
```

### 3. Run CLI Inference

```bash
python scripts/03_predict.py --text "KPU menetapkan jadwal pemilu nasional sesuai undang-undang."
```

### 4. Reproduce the Training Pipeline (Optional)

Place the dataset files according to [data/README.md](data/README.md), then run:

```bash
python scripts/01_prepare_data.py
python scripts/02_train_experiments.py
```

---

## Dataset Source

- **Indonesian Fact and Hoax Political News** by M. Razif Rizqullah (`linkgish`) on Kaggle:  
  https://www.kaggle.com/datasets/linkgish/indonesian-fact-and-hoax-political-news
- Sources aggregated: *TurnBackHoax.id (MAFINDO)*, *CNN Indonesia*, *Kompas.com*, and *Tempo.co*.

---

## Author

**Danendra Nawfal Radhitya**  
ML / NLP Pipeline, Model Evaluation, Explainability & Streamlit App

## License

Released under the [MIT License](LICENSE).
