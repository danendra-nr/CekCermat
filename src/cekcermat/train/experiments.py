"""Training and experiment orchestration for TF-IDF + Multinomial Naive Bayes."""
import time
from typing import Any, Dict, List, Optional, Tuple
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from cekcermat.eval.metrics import compute_classification_metrics, summarize_cv_scores
from cekcermat.utils.io import ensure_parent, save_json

DEFAULT_SWEEP: List[Dict[str, Any]] = [
    {"name": "Unigram_3000", "ngram_range": [1, 1], "max_features": 3000},
    {"name": "Unigram_5000", "ngram_range": [1, 1], "max_features": 5000},
    {"name": "Unigram_10000", "ngram_range": [1, 1], "max_features": 10000},
    {"name": "Unigram_Bigram_3000", "ngram_range": [1, 2], "max_features": 3000},
    {"name": "Unigram_Bigram_5000 (Baseline)", "ngram_range": [1, 2], "max_features": 5000},
    {"name": "Unigram_Bigram_10000", "ngram_range": [1, 2], "max_features": 10000},
    {"name": "Bigram_Only_5000", "ngram_range": [2, 2], "max_features": 5000},
]


def build_nb_pipeline(
    ngram_range: Tuple[int, int] = (1, 2),
    max_features: int = 10000,
    min_df: int = 3,
    max_df: float = 0.85,
    sublinear_tf: bool = True,
    alpha: float = 1.0,
    fit_prior: bool = True,
) -> Pipeline:
    """Build a scikit-learn TF-IDF + Multinomial Naive Bayes pipeline."""
    return Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                ngram_range=tuple(ngram_range),
                max_features=max_features,
                min_df=min_df,
                max_df=max_df,
                sublinear_tf=sublinear_tf,
            ),
        ),
        ("classifier", MultinomialNB(alpha=alpha, fit_prior=fit_prior)),
    ])


def run_experiment_suite(
    balanced_csv: str = "data/processed/dataset_balanced.csv",
    imbalanced_csv: str = "data/processed/dataset_imbalanced.csv",
    model_path: str = "models/cekcermat_hoax_nb_pipeline.joblib",
    results_json: str = "outputs/feature_a_nb/artifacts/experiment_results.json",
    test_size: float = 0.2,
    seed: int = 42,
    sweep_configs: Optional[List[Dict[str, Any]]] = None,
    n_splits: int = 10,
    alpha: float = 1.0,
) -> Dict[str, Any]:
    """Run balancing comparison, TF-IDF n-gram sweep, CV, benchmark, and export best pipeline."""
    df_balanced = pd.read_csv(balanced_csv)
    df_imbalanced = pd.read_csv(imbalanced_csv)
    df_balanced["cleaned_text"] = df_balanced["cleaned_text"].fillna("")
    df_imbalanced["cleaned_text"] = df_imbalanced["cleaned_text"].fillna("")

    results: Dict[str, Any] = {}

    # 1. Imbalanced vs Balanced comparison
    X_tr_imb, X_te_imb, y_tr_imb, y_te_imb = train_test_split(
        df_imbalanced["cleaned_text"], df_imbalanced["label"],
        test_size=test_size, random_state=seed, stratify=df_imbalanced["label"],
    )
    pipe_imb = build_nb_pipeline(ngram_range=(1, 2), max_features=5000, alpha=alpha)
    pipe_imb.fit(X_tr_imb, y_tr_imb)
    m_imb = compute_classification_metrics(
        y_te_imb, pipe_imb.predict(X_te_imb), pipe_imb.predict_proba(X_te_imb)[:, 1]
    )

    X_tr_bal, X_te_bal, y_tr_bal, y_te_bal = train_test_split(
        df_balanced["cleaned_text"], df_balanced["label"],
        test_size=test_size, random_state=seed, stratify=df_balanced["label"],
    )
    pipe_bal = build_nb_pipeline(ngram_range=(1, 2), max_features=5000, alpha=alpha)
    pipe_bal.fit(X_tr_bal, y_tr_bal)
    m_bal = compute_classification_metrics(
        y_te_bal, pipe_bal.predict(X_te_bal), pipe_bal.predict_proba(X_te_bal)[:, 1]
    )

    results["skenario_1_balancing"] = {
        "imbalanced": {
            "dataset": f"Imbalanced ({(df_imbalanced['label']==0).sum()} Valid vs {(df_imbalanced['label']==1).sum()} Hoaks)",
            "accuracy": m_imb["accuracy"],
            "precision_hoax": m_imb["precision"],
            "recall_hoax": m_imb["recall"],
            "f1_hoax": m_imb["f1_score"],
            "roc_auc": m_imb["roc_auc"],
            "confusion_matrix": m_imb["confusion_matrix"],
        },
        "balanced": {
            "dataset": f"Balanced 1:1 ({(df_balanced['label']==0).sum()} Valid vs {(df_balanced['label']==1).sum()} Hoaks)",
            "accuracy": m_bal["accuracy"],
            "precision_hoax": m_bal["precision"],
            "recall_hoax": m_bal["recall"],
            "f1_hoax": m_bal["f1_score"],
            "roc_auc": m_bal["roc_auc"],
            "confusion_matrix": m_bal["confusion_matrix"],
        },
    }

    # 2. TF-IDF n-gram & max_features sweep
    configs = sweep_configs or DEFAULT_SWEEP
    sweep_results = []
    best_f1 = -1.0
    best_cfg: Dict[str, Any] = configs[0]

    for cfg in configs:
        ng = tuple(cfg["ngram_range"])
        mf = int(cfg["max_features"])
        pipe = build_nb_pipeline(ngram_range=ng, max_features=mf, alpha=alpha)
        pipe.fit(X_tr_bal, y_tr_bal)
        m = compute_classification_metrics(
            y_te_bal, pipe.predict(X_te_bal), pipe.predict_proba(X_te_bal)[:, 1]
        )
        sweep_results.append({
            "config": cfg["name"],
            "ngram_range": str(ng),
            "max_features": mf,
            "accuracy": m["accuracy"],
            "precision": m["precision"],
            "recall": m["recall"],
            "f1_score": m["f1_score"],
            "roc_auc": m["roc_auc"],
        })
        if m["f1_score"] > best_f1:
            best_f1 = m["f1_score"]
            best_cfg = cfg

    results["skenario_2_feature_extraction"] = sweep_results

    # 3. Stratified K-Fold CV & algorithm benchmarking
    best_ng = tuple(best_cfg["ngram_range"])
    best_mf = int(best_cfg["max_features"])
    cv_pipe = build_nb_pipeline(ngram_range=best_ng, max_features=best_mf, alpha=alpha)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    cv_scores = cross_validate(
        cv_pipe, df_balanced["cleaned_text"], df_balanced["label"],
        cv=skf, scoring=["accuracy", "precision", "recall", "f1", "roc_auc"],
    )
    results["skenario_3_cross_validation"] = summarize_cv_scores(cv_scores, folds=n_splits)

    vec = TfidfVectorizer(
        ngram_range=best_ng, max_features=best_mf, min_df=3, max_df=0.85, sublinear_tf=True
    )
    X_tr_vec = vec.fit_transform(X_tr_bal)
    X_te_vec = vec.transform(X_te_bal)

    models = {
        "Multinomial Naive Bayes (Selected)": MultinomialNB(alpha=alpha),
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=seed),
        "Support Vector Machine (Linear SVM)": LinearSVC(random_state=seed, max_iter=2000),
    }
    benchmark_results = []
    for name, clf in models.items():
        t0 = time.time()
        clf.fit(X_tr_vec, y_tr_bal)
        train_ms = (time.time() - t0) * 1000.0
        t0 = time.time()
        preds = clf.predict(X_te_vec)
        infer_ms = (time.time() - t0) * 1000.0 / len(y_te_bal)
        m = compute_classification_metrics(y_te_bal, preds)
        benchmark_results.append({
            "model_name": name,
            "train_time_ms": float(train_ms),
            "infer_time_ms_per_sample": float(infer_ms),
            "accuracy": m["accuracy"],
            "precision": m["precision"],
            "recall": m["recall"],
            "f1_score": m["f1_score"],
        })
    results["skenario_3_benchmarking"] = benchmark_results

    # 4. Fit & export best pipeline
    final_pipeline = build_nb_pipeline(ngram_range=best_ng, max_features=best_mf, alpha=alpha)
    final_pipeline.fit(X_tr_bal, y_tr_bal)
    ensure_parent(model_path)
    joblib.dump(final_pipeline, model_path)

    y_final_pred = final_pipeline.predict(X_te_bal)
    y_final_prob = final_pipeline.predict_proba(X_te_bal)[:, 1]
    m_final = compute_classification_metrics(y_te_bal, y_final_pred, y_final_prob)
    results["final_model_evaluation"] = {
        "best_config": best_cfg,
        "test_accuracy": m_final["accuracy"],
        "test_precision": m_final["precision"],
        "test_recall": m_final["recall"],
        "test_f1": m_final["f1_score"],
        "test_roc_auc": m_final["roc_auc"],
        "confusion_matrix": m_final["confusion_matrix"],
        "classification_report": classification_report(
            y_te_bal, y_final_pred, target_names=["Valid", "Hoaks"], output_dict=True
        ),
    }

    save_json(results, results_json)
    return results
