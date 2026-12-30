"""CLI entry point for running the CekCermat experiment suite."""
import argparse
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))
from cekcermat.train.experiments import run_experiment_suite
from cekcermat.utils.io import load_yaml


def main():
    parser = argparse.ArgumentParser(description="Run CekCermat TF-IDF + MultinomialNB experiments.")
    parser.add_argument("--config", type=str, default="configs/02_train_experiments.yaml", help="YAML config path.")
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    results = run_experiment_suite(
        balanced_csv=cfg.get("data", {}).get("balanced_csv", "data/processed/dataset_balanced.csv"),
        imbalanced_csv=cfg.get("data", {}).get("imbalanced_csv", "data/processed/dataset_imbalanced.csv"),
        model_path=cfg.get("outputs", {}).get("model_path", "models/cekcermat_hoax_nb_pipeline.joblib"),
        results_json=cfg.get("outputs", {}).get("results_json", "outputs/feature_a_nb/artifacts/experiment_results.json"),
        test_size=cfg.get("data", {}).get("test_size", 0.2),
        seed=cfg.get("seed", 42),
        sweep_configs=cfg.get("tfidf", {}).get("sweep"),
        n_splits=cfg.get("cv", {}).get("n_splits", 10),
        alpha=cfg.get("model", {}).get("alpha", 1.0),
    )

    fe = results["final_model_evaluation"]
    print(f"Best config : {fe['best_config']}")
    print(
        f"Test metrics: Acc={fe['test_accuracy']*100:.2f}% | "
        f"Prec={fe['test_precision']*100:.2f}% | "
        f"Rec={fe['test_recall']*100:.2f}% | "
        f"F1={fe['test_f1']*100:.2f}% | "
        f"AUC={fe['test_roc_auc']:.4f}"
    )


if __name__ == "__main__":
    main()
