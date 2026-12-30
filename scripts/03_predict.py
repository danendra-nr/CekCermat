"""CLI inference script for CekCermat Feature A."""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))
from cekcermat.inference.predictor import CekCermatInference


def main():
    parser = argparse.ArgumentParser(description="Prediksi hoaks vs valid menggunakan model CekCermat Fitur A.")
    parser.add_argument("--text", type=str, required=True, help="Teks berita yang akan dianalisis.")
    parser.add_argument("--model", type=str, default="models/cekcermat_hoax_nb_pipeline.joblib", help="Path file pipeline .joblib.")
    args = parser.parse_args()

    engine = CekCermatInference(model_path=args.model)
    result = engine.predict(args.text)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
