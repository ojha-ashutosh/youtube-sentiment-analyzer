"""
predict.py — Run inference on new comments using a saved model.

Usage:
    # Classify a single comment
    python predict.py --text "This video is absolutely incredible!"

    # Classify comments from a CSV file
    python predict.py --file data/new_comments.csv --text-col text
"""

import argparse
import logging
import pandas as pd
from pathlib import Path

from src.preprocessor import TextPreprocessor
from src.model import SentimentModel

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


def parse_args():
    p = argparse.ArgumentParser(description="Sentiment prediction on new YouTube comments")
    p.add_argument("--model", default="models/sentiment_model.pkl", help="Path to saved model")
    p.add_argument("--text", type=str, default=None, help="Single comment to classify")
    p.add_argument("--file", type=str, default=None, help="CSV file with comments")
    p.add_argument("--text-col", default="text", help="Column name in CSV")
    p.add_argument("--output", default="results/predictions.csv", help="Output path for batch mode")
    return p.parse_args()


def main():
    args = parse_args()

    # Load model
    model = SentimentModel.load(args.model)
    preprocessor = TextPreprocessor()

    if args.text:
        # Single comment prediction
        processed = preprocessor.process(args.text)
        result = model.predict_single(processed)
        print("\n" + "="*50)
        print(f"  Comment   : {args.text}")
        print(f"  Sentiment : {result['predicted_label'].upper()}")
        print("  Probabilities:")
        for cls, prob in result["probabilities"].items():
            bar = "█" * int(prob * 30)
            print(f"    {cls:<12} {bar:<30} {prob:.2%}")
        print("="*50 + "\n")

    elif args.file:
        # Batch prediction from CSV
        df = pd.read_csv(args.file)
        assert args.text_col in df.columns, f"Column '{args.text_col}' not found in CSV."
        df["processed_text"] = preprocessor.process_series(df[args.text_col])
        df["predicted_label"] = model.predict(df["processed_text"])
        proba_df = model.predict_proba(df["processed_text"])
        for col in proba_df.columns:
            df[f"prob_{col}"] = proba_df[col].round(4)

        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(args.output, index=False)
        print(f"\nPredictions saved to {args.output}")
        print(f"\nSentiment distribution:")
        print(df["predicted_label"].value_counts().to_string())
    else:
        print("Provide --text or --file. Run with --help for usage.")


if __name__ == "__main__":
    main()
