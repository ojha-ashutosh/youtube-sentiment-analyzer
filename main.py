"""
main.py — End-to-end training pipeline
Run: python main.py
"""

import logging
import argparse
import pandas as pd
from pathlib import Path

from src.preprocessor import TextPreprocessor, add_vader_labels
from src.model import SentimentModel, split_data
from src.visualizer import generate_all_plots

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(description="YouTube Comment Sentiment Analyzer")
    parser.add_argument("--data", default="data/raw_comments.csv", help="Path to raw CSV")
    parser.add_argument("--text-col", default="text", help="Column containing comment text")
    parser.add_argument("--label-col", default=None, help="Label column (auto-labeled if omitted)")
    parser.add_argument("--max-features", type=int, default=50000)
    parser.add_argument("--ngram-max", type=int, default=2)
    parser.add_argument("--C", type=float, default=1.0, help="LR regularization strength")
    parser.add_argument("--cv", type=int, default=5, help="Cross-validation folds")
    parser.add_argument("--model-out", default="models/sentiment_model.pkl")
    parser.add_argument("--no-plots", action="store_true", help="Skip visualization")
    return parser.parse_args()


def load_data(path: str, text_col: str) -> pd.DataFrame:
    """Load and basic-validate the dataset."""
    logger.info(f"Loading data from {path}")
    df = pd.read_csv(path)
    assert text_col in df.columns, f"Column '{text_col}' not found. Available: {list(df.columns)}"
    df = df.dropna(subset=[text_col])
    df[text_col] = df[text_col].astype(str)
    logger.info(f"Loaded {len(df):,} comments.")
    return df


def main():
    args = parse_args()

    # ------------------------------------------------------------------ #
    # 1. Load raw data                                                      #
    # ------------------------------------------------------------------ #
    df = load_data(args.data, args.text_col)

    # ------------------------------------------------------------------ #
    # 2. Auto-label with VADER if no label column provided                  #
    # ------------------------------------------------------------------ #
    label_col = args.label_col or "label"
    if label_col not in df.columns:
        logger.info("No label column found — auto-labeling with VADER...")
        df = add_vader_labels(df, text_col=args.text_col)

    label_dist = df[label_col].value_counts()
    logger.info(f"Label distribution:\n{label_dist.to_string()}")

    # ------------------------------------------------------------------ #
    # 3. NLP Preprocessing                                                  #
    # ------------------------------------------------------------------ #
    logger.info("Preprocessing comments...")
    preprocessor = TextPreprocessor()
    df["processed_text"] = preprocessor.process_series(df[args.text_col])

    # Drop empty processed texts
    before = len(df)
    df = df[df["processed_text"].str.strip() != ""].reset_index(drop=True)
    logger.info(f"Removed {before - len(df)} empty comments after preprocessing.")

    # Save processed data
    Path("data").mkdir(exist_ok=True)
    processed_path = "data/processed_comments.csv"
    df.to_csv(processed_path, index=False)
    logger.info(f"Processed data saved to {processed_path}")

    # ------------------------------------------------------------------ #
    # 4. Train / Val / Test split                                           #
    # ------------------------------------------------------------------ #
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(
        df, text_col="processed_text", label_col=label_col
    )

    # ------------------------------------------------------------------ #
    # 5. Train model                                                        #
    # ------------------------------------------------------------------ #
    model = SentimentModel(
        max_features=args.max_features,
        ngram_range=(1, args.ngram_max),
        C=args.C,
    )
    model.fit(X_train, y_train)

    # ------------------------------------------------------------------ #
    # 6. Cross-validation                                                   #
    # ------------------------------------------------------------------ #
    cv_result = model.cross_validate(
        pd.concat([X_train, X_val]),
        pd.concat([y_train, y_val]),
        cv=args.cv,
    )

    # ------------------------------------------------------------------ #
    # 7. Evaluation on held-out test set                                    #
    # ------------------------------------------------------------------ #
    logger.info("Evaluating on test set...")
    metrics = model.evaluate(X_test, y_test)

    # ------------------------------------------------------------------ #
    # 8. Save model                                                         #
    # ------------------------------------------------------------------ #
    model.save(args.model_out)

    # ------------------------------------------------------------------ #
    # 9. Visualizations                                                     #
    # ------------------------------------------------------------------ #
    if not args.no_plots:
        logger.info("Generating visualizations...")
        top_pos = model.top_features("positive")
        top_neg = model.top_features("negative")
        generate_all_plots(
            df=df,
            cm=metrics["confusion_matrix"],
            classes=list(model.classes_),
            top_pos=top_pos,
            top_neg=top_neg,
            cv_scores=cv_result["cv_scores"],
        )

    # ------------------------------------------------------------------ #
    # 10. Summary                                                           #
    # ------------------------------------------------------------------ #
    print("\n" + "="*55)
    print("  FINAL RESULTS")
    print("="*55)
    print(f"  Test Accuracy  : {metrics['accuracy']*100:.2f}%")
    print(f"  F1 (weighted)  : {metrics['f1_weighted']:.4f}")
    if metrics["auc"]:
        print(f"  AUC-ROC        : {metrics['auc']:.4f}")
    print(f"  CV Mean Acc    : {cv_result['mean_accuracy']*100:.2f}% ± {cv_result['std_accuracy']*100:.2f}%")
    print("="*55)
    print(f"  Model saved to : {args.model_out}")
    print(f"  Plots saved to : results/")
    print("="*55 + "\n")


if __name__ == "__main__":
    main()
