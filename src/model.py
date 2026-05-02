"""
Sentiment Classification Model
TF-IDF vectorization + Logistic Regression with full evaluation suite.
"""

import logging
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Tuple, Dict, Optional

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
    f1_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder

logger = logging.getLogger(__name__)


class SentimentModel:
    """
    End-to-end sentiment classification pipeline.

    Architecture:
        TF-IDF Vectorizer → Logistic Regression (one-vs-rest)

    Supports:
        - Binary classification (positive / negative)
        - Multi-class classification (positive / neutral / negative)
    """

    def __init__(
        self,
        max_features: int = 50_000,
        ngram_range: Tuple[int, int] = (1, 2),
        min_df: int = 3,
        max_df: float = 0.95,
        sublinear_tf: bool = True,
        C: float = 1.0,
        max_iter: int = 1000,
        solver: str = "lbfgs",
        multi_class: str = "auto",
        random_state: int = 42,
    ):
        self.tfidf = TfidfVectorizer(
            max_features=max_features,
            ngram_range=ngram_range,
            min_df=min_df,
            max_df=max_df,
            sublinear_tf=sublinear_tf,
            strip_accents="unicode",
            analyzer="word",
            token_pattern=r"\b[a-zA-Z]{2,}\b",
        )
        self.clf = LogisticRegression(
            C=C,
            max_iter=max_iter,
            solver=solver,
            multi_class=multi_class,
            random_state=random_state,
            n_jobs=-1,
        )
        self.pipeline = Pipeline([
            ("tfidf", self.tfidf),
            ("clf", self.clf),
        ])
        self.label_encoder = LabelEncoder()
        self.classes_ = None
        self.is_fitted = False

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def fit(
        self,
        X_train: pd.Series,
        y_train: pd.Series,
    ) -> "SentimentModel":
        """Fit the TF-IDF + LR pipeline."""
        logger.info(f"Training on {len(X_train):,} samples...")
        logger.info(f"Label distribution:\n{y_train.value_counts()}")

        y_enc = self.label_encoder.fit_transform(y_train)
        self.classes_ = self.label_encoder.classes_
        self.pipeline.fit(X_train, y_enc)
        self.is_fitted = True
        logger.info("Training complete.")
        return self

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------

    def evaluate(
        self,
        X_test: pd.Series,
        y_test: pd.Series,
        verbose: bool = True,
    ) -> Dict:
        """
        Evaluate model on test set.

        Returns dict with accuracy, f1, auc, confusion_matrix, report.
        """
        assert self.is_fitted, "Model must be fitted before evaluation."
        y_enc = self.label_encoder.transform(y_test)
        y_pred = self.pipeline.predict(X_test)

        acc = accuracy_score(y_enc, y_pred)
        f1 = f1_score(y_enc, y_pred, average="weighted")
        cm = confusion_matrix(y_enc, y_pred)
        report = classification_report(
            y_enc, y_pred,
            target_names=self.classes_,
            output_dict=True,
        )

        # AUC (works for binary and multiclass)
        try:
            proba = self.pipeline.predict_proba(X_test)
            if len(self.classes_) == 2:
                auc = roc_auc_score(y_enc, proba[:, 1])
            else:
                auc = roc_auc_score(y_enc, proba, multi_class="ovr", average="weighted")
        except Exception:
            auc = None

        metrics = {
            "accuracy": round(acc, 4),
            "f1_weighted": round(f1, 4),
            "auc": round(auc, 4) if auc else None,
            "confusion_matrix": cm.tolist(),
            "classification_report": report,
        }

        if verbose:
            logger.info(f"\n{'='*50}")
            logger.info(f"  Accuracy : {acc:.4f} ({acc*100:.2f}%)")
            logger.info(f"  F1 Score : {f1:.4f}")
            logger.info(f"  AUC-ROC  : {auc:.4f}" if auc else "  AUC-ROC : N/A")
            logger.info(f"\nClassification Report:\n"
                        f"{classification_report(y_enc, y_pred, target_names=self.classes_)}")
            logger.info(f"Confusion Matrix:\n{cm}")
            logger.info(f"{'='*50}\n")

        return metrics

    def cross_validate(
        self,
        X: pd.Series,
        y: pd.Series,
        cv: int = 5,
    ) -> Dict:
        """Run stratified k-fold cross-validation."""
        logger.info(f"Running {cv}-fold cross-validation...")
        y_enc = self.label_encoder.fit_transform(y)
        skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=42)

        scores = cross_val_score(
            self.pipeline, X, y_enc,
            cv=skf, scoring="accuracy", n_jobs=-1,
        )
        result = {
            "cv_scores": scores.tolist(),
            "mean_accuracy": round(scores.mean(), 4),
            "std_accuracy": round(scores.std(), 4),
        }
        logger.info(f"CV Accuracy: {scores.mean():.4f} ± {scores.std():.4f}")
        return result

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def predict(self, texts: pd.Series) -> np.ndarray:
        """Predict sentiment labels for new texts."""
        assert self.is_fitted
        y_enc = self.pipeline.predict(texts)
        return self.label_encoder.inverse_transform(y_enc)

    def predict_proba(self, texts: pd.Series) -> pd.DataFrame:
        """Return class probabilities."""
        assert self.is_fitted
        proba = self.pipeline.predict_proba(texts)
        return pd.DataFrame(proba, columns=self.classes_)

    def predict_single(self, text: str) -> Dict:
        """Classify a single comment string."""
        assert self.is_fitted
        series = pd.Series([text])
        label = self.predict(series)[0]
        proba_df = self.predict_proba(series)
        return {
            "text": text,
            "predicted_label": label,
            "probabilities": proba_df.iloc[0].to_dict(),
        }

    # ------------------------------------------------------------------
    # Model persistence
    # ------------------------------------------------------------------

    def save(self, path: str = "models/sentiment_model.pkl") -> None:
        """Serialize the full pipeline to disk."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({
            "pipeline": self.pipeline,
            "label_encoder": self.label_encoder,
            "classes": self.classes_,
        }, path)
        logger.info(f"Model saved to {path}")

    @classmethod
    def load(cls, path: str = "models/sentiment_model.pkl") -> "SentimentModel":
        """Load a serialized model."""
        data = joblib.load(path)
        model = cls()
        model.pipeline = data["pipeline"]
        model.tfidf = model.pipeline.named_steps["tfidf"]
        model.clf = model.pipeline.named_steps["clf"]
        model.label_encoder = data["label_encoder"]
        model.classes_ = data["classes"]
        model.is_fitted = True
        logger.info(f"Model loaded from {path}")
        return model

    # ------------------------------------------------------------------
    # Feature analysis
    # ------------------------------------------------------------------

    def top_features(self, label: str, n: int = 20) -> pd.DataFrame:
        """
        Return the top n TF-IDF features (words) for a given sentiment label.
        Useful for explainability and sanity checking.
        """
        assert self.is_fitted
        label_idx = list(self.classes_).index(label)
        feature_names = np.array(self.tfidf.get_feature_names_out())
        coefs = self.clf.coef_[label_idx] if len(self.classes_) > 2 else self.clf.coef_[0]
        top_idx = np.argsort(coefs)[-n:][::-1]
        return pd.DataFrame({
            "feature": feature_names[top_idx],
            "coefficient": coefs[top_idx],
        })


# ------------------------------------------------------------------
# Data splitting utility
# ------------------------------------------------------------------

def split_data(
    df: pd.DataFrame,
    text_col: str = "processed_text",
    label_col: str = "label",
    test_size: float = 0.15,
    val_size: float = 0.10,
    random_state: int = 42,
) -> Tuple:
    """
    Split DataFrame into train / validation / test sets (stratified).

    Returns: X_train, X_val, X_test, y_train, y_val, y_test
    """
    X = df[text_col]
    y = df[label_col]

    # First split: train+val vs test
    X_tv, X_test, y_tv, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )
    # Second split: train vs val
    val_ratio = val_size / (1 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_tv, y_tv, test_size=val_ratio, stratify=y_tv, random_state=random_state
    )

    logger.info(
        f"Data split → Train: {len(X_train):,} | Val: {len(X_val):,} | Test: {len(X_test):,}"
    )
    return X_train, X_val, X_test, y_train, y_val, y_test
