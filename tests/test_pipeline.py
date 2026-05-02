"""
tests/test_pipeline.py
Unit tests for the preprocessing and model modules.
Run: pytest tests/ -v
"""

import pytest
import pandas as pd
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.preprocessor import TextPreprocessor, add_vader_labels
from src.model import SentimentModel, split_data


# -----------------------------------------------------------------------
# Fixtures
# -----------------------------------------------------------------------

@pytest.fixture
def preprocessor():
    return TextPreprocessor()


@pytest.fixture
def small_df():
    return pd.DataFrame({
        "text": [
            "This video is absolutely amazing, loved every second!!",
            "Terrible content. Waste of time. Disliked.",
            "Pretty decent, nothing special though.",
            "https://spam.com check this out!!!",
            "😂😂😂 so funny lmao",
            "SUBSCRIBE TO MY CHANNEL for more!!!",
            "great explanation, really helped me understand",
            "bad video, wrong information, misleading",
        ],
        "label": [
            "positive", "negative", "neutral", "neutral",
            "positive", "neutral", "positive", "negative",
        ]
    })


@pytest.fixture
def model():
    return SentimentModel()


# -----------------------------------------------------------------------
# Preprocessor tests
# -----------------------------------------------------------------------

class TestTextPreprocessor:

    def test_lowercase(self, preprocessor):
        assert preprocessor.clean("HELLO WORLD") == "hello world"

    def test_url_removal(self, preprocessor):
        cleaned = preprocessor.clean("Visit https://example.com for more!")
        assert "http" not in cleaned
        assert "example" not in cleaned

    def test_mention_removal(self, preprocessor):
        cleaned = preprocessor.clean("Thanks @youtube for the platform!")
        assert "@youtube" not in cleaned

    def test_hashtag_removal(self, preprocessor):
        cleaned = preprocessor.clean("Love this #tutorial #python")
        assert "#tutorial" not in cleaned

    def test_emoji_removal(self, preprocessor):
        cleaned = preprocessor.clean("Great video! 😂🔥🎉")
        assert "😂" not in cleaned

    def test_punctuation_removal(self, preprocessor):
        cleaned = preprocessor.clean("Hello, world!!!")
        assert "," not in cleaned
        assert "!" not in cleaned

    def test_process_returns_string(self, preprocessor):
        result = preprocessor.process("This is a sample comment.")
        assert isinstance(result, str)

    def test_empty_string(self, preprocessor):
        assert preprocessor.process("") == ""
        assert preprocessor.process("   ") == ""

    def test_none_like_input(self, preprocessor):
        assert preprocessor.clean(None) == ""

    def test_process_removes_stopwords(self, preprocessor):
        result = preprocessor.process("This is a very good video")
        for stopword in ["this", "is", "a", "very"]:
            assert stopword not in result.split()

    def test_lemmatization(self, preprocessor):
        result = preprocessor.process("The cats are running and playing")
        tokens = result.split()
        assert "cat" in tokens or "run" in tokens  # lemmatized forms

    def test_process_series(self, preprocessor, small_df):
        result = preprocessor.process_series(small_df["text"], verbose=False)
        assert len(result) == len(small_df)
        assert result.dtype == object  # string series


# -----------------------------------------------------------------------
# Model tests
# -----------------------------------------------------------------------

class TestSentimentModel:

    def test_fit_and_predict(self, model, preprocessor, small_df):
        small_df["processed_text"] = preprocessor.process_series(
            small_df["text"], verbose=False
        )
        X = small_df["processed_text"]
        y = small_df["label"]
        model.fit(X, y)
        preds = model.predict(X)
        assert len(preds) == len(X)
        assert set(preds).issubset({"positive", "negative", "neutral"})

    def test_predict_proba(self, model, preprocessor, small_df):
        small_df["processed_text"] = preprocessor.process_series(
            small_df["text"], verbose=False
        )
        X = small_df["processed_text"]
        y = small_df["label"]
        model.fit(X, y)
        proba = model.predict_proba(X)
        assert proba.shape == (len(X), len(model.classes_))
        # Probabilities should sum to ~1
        assert all(abs(row.sum() - 1.0) < 1e-6 for _, row in proba.iterrows())

    def test_predict_single(self, model, preprocessor, small_df):
        small_df["processed_text"] = preprocessor.process_series(
            small_df["text"], verbose=False
        )
        model.fit(small_df["processed_text"], small_df["label"])
        result = model.predict_single("amazing great wonderful content")
        assert "predicted_label" in result
        assert "probabilities" in result
        assert result["predicted_label"] in {"positive", "negative", "neutral"}

    def test_evaluate_returns_metrics(self, model, preprocessor, small_df):
        small_df["processed_text"] = preprocessor.process_series(
            small_df["text"], verbose=False
        )
        X = small_df["processed_text"]
        y = small_df["label"]
        model.fit(X, y)
        metrics = model.evaluate(X, y, verbose=False)
        assert "accuracy" in metrics
        assert "f1_weighted" in metrics
        assert "confusion_matrix" in metrics
        assert 0.0 <= metrics["accuracy"] <= 1.0

    def test_save_and_load(self, model, preprocessor, small_df, tmp_path):
        small_df["processed_text"] = preprocessor.process_series(
            small_df["text"], verbose=False
        )
        model.fit(small_df["processed_text"], small_df["label"])
        save_path = str(tmp_path / "test_model.pkl")
        model.save(save_path)

        loaded = SentimentModel.load(save_path)
        preds_original = model.predict(small_df["processed_text"])
        preds_loaded = loaded.predict(small_df["processed_text"])
        assert list(preds_original) == list(preds_loaded)

    def test_top_features(self, model, preprocessor, small_df):
        small_df["processed_text"] = preprocessor.process_series(
            small_df["text"], verbose=False
        )
        model.fit(small_df["processed_text"], small_df["label"])
        df_feat = model.top_features("positive", n=5)
        assert "feature" in df_feat.columns
        assert "coefficient" in df_feat.columns
        assert len(df_feat) <= 5

    def test_not_fitted_raises(self, model):
        with pytest.raises(AssertionError):
            model.predict(pd.Series(["some text"]))


# -----------------------------------------------------------------------
# Data splitting tests
# -----------------------------------------------------------------------

class TestSplitData:

    def test_split_sizes(self, small_df):
        small_df["processed_text"] = small_df["text"]
        X_train, X_val, X_test, y_train, y_val, y_test = split_data(
            small_df, text_col="processed_text", label_col="label",
            test_size=0.15, val_size=0.10
        )
        total = len(X_train) + len(X_val) + len(X_test)
        assert total == len(small_df)

    def test_no_overlap(self, small_df):
        small_df["processed_text"] = small_df["text"]
        X_train, X_val, X_test, y_train, y_val, y_test = split_data(
            small_df, text_col="processed_text", label_col="label"
        )
        idx_train = set(X_train.index)
        idx_val = set(X_val.index)
        idx_test = set(X_test.index)
        assert idx_train.isdisjoint(idx_val)
        assert idx_train.isdisjoint(idx_test)
        assert idx_val.isdisjoint(idx_test)
