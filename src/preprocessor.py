"""
NLP Preprocessing Pipeline
Cleans and normalizes raw YouTube comments for downstream ML tasks.
"""

import re
import string
import logging
from typing import List, Optional

import pandas as pd
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

# Download required NLTK resources (safe to call multiple times)
for resource in ["punkt", "punkt_tab", "stopwords", "wordnet", "omw-1.4"]:
    try:
        nltk.download(resource, quiet=True)
    except Exception:
        pass

logger = logging.getLogger(__name__)


class TextPreprocessor:
    """
    Full NLP preprocessing pipeline for YouTube comments.

    Steps applied (in order):
        1. Lowercase
        2. URL removal
        3. Mention / hashtag stripping
        4. Emoji removal
        5. Punctuation & special character removal
        6. Number normalization
        7. Tokenization
        8. Stopword removal
        9. Lemmatization
        10. Short-token filtering (< 2 chars)
    """

    def __init__(
        self,
        language: str = "english",
        extra_stopwords: Optional[List[str]] = None,
        min_token_length: int = 2,
    ):
        self.lemmatizer = WordNetLemmatizer()
        self.stop_words = set(stopwords.words(language))
        if extra_stopwords:
            self.stop_words.update(extra_stopwords)
        self.min_token_length = min_token_length

        # Compiled regex patterns for speed
        self._url_re = re.compile(r"https?://\S+|www\.\S+")
        self._mention_re = re.compile(r"@\w+")
        self._hashtag_re = re.compile(r"#\w+")
        self._emoji_re = re.compile(
            "["
            "\U0001F600-\U0001F64F"
            "\U0001F300-\U0001F5FF"
            "\U0001F680-\U0001F6FF"
            "\U0001F1E0-\U0001F1FF"
            "\U00002702-\U000027B0"
            "\U000024C2-\U0001F251"
            "]+",
            flags=re.UNICODE,
        )
        self._punct_re = re.compile(r"[%s]" % re.escape(string.punctuation))
        self._whitespace_re = re.compile(r"\s+")
        self._number_re = re.compile(r"\b\d+\b")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def clean(self, text: str) -> str:
        """Return a cleaned (but not tokenized) version of the text."""
        if not isinstance(text, str) or not text.strip():
            return ""
        text = text.lower()
        text = self._url_re.sub(" ", text)
        text = self._mention_re.sub(" ", text)
        text = self._hashtag_re.sub(" ", text)
        text = self._emoji_re.sub(" ", text)
        text = self._punct_re.sub(" ", text)
        text = self._number_re.sub("NUM", text)
        text = self._whitespace_re.sub(" ", text).strip()
        return text

    def tokenize(self, text: str) -> List[str]:
        """Tokenize cleaned text."""
        return word_tokenize(text)

    def remove_stopwords(self, tokens: List[str]) -> List[str]:
        return [t for t in tokens if t not in self.stop_words]

    def lemmatize(self, tokens: List[str]) -> List[str]:
        return [self.lemmatizer.lemmatize(t) for t in tokens]

    def filter_short(self, tokens: List[str]) -> List[str]:
        return [t for t in tokens if len(t) >= self.min_token_length]

    def process(self, text: str) -> str:
        """
        Full pipeline: clean → tokenize → remove stopwords →
        lemmatize → filter short tokens → rejoin as string.
        """
        cleaned = self.clean(text)
        if not cleaned:
            return ""
        tokens = self.tokenize(cleaned)
        tokens = self.remove_stopwords(tokens)
        tokens = self.lemmatize(tokens)
        tokens = self.filter_short(tokens)
        return " ".join(tokens)

    def process_series(self, series: pd.Series, verbose: bool = True) -> pd.Series:
        """
        Apply full pipeline to a pandas Series.
        Returns a new Series of processed strings.
        """
        total = len(series)
        processed = []
        for i, text in enumerate(series, 1):
            processed.append(self.process(text))
            if verbose and i % 5000 == 0:
                logger.info(f"  Preprocessed {i}/{total} comments...")
        logger.info(f"Preprocessing complete. {total} comments processed.")
        return pd.Series(processed, index=series.index)


# ------------------------------------------------------------------
# Labeling utilities
# ------------------------------------------------------------------

def label_by_sentiment_score(df: pd.DataFrame, score_col: str = "sentiment_score") -> pd.DataFrame:
    """
    Convert a numeric sentiment score to categorical labels.
    Assumes scores are in [-1, 1] (e.g., from VADER or TextBlob).
    """
    def _map(score):
        if score >= 0.05:
            return "positive"
        elif score <= -0.05:
            return "negative"
        else:
            return "neutral"

    df["label"] = df[score_col].apply(_map)
    return df


def label_by_likes(df: pd.DataFrame, like_col: str = "likes") -> pd.DataFrame:
    """
    Heuristic labeling: high-like comments are positive, no-like are neutral.
    This is a fallback when sentiment scores aren't available.
    """
    q75 = df[like_col].quantile(0.75)
    q25 = df[like_col].quantile(0.25)

    def _map(likes):
        if likes >= q75:
            return "positive"
        elif likes <= q25:
            return "negative"
        else:
            return "neutral"

    df["label"] = df[like_col].apply(_map)
    return df


def add_vader_labels(df: pd.DataFrame, text_col: str = "text") -> pd.DataFrame:
    """
    Auto-label comments using VADER sentiment analyzer.
    Adds columns: vader_compound, vader_pos, vader_neu, vader_neg, label
    """
    try:
        from nltk.sentiment.vader import SentimentIntensityAnalyzer
        nltk.download("vader_lexicon", quiet=True)
        sia = SentimentIntensityAnalyzer()

        scores = df[text_col].apply(lambda t: sia.polarity_scores(str(t)))
        df["vader_compound"] = scores.apply(lambda s: s["compound"])
        df["vader_pos"] = scores.apply(lambda s: s["pos"])
        df["vader_neu"] = scores.apply(lambda s: s["neu"])
        df["vader_neg"] = scores.apply(lambda s: s["neg"])
        df = label_by_sentiment_score(df, score_col="vader_compound")
        logger.info("VADER labeling complete.")
    except ImportError:
        logger.warning("VADER not available. Install nltk and download vader_lexicon.")
    return df
