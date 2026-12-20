"""Общие константы, чистка данных и преобразование одного примера."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin

DATA_PATH = Path(__file__).parent / "data" / "books.csv"
MODEL_PATH = Path(__file__).parent / "model.pkl"
CM_PATH = Path(__file__).parent / "confusion_matrix.png"
ERRORS_PATH = Path(__file__).parent / "errors_by_ratings_count.csv"

SEED = 42
TEST_SIZE = 0.2
N_CLASSES = 3
CLASS_NAMES = ["низкий", "средний", "высокий"]
FEATURES = ["num_pages", "ratings_count", "text_reviews_count", "year", "language"]
MIN_LANGUAGE_COUNT = 50


def load_and_clean(path=DATA_PATH) -> pd.DataFrame:
    """Загрузка books.csv и чистка: пробелы в именах колонок, нули, год из даты."""
    df = pd.read_csv(path, on_bad_lines="skip")
    df.columns = [c.strip() for c in df.columns]

    numeric = ["average_rating", "num_pages", "ratings_count", "text_reviews_count"]
    for col in numeric:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=numeric)

    df = df[(df["average_rating"] > 0) & (df["num_pages"] > 0) & (df["ratings_count"] > 0)]

    df["year"] = pd.to_datetime(df["publication_date"], errors="coerce").dt.year
    df = df.dropna(subset=["year", "language_code"])

    return df.reset_index(drop=True)


def build_language_map(languages: pd.Series) -> dict:
    """Редкие языки (< MIN_LANGUAGE_COUNT книг) сводим в один код "other"."""
    counts = languages.value_counts()
    frequent = sorted(counts[counts >= MIN_LANGUAGE_COUNT].index)
    mapping = {lang: code for code, lang in enumerate(frequent)}
    mapping["other"] = len(mapping)
    return mapping


def prepare_row(values: dict, bundle: dict) -> np.ndarray:
    """Один пример -> числовой вектор теми же правилами, что и в train.py."""
    language = values["language"]
    if language not in bundle["language_map"]:
        language = "other"

    raw = np.array(
        [
            float(values["num_pages"]),
            float(values["ratings_count"]),
            float(values["text_reviews_count"]),
            float(values["year"]),
            float(bundle["language_map"][language]),
        ],
        dtype=float,
    )
    return (raw - bundle["mean"]) / bundle["std"]


def rating_to_class(rating, qcut_bins):
    """Оценка -> код класса. Округляем так же, как показываем пользователю."""
    rating = np.round(rating, 2)
    return np.digitize(rating, np.round(np.asarray(qcut_bins)[1:-1], 2))


class OneFeatureRegressor(RegressorMixin, BaseEstimator):
    """Правило по одному признаку: делим признак на n_bins квантильных
    интервалов, в каждом предсказываем средний рейтинг обучающих книг."""

    def __init__(self, feature="ratings_count", n_bins=3):
        self.feature = feature
        self.n_bins = n_bins

    def _values(self, X):
        if isinstance(X, pd.DataFrame):
            return X[self.feature].to_numpy(dtype=float)
        return np.asarray(X, dtype=float)[:, FEATURES.index(self.feature)]

    def fit(self, X, y):
        values = self._values(X)
        y = np.asarray(y, dtype=float)

        inner = np.linspace(0, 1, self.n_bins + 1)[1:-1]
        self.thresholds_ = np.quantile(values, inner)

        bins = np.digitize(values, self.thresholds_)
        overall = y.mean()
        # пустой интервал (возможен при совпадающих порогах) -> общее среднее
        self.bin_means_ = np.array(
            [y[bins == b].mean() if np.any(bins == b) else overall
             for b in range(self.n_bins)]
        )
        return self

    def predict(self, X):
        return self.bin_means_[np.digitize(self._values(X), self.thresholds_)]