"""Загрузка сохранённой модели и предсказание оценки и класса по признакам книги."""
import pickle
from pathlib import Path

import numpy as np

from common import prepare_row, rating_to_class

with open(Path(__file__).parent / "model.pkl", "rb") as f:
    BUNDLE = pickle.load(f)


def predict(num_pages, ratings_count, text_reviews_count, year, language) -> tuple[float, str]:
    values = {
        "num_pages": num_pages,
        "ratings_count": ratings_count,
        "text_reviews_count": text_reviews_count,
        "year": year,
        "language": language,
    }
    row = prepare_row(values, BUNDLE).reshape(1, -1)
    rating = round(float(np.clip(BUNDLE["model"].predict(row)[0], 1.0, 5.0)), 2)
    code = int(rating_to_class(rating, BUNDLE["qcut_bins"]))
    return rating, BUNDLE["class_names"][code]