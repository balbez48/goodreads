"""Практика №9: HTTP-API модели, которое вызывает React-интерфейс."""
import numpy as np
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from common import prepare_row, rating_to_class
from predict import BUNDLE

MIN_YEAR, MAX_YEAR = 1900, 2026
MAX_PAGES = 100_000
MAX_RATINGS = 1_000_000_000
MAX_REVIEWS = 100_000_000
FRONTEND_ORIGIN = "http://localhost:5173"

app = FastAPI(title="Goodreads: класс среднего рейтинга")

# Vite в режиме разработки живёт на другом порту, поэтому CORS нужен явно.
app.add_middleware(
    CORSMiddleware,
    allow_origins=[FRONTEND_ORIGIN],
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


class BookIn(BaseModel):
    """Те же ограничения, что и в проверке на дурака на клиенте."""

    num_pages: int = Field(gt=0, le=MAX_PAGES)
    ratings_count: int = Field(gt=0, le=MAX_RATINGS)
    text_reviews_count: int = Field(ge=0, le=MAX_REVIEWS)
    year: int = Field(ge=MIN_YEAR, le=MAX_YEAR)
    language: str


@app.get("/api/languages")
def languages() -> list[str]:
    return sorted(lang for lang in BUNDLE["language_map"] if lang != "other")


@app.post("/api/predict")
def predict_class(book: BookIn) -> dict:
    row = prepare_row(book.model_dump(), BUNDLE).reshape(1, -1)
    rating = float(np.clip(BUNDLE["model"].predict(row)[0], 1.0, 5.0))
    rating = round(rating, 2)

    class_idx = int(rating_to_class(rating, BUNDLE["qcut_bins"]))
    return {"rating": rating, "class": BUNDLE["class_names"][class_idx]}