"""Практика №10: три базовых теста."""
import sys
from pathlib import Path

# pytest запускается из корня проекта, но корень не попадает в sys.path
# (в tests/ нет __init__.py), поэтому добавляем его вручную одной строкой.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi.testclient import TestClient

from api import app
from common import CLASS_NAMES
from predict import predict

EXAMPLE = dict(num_pages=320, ratings_count=50_000, text_reviews_count=1_200, year=2005, language="eng")


def test_predict_runs():
    assert predict(**EXAMPLE) is not None


def test_predict_format():
    result = predict(**EXAMPLE)
    assert isinstance(result, str)
    assert result in CLASS_NAMES


def test_api_predict():
    # Интерфейс теперь React, поэтому «запуск приложения» проверяем на его бэкенде.
    client = TestClient(app)
    response = client.post("/api/predict", json=EXAMPLE)
    assert response.status_code == 200
    assert response.json()["class"] in CLASS_NAMES
