# Goodreads: класс среднего рейтинга книги

Классификация книг на «низкий» / «средний» / «высокий» по среднему рейтингу.
Классы — три квантиля `average_rating`. Признаки: страницы, число оценок,
число текстовых отзывов, год публикации, язык.

Интерфейс — React (Vite), модель отдаётся через FastAPI.

## Структура

- `common.py` — константы, чистка данных, `OneFeatureRule`, `prepare_row`
- `train.py` — подготовка, обучение двух моделей, диагностика, сохранение `model.pkl`
- `predict.py` — предсказание по сохранённой модели
- `api.py` — HTTP-API: `GET /api/languages`, `POST /api/predict`
- `tests/test_basic.py` — три теста
- `frontend/` — React-приложение (Vite)
- `data/books.csv` — датасет (положить самому)

`train.py` создаёт `model.pkl`, `confusion_matrix.png`, `errors_by_ratings_count.csv`.

## Запуск

Бэкенд (первый терминал):

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python train.py
uvicorn api:app --reload --port 8000
```

Фронтенд (второй терминал):

```bash
cd frontend
npm install
npm run dev
```

Открыть http://localhost:5173 — Vite проксирует `/api` на порт 8000.

Тесты:

```bash
pytest
```
