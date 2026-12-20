import { useEffect, useState } from "react";
import { fetchLanguages, predictClass } from "./api.js";

const MIN_YEAR = 1900;
const MAX_YEAR = 2026;
const MAX_PAGES = 100000;
const MAX_RATINGS = 1000000000;
const MAX_REVIEWS = 100000000;

const INITIAL = {
  num_pages: "320",
  ratings_count: "50000",
  text_reviews_count: "1200",
  year: "2005",
  language: "",
};

const FIELDS = [
  { name: "num_pages", label: "Число страниц", step: "1" },
  { name: "ratings_count", label: "Число оценок", step: "1" },
  { name: "text_reviews_count", label: "Число текстовых отзывов", step: "1" },
  { name: "year", label: "Год публикации", step: "1" },
];

function validate(form) {
  const empty = ["num_pages", "ratings_count", "text_reviews_count", "year"].some(
    (name) => String(form[name]).trim() === ""
  );
  if (empty) return "Заполните все поля: страницы, оценки, отзывы и год.";

  const pages = Number(form.num_pages);
  const ratings = Number(form.ratings_count);
  const reviews = Number(form.text_reviews_count);
  const year = Number(form.year);

  if (!Number.isFinite(pages) || pages <= 0) return "Число страниц должно быть больше нуля.";
  if (!Number.isFinite(ratings) || ratings <= 0) return "Число оценок должно быть больше нуля.";
  if (!Number.isFinite(reviews) || reviews < 0) return "Число отзывов не может быть отрицательным.";
  if (pages > MAX_PAGES || ratings > MAX_RATINGS || reviews > MAX_REVIEWS) {
    return "Значения слишком большие — проверьте ввод.";
  }
  if (!Number.isInteger(year) || year < MIN_YEAR || year > MAX_YEAR) {
    return `Год должен быть целым числом в диапазоне ${MIN_YEAR}–${MAX_YEAR}.`;
  }
  if (!form.language) return "Выберите язык книги.";
  return null;
}

export default function App() {
  const [form, setForm] = useState(INITIAL);
  const [languages, setLanguages] = useState([]);
  const [error, setError] = useState("");
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    fetchLanguages()
      .then((list) => {
        setLanguages(list);
        setForm((prev) => ({
          ...prev,
          language: list.includes("eng") ? "eng" : list[0] ?? "",
        }));
      })
      .catch((e) => setError(e.message));
  }, []);

  function update(name, value) {
    setForm((prev) => ({ ...prev, [name]: value }));
  }

  async function handleSubmit(event) {
    event.preventDefault();
    const problem = validate(form);
    if (problem) {
      setError(problem);
      setResult(null);
      return;
    }

    setError("");
    setLoading(true);
    try {
      const data = await predictClass({
        num_pages: Number(form.num_pages),
        ratings_count: Number(form.ratings_count),
        text_reviews_count: Number(form.text_reviews_count),
        year: Number(form.year),
        language: form.language,
      });
      setResult(data);
    } catch (e) {
      setError(e.message);
      setResult(null);
    } finally {
      setLoading(false);
    }
  }

  const CLASS_LABELS = {
    low: "Низкий",
    medium: "Средний",
    high: "Высокий",
  };

  return (
    <main className="page">
      <h1>Goodreads: класс среднего рейтинга</h1>
      <p className="lead">
        По страницам, числу оценок и отзывов, году и языку модель предсказывает,
        попадёт ли книга в нижнюю, среднюю или верхнюю треть по среднему рейтингу.
      </p>

      <form className="form" onSubmit={handleSubmit} noValidate>
        {FIELDS.map((field) => (
          <label key={field.name} className="field">
            <span>{field.label}</span>
            <input
              type="number"
              step={field.step}
              value={form[field.name]}
              onChange={(e) => update(field.name, e.target.value)}
            />
          </label>
        ))}

        <label className="field">
          <span>Язык книги</span>
          <select value={form.language} onChange={(e) => update("language", e.target.value)}>
            {languages.map((lang) => (
              <option key={lang} value={lang}>
                {lang}
              </option>
            ))}
          </select>
        </label>

        <button type="submit" disabled={loading}>
          {loading ? "Считаю…" : "Определить класс"}
        </button>
      </form>

      {error && <p className="error" role="alert">{error}</p>}

      {result && (
        <section className="result">
          <p className="verdict">
            Оценка: <strong>{result.rating.toFixed(2)}</strong> из 5
          </p>
          <p className="verdict">
            Класс: <strong>{CLASS_LABELS[result.class] ?? result.class}</strong>
          </p>
        </section>
      )}
    </main>
  );
}
