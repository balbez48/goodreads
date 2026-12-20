const BASE = "/api";

async function readError(response) {
  const data = await response.json().catch(() => null);
  const detail = data?.detail;
  if (Array.isArray(detail) && detail.length > 0) return detail[0].msg;
  if (typeof detail === "string") return detail;
  return `Сервер ответил ошибкой ${response.status}`;
}

export async function fetchLanguages() {
  const response = await fetch(`${BASE}/languages`);
  if (!response.ok) throw new Error(await readError(response));
  return response.json();
}

export async function predictClass(payload) {
  const response = await fetch(`${BASE}/predict`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!response.ok) throw new Error(await readError(response));
  return response.json();
}
