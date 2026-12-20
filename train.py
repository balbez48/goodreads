"""Практика №8: подготовка данных, обучение регрессоров, финальный отбор."""
import pickle

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    r2_score,
)
from sklearn.model_selection import KFold, cross_val_predict, cross_validate, train_test_split

from common import (
    CLASS_NAMES, CM_PATH, ERRORS_PATH, FEATURES, MODEL_PATH, N_CLASSES,
    SEED, TEST_SIZE, OneFeatureRegressor, build_language_map,
    load_and_clean, rating_to_class,
)


# ---------- Подготовка данных ----------
data = load_and_clean()
data["language"] = data["language_code"]

# Целевая переменная — сам рейтинг. Классы нужны только для отчётов и стратификации.
y_reg = data["average_rating"].to_numpy(dtype=float)
y_labels, qcut_bins = pd.qcut(
    data["average_rating"], N_CLASSES, labels=CLASS_NAMES, retbins=True
)
y_cls = y_labels.cat.codes.to_numpy()

X = data[FEATURES].copy()

# 80% — обучение и кросс-валидация, 20% — «сейф», открываем один раз в конце.
X_train_df, X_hold_df, yr_train, yr_hold, yc_train, yc_hold = train_test_split(
    X, y_reg, y_cls, test_size=TEST_SIZE, stratify=y_cls, random_state=SEED
)

language_map = build_language_map(X_train_df["language"])
for part in (X_train_df, X_hold_df):
    part["language"] = part["language"].map(language_map).fillna(language_map["other"]).astype(int)

mean = X_train_df[FEATURES].mean().to_numpy(dtype=float)
std = X_train_df[FEATURES].std(ddof=0).to_numpy(dtype=float)
std = np.where(std == 0, 1.0, std)

X_train = (X_train_df[FEATURES].to_numpy(dtype=float) - mean) / std
X_hold = (X_hold_df[FEATURES].to_numpy(dtype=float) - mean) / std


# ---------- Обучение и диагностика ----------
# Для собственной модели берём признак с максимальной |корреляцией| с рейтингом.
correlations = {
    feature: abs(np.corrcoef(X_train[:, i], yr_train)[0, 1])
    for i, feature in enumerate(FEATURES)
}
best_feature = max(correlations, key=correlations.get)
print("Корреляции признаков с рейтингом:", {k: round(v, 3) for k, v in correlations.items()})

models = {
    f"OneFeatureRegressor({best_feature})": OneFeatureRegressor(best_feature),
    "RandomForest": RandomForestRegressor(
        n_estimators=300, min_samples_leaf=10, random_state=SEED, n_jobs=-1
    ),
}

cv = KFold(n_splits=5, shuffle=True, random_state=SEED)
cv_stats = {}
oof_rating = {}

for name, model in models.items():
    res = cross_validate(
        model, X_train, yr_train, cv=cv,
        scoring={"mae": "neg_mean_absolute_error", "r2": "r2"},
    )
    mae_mean, mae_std = -res["test_mae"].mean(), res["test_mae"].std()
    r2_mean = res["test_r2"].mean()
    cv_stats[name] = (mae_mean, mae_std, r2_mean)

    oof_rating[name] = cross_val_predict(model, X_train, yr_train, cv=cv)
    oof_cls = rating_to_class(oof_rating[name], qcut_bins)

    print(f"\n=== {name} ===")
    print(f"MAE по фолдам: mean={mae_mean:.3f}, std={mae_std:.3f}; R2={r2_mean:.3f}")
    print(f"macro-F1 класса (из оценки): {f1_score(yc_train, oof_cls, average='macro'):.3f}")
    print(classification_report(yc_train, oof_cls, target_names=CLASS_NAMES, digits=3, zero_division=0))
    print("Матрица ошибок (out-of-fold):")
    print(confusion_matrix(yc_train, oof_cls))

# Лучшая модель: минимальный MAE, при равенстве — меньший std.
best_name = min(cv_stats, key=lambda n: (cv_stats[n][0], cv_stats[n][1]))
print(f"\nЛучшая модель по кросс-валидации: {best_name}")

best_cls = rating_to_class(oof_rating[best_name], qcut_bins)

# (а) Матрица ошибок лучшей модели картинкой.
cm_oof = confusion_matrix(yc_train, best_cls)
fig, ax = plt.subplots(figsize=(5, 4))
ax.imshow(cm_oof, cmap="Blues")
ax.set_xticks(range(N_CLASSES), CLASS_NAMES)
ax.set_yticks(range(N_CLASSES), CLASS_NAMES)
ax.set_xlabel("Предсказанный класс")
ax.set_ylabel("Истинный класс")
threshold = cm_oof.max() / 2
for i in range(N_CLASSES):
    for j in range(N_CLASSES):
        ax.text(j, i, cm_oof[i, j], ha="center", va="center",
                color="white" if cm_oof[i, j] > threshold else "black")
fig.tight_layout()
fig.savefig(CM_PATH, dpi=120)
plt.close(fig)

# (б) Доля ошибок по 4 квантильным группам ratings_count.
groups = pd.qcut(X_train_df["ratings_count"], 4, labels=["Q1", "Q2", "Q3", "Q4"])
errors = pd.DataFrame({
    "group": groups,
    "ratings_count": X_train_df["ratings_count"],
    "is_error": (best_cls != yc_train).astype(int),
})
error_table = errors.groupby("group", observed=True).agg(
    books=("is_error", "size"),
    error_share=("is_error", "mean"),
    ratings_count_min=("ratings_count", "min"),
    ratings_count_max=("ratings_count", "max"),
)
print("\nДоля ошибок по группам ratings_count:")
print(error_table)
error_table.to_csv(ERRORS_PATH)

# ---------- Финальный отбор и сохранение ----------
best_model = models[best_name]
best_model.fit(X_train, yr_train)

# Сейф открываем один раз.
hold_rating = np.clip(best_model.predict(X_hold), 1.0, 5.0)
hold_cls = rating_to_class(hold_rating, qcut_bins)
hold_mae = mean_absolute_error(yr_hold, hold_rating)
hold_r2 = r2_score(yr_hold, hold_rating)
hold_f1 = f1_score(yc_hold, hold_cls, average="macro")
hold_cm = confusion_matrix(yc_hold, hold_cls)

off_diagonal = hold_cm.copy()
np.fill_diagonal(off_diagonal, 0)
row, col = np.unravel_index(np.argmax(off_diagonal), off_diagonal.shape)

bundle = {
    "model": best_model,
    "mean": mean,
    "std": std,
    "language_map": language_map,
    "feature_names": FEATURES,
    "class_names": CLASS_NAMES,
    "qcut_bins": qcut_bins,
}
with open(MODEL_PATH, "wb") as f:
    pickle.dump(bundle, f)

print(
    f"Лучшая модель — {best_name}. "
    f"На новых данных: MAE = {hold_mae:.3f}, R2 = {hold_r2:.3f}, "
    f"macro-F1 класса = {hold_f1:.3f}. "
    f"Чаще всего она путает {CLASS_NAMES[row]} и {CLASS_NAMES[col]}."
)