# Лабораторная работа 3. Классификация (кредитный скоринг)

> **Формулировка задачи (распознано с `Lab3/Задача.png`):**
> *«Получить лучший F1-score на задаче кредитного скоринга. Сравнить минимум 5 алгоритмов (логистическая регрессия, SVM, дерево, бустинг, ансамбль). Построить матрицу ошибок и ROC-кривую.»*

---

## 0. Что требуется сдать (чек-лист приёмки)

- [ ] Датасет кредитного скоринга загружен и описан (EDA).
- [ ] Полный pipeline предобработки (без утечек данных / без data leakage).
- [ ] Обучено **минимум 5 алгоритмов**:
  1. Логистическая регрессия (базовая линия)
  2. SVM
  3. Решающее дерево (Decision Tree)
  4. Наивный байесовский классификатор (GaussianNB)
  5. Случайный лес (Random Forest — ансамбль/bagging)
  - (бонус) 6-й алгоритм — KNN или градиентный бустинг.
- [ ] Подбор гиперпараметров (GridSearchCV / RandomizedSearchCV) с метрикой `f1`.
- [ ] Сравнительная таблица метрик (F1, precision, recall, ROC-AUC, accuracy).
- [ ] **Матрица ошибок** (confusion matrix) для лучшей модели.
- [ ] **ROC-кривая** (ROC curve) для всех моделей + значения AUC.
- [ ] Вывод: какая модель лучшая по F1 и почему.
- [ ] Оформление в виде ноутбука `Lab3/ЛР3.ipynb` + краткий отчёт/README.

---

## 1. Теоретическая база

### 1.1. Постановка задачи кредитного скоринга
Кредитный скоринг — бинарная классификация: предсказать, вернёт ли заёмщик кредит.
- **Класс `good` (0)** — кредит будет возвращён;
- **Класс `bad` (1)** — дефолт (не возвращён).

Это **задача с сильным дисбалансом классов**: «плохих» заёмщиков обычно 20–35 %. Поэтому **accuracy плохо подходит** как метрика — модель, всегда предсказывающая «good», уже даёт 70–80 % accuracy, но не ловит ни одного дефолта.

### 1.2. Метрики качества (почему именно F1)

Матрица ошибок для бинарного случая:

|                | Pred = 0 (good) | Pred = 1 (bad) |
|----------------|-----------------|----------------|
| **True = 0**   | TN              | FP             |
| **True = 1**   | FN              | TP             |

- **Precision** = TP / (TP + FP) — из тех, кого назвали «плохим», сколько действительно «плохие».
- **Recall (Sensitivity/TPR)** = TP / (TP + FN) — какую долю реальных дефолтов поймали.
- **F1-score** = 2 · Precision · Recall / (Precision + Recall) — гармоническое среднее. Растёт только когда одновременно растут и precision, и recall. **Именно её просят оптимизировать.**
- **ROC-кривая** — TPR против FPR при изменении порога решения.
- **ROC-AUC** = площадь под ROC-кривой. 0.5 — случайное угадывание, 1.0 — идеал. **Независима от порога** и устойчива к дисбалансу (в отличие от accuracy).

> Почему F1, а не ROC-AUC? В дисбалансе ROC-AUC может быть «оптимистичной» (много TN). F1 фокусируется на minority-классе. На практике в скоринге смотрят F1 + recall + ROC-AUC/Gini/KS вместе.

### 1.3. Дисбаланс классов и способы борьбы
- `class_weight='balanced'` в sklearn (меняет вес функции потерь);
- Ресемплинг: **SMOTE**, `RandomOverSampler`, `RandomUnderSampler` (библиотека `imbalanced-learn`);
- Подбор порога решения (threshold tuning) — максимизация F1 по сетке порогов;
- Метрики устойчивые к дисбалансу (F1, recall, ROC-AUC, PR-AUC).

### 1.4. Теория по алгоритмам (коротко)
- **Логистическая регрессия** — линейная модель, `z = wᵀx + b`, `p = σ(z)`. Хорошая интерпретируемая база, требует масштабирования признаков.
- **SVM** — максимизация зазора (margin), ядра `linear`/`rbf`. Обязательна стандартизация. Для вероятностей — `probability=True` (медленно) или `SVC(kernel=...)` + `decision_function` для ROC. `class_weight` важен при дисбалансе.
- **Решающее дерево** — рекурсивное разбиение по критерию Gini/Entropy. Подвержено переобучению → ограничивают `max_depth`, `min_samples_leaf`.
- **Наивный байес (GaussianNB)** — вероятностная модель, основанная на теореме Байеса с допущением условной независимости признаков; для числовых признаков предполагает нормальное распределение. Очень быстрый, хорошо работает как baseline даже при нарушении допущения о независимости. Не требует масштабирования.
- **Случайный лес (Random Forest)** — ансамбль (bagging) из множества решающих деревьев, каждое обучается на бутстрэп-выборке со случайным подмножеством признаков; предсказания усредняются (вероятности) или голосуются. Устойчив к переобучению, даёт `feature_importances_`, хорошо работает при дисбалансе с `class_weight='balanced'`.

---

## 2. Датасет

### 2.1. Рекомендуемый вариант — German Credit (credit-g, OpenML id=31)
1000 объектов, 20 признаков (числовые + категориальные), целевая переменная `class` ∈ {good, bad}, дисбаланс ≈ **70 / 30**. Классика для учебных работ по скорингу.

```python
from sklearn.datasets import fetch_openml
data = fetch_openml("credit-g", version=1, as_frame=True, parser="pandas")
df = data.frame                     # features + target
X_raw, y_raw = data.data, data.target   # y_raw: 'good' / 'bad'
```

### 2.2. Альтернативы
- **UCI "Default of Credit Card Clients"** (30 000 строк, Тайвань) — крупнее, дисбаланс ≈ 78/22.
- **Kaggle "Give Me Some Credit"** (150 000 строк, `SeriousDlqin2yrs`) — реалистичнее, но нужна регистрация.
- Для быстрого прототипа можно взять `fetch_openml("credit-g")` — его советует и документация sklearn.

### 2.3. EDA (разведочный анализ)
1. `df.info()`, `df.describe()`, `df['class'].value_counts(normalize=True)` — размер, типы, баланс классов.
2. Проверка пропусков: `df.isnull().sum()`.
3. Распределения числовых признаков: гистограммы/боксплоты (`sns.histplot`, `sns.boxplot`).
4. Баланс классов: bar-plot (`sns.countplot`).
5. Корреляции / мультиколлинеарность (heatmap).

---

## 3. Предобработка (Pipeline без утечек)

Ключевое правило: **все шаги обучения (масштабирование, кодирование, SMOTE) фитуются только на train**, иначе — утечка данных.

```python
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer

num_cols = X_raw.select_dtypes(include="number").columns
cat_cols = X_raw.select_dtypes(exclude="number").columns

# бинарная кодировка цели: bad -> 1 (миноритарный, "положительный" = интересующий)
y = (y_raw == "bad").astype(int)

X_train, X_test, y_train, y_test = train_test_split(
    X_raw, y, test_size=0.2, random_state=42, stratify=y   # stratify ОБЯЗАТЕЛЕН
)

pre = ColumnTransformer([
    ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                      ("sc",  StandardScaler())]), num_cols),
    ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                      ("oh",  OneHotEncoder(handle_unknown="ignore"))]), cat_cols),
])
```

- Пропуски: медиана (числа), мода (категории).
- Категориальные: One-Hot (или `OrdinalEncoder` для деревьев/бустинга).
- Масштабирование: **обязательно** для LR/SVM/KNN, не нужно для деревьев (но через pipeline не вредит).
- Разбиение: `stratify=y` сохраняет пропорцию классов.

---

## 4. Модели (минимум 5)

| # | Модель | sklearn-класс | Особенности |
|---|--------|---------------|-------------|
| 1 | Логистическая регрессия | `LogisticRegression(max_iter=1000, class_weight='balanced')` | база, масштабирование |
| 2 | SVM | `SVC(kernel='rbf', probability=True, class_weight='balanced')` | медленно с `probability=True` |
| 3 | Дерево | `DecisionTreeClassifier(max_depth=5, class_weight='balanced')` | контроль переобучения |
| 4 | Наивный байес | `GaussianNB()` | очень быстрый, без масштабирования |
| 5 | Случайный лес | `RandomForestClassifier(n_estimators=300, class_weight='balanced')` | ансамбль (bagging) |
| 6 | (бонус) | `KNeighborsClassifier` или `GradientBoostingClassifier` | для разнообразия |

Универсальный шаблон (все модели заворачиваются в `Pipeline` с препроцессором):

```python
from sklearn.naive_bayes import GaussianNB

def build(model):
    return Pipeline([("pre", pre), ("clf", model)])

models = {
    "LogReg":  build(LogisticRegression(max_iter=1000, class_weight="balanced")),
    "SVM":     build(SVC(kernel="rbf", probability=True, class_weight="balanced", random_state=42)),
    "Tree":    build(DecisionTreeClassifier(max_depth=5, class_weight="balanced", random_state=42)),
    "NB":      build(GaussianNB()),
    "RF":      build(RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=42)),
}
```

---

## 5. Метрики и оценка

```python
from sklearn.metrics import (f1_score, precision_score, recall_score,
                             roc_auc_score, accuracy_score, classification_report)

def evaluate(model, X_test, y_test):
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]     # вероятность класса "bad"
    return {
        "F1":        f1_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred),
        "Recall":    recall_score(y_test, y_pred),
        "ROC-AUC":   roc_auc_score(y_test, y_prob),
        "Accuracy":  accuracy_score(y_test, y_pred),
    }
```

- Сравнение — `pandas.DataFrame(results).T.sort_values("F1", ascending=False)`.
- Кросс-валидация: `cross_validate(model, X, y, cv=StratifiedKFold(5), scoring=["f1","roc_auc"])` — устойчивее одного разбиения.
- **Threshold tuning** для максимизации F1 (порог по умолчанию 0.5 часто не оптимален):

```python
import numpy as np
ths = np.linspace(0.05, 0.95, 19)
best_th, best_f1 = 0.5, 0
for t in ths:
    f1 = f1_score(y_test, (y_prob >= t).astype(int))
    if f1 > best_f1: best_th, best_f1 = t, f1
```

---

## 6. Подбор гиперпараметров (оптимизируем F1)

```python
from sklearn.model_selection import GridSearchCV, StratifiedKFold
cv = StratifiedKFold(5, shuffle=True, random_state=42)

param_grid = {"clf__C": [0.01, 0.1, 1, 10], "clf__penalty": ["l2"]}
gs = GridSearchCV(build(LogisticRegression(max_iter=1000, class_weight="balanced")),
                  param_grid, scoring="f1", cv=cv, n_jobs=-1)
gs.fit(X_train, y_train)
print(gs.best_params_, gs.best_score_)
```

Для случайного леса удобнее `RandomizedSearchCV` (пространство больше):
`n_estimators`, `max_depth`, `max_features`, `min_samples_leaf`, `min_samples_split`.

---

## 7. Случайный лес как ансамбль (+ бонус: голосование/стекинг)

**Random Forest** — основной ансамблевый алгоритм в этой работе (п. 5). Настраиваем число деревьев и глубину:

```python
rf = build(RandomForestClassifier(
    n_estimators=500, max_depth=None, max_features="sqrt",
    class_weight="balanced", random_state=42))
```

*(Опционально, как бонус за «+»)* можно собрать голосование или стекинг поверх базовых моделей:

```python
from sklearn.ensemble import VotingClassifier, StackingClassifier

voting = VotingClassifier(
    estimators=[("lr", build(LogisticRegression(...))),
                ("nb", build(GaussianNB())),
                ("rf", build(RandomForestClassifier(...)))],
    voting="soft")                     # soft — усреднение вероятностей (лучше для F1/AUC)
```

---

## 8. Визуализации (обязательные)

### 8.1. Матрица ошибок
```python
from sklearn.metrics import ConfusionMatrixDisplay
ConfusionMatrixDisplay.from_estimator(best_model, X_test, y_test,
                                      display_labels=["good", "bad"], cmap="Blues")
plt.title("Матрица ошибок — лучшая модель")
plt.show()
```
Вариант через seaborn: `sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, fmt="d")`.

### 8.2. ROC-кривая для всех моделей
```python
from sklearn.metrics import RocCurveDisplay
fig, ax = plt.subplots(figsize=(8, 6))
for name, m in fitted_models.items():
    RocCurveDisplay.from_estimator(m, X_test, y_test, name=name, ax=ax)
ax.plot([0, 1], [0, 1], "k--", label="random (AUC=0.5)")
ax.set_title("ROC-кривые моделей кредитного скоринга")
ax.legend()
plt.show()
```

### 8.3. Дополнительно
- Bar-plot сравнения F1/AUC по моделям.
- PR-кривая (`PrecisionRecallDisplay`) — полезна при дисбалансе.
- Важность признаков (для RF/бустинга) — `feature_importances_` или `permutation_importance`.

---

## 9. Структура ноутбука `Lab3/ЛР3.ipynb`

1. Импорты и настройки (`random_state=42`, seed для воспроизводимости).
2. Загрузка датасета + EDA.
3. Предобработка (`ColumnTransformer` + `Pipeline`), train/test split.
4. Определение 5–6 моделей.
5. Кросс-валидация и сравнительная таблица метрик.
6. Подбор гиперпараметров (GridSearch/RandomSearch, `scoring="f1"`).
7. Случайный лес (ансамбль) + (бонус) Voting/Stacking.
8. Финальная оценка на тесте + threshold tuning.
9. Матрица ошибок + ROC-кривые + bar-plot сравнения.
10. Вывод: победитель по F1, ограничения, идеи улучшения.

---

## 10. Частые ошибки (pitfalls)

1. **Утечка данных**: масштабирование/SMOTE до `train_test_split` → завышенные метрики.
2. **Оптимизация accuracy** вместо F1 на дисбалансе.
3. **Забыли `stratify=y`** → случайный перекос классов в тесте.
4. **SVM без масштабирования** → не работает.
5. `SVC(probability=True)` медленный; при больших данных — `LinearSVC` или `SGDClassifier`.
6. **Порог 0.5** не оптимален для F1 — нужен threshold tuning.
7. Оценивать только на одном разбиении — использовать CV.
8. Смешивать `good/bad` в обозначении положительного класса — зафиксировать: **positive = bad = 1**.

---

## 11. Библиотеки и как с ними работать (Python) — ссылки

### scikit-learn (основа всего)
- User Guide — https://scikit-learn.org/stable/user_guide.html
- Model evaluation / метрики — https://scikit-learn.org/stable/modules/model_evaluation.html
- `f1_score` — https://scikit-learn.org/stable/modules/generated/sklearn.metrics.f1_score.html
- `roc_curve` — https://shttps://scikit-learn.org/stable/modules/model_evaluation.htmlcikit-learn.org/stable/modules/generated/sklearn.metrics.roc_curve.html
- `RocCurveDisplay` (пример ROC) — https://scikit-learn.org/stable/auto_examples/model_selection/plot_roc.html
- `ConfusionMatrixDisplay` — https://scikit-learn.org/stable/modules/generated/sklearn.metrics.ConfusionMatrixDisplay.html
- `Pipeline` — https://scikit-learn.org/stable/modules/generated/sklearn.pipeline.Pipeline.html
- `ColumnTransformer` — https://scikit-learn.org/stable/modules/generated/sklearn.compose.ColumnTransformer.html
- `GridSearchCV` — https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GridSearchCV.html
- `StratifiedKFold` — https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedKFold.html
- `cross_validate` — https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.cross_validate.html
- `LogisticRegression` — https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html
- `SVC` — https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVC.html
- `DecisionTreeClassifier` — https://scikit-learn.org/stable/modules/generated/sklearn.tree.DecisionTreeClassifier.html
- `RandomForestClassifier` — https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestClassifier.html
- `GaussianNB` (наивный байес) — https://scikit-learn.org/stable/modules/generated/sklearn.naive_bayes.GaussianNB.html
- Наивный байес (User Guide) — https://scikit-learn.org/stable/modules/naive_bayes.html
- `GradientBoostingClassifier` — https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.GradientBoostingClassifier.html
- `VotingClassifier` — https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.VotingClassifier.html
- `StackingClassifier` — https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.StackingClassifier.html
- Курс-практикум (метрики классификации) — https://inria.github.io/scikit-learn-mooc/python_scripts/metrics_classification.html

### Бустинг (опционально, как бонус 6-го алгоритма)
- XGBoost (документация / Python intro) — https://xgboost.readthedocs.io/en/stable/python/python_intro.html
- LightGBM (Python intro) — https://lightgbm.readthedocs.io/en/latest/Python-Intro.html
- CatBoost (quickstart) — https://catboost.ai/en/docs/concepts/python-quickstart
- Habr: градиентный бустинг с нуля + XGBoost/CatBoost/LightGBM — https://habr.com/ru/articles/799725
- Habr: сравнение реализаций бустинга — https://habr.com/ru/companies/otus/articles/869372

### Дисбаланс классов
- imbalanced-learn (обзор) — https://imbalanced-learn.org/
- User guide — https://imbalanced-learn.org/stable/user_guide.html
- `SMOTE` — https://imbalanced-learn.org/stable/references/generated/imblearn.over_sampling.SMOTE.html
- Пример влияния дисбаланса и `class_weight` — https://imbalanced-learn.org/stable/auto_examples/applications/plot_impact_imbalanced_classes.html

### Данные и визуализация
- OpenML credit-g (German Credit, id=31) — https://www.openml.org/d/31
- Пример sklearn: cost-sensitive learning на German Credit — https://scikit-learn.org/stable/auto_examples/model_selection/plot_cost_sensitive_learning.html
- pandas (10 minutes) — https://pandas.pydata.org/docs/user_guide/10min.html
- seaborn `heatmap` — https://seaborn.pydata.org/generated/seaborn.heatmap.html
- matplotlib pyplot tutorial — https://matplotlib.org/stable/tutorials/pyplot.html

### Статьи (теория, кредитный скоринг)
- Выбор метрик для задач кредитного скоринга (КиберЛенинка) — https://cyberleninka.ru/article/n/vybor-metrik-dlya-zadach-kreditnogo-skoringa
- Сравнительный обзор моделей ML для кредитного скоринга (КиберЛенинка) — https://cyberleninka.ru/article/n/comparative-overview-of-machine-learning-models-for-credit-scoring
- Habr: ML в оценке кредитных рисков (F1, ROC-AUC на практике) — https://habr.com/ru/companies/data_light/articles/858540/
- Habr: Credit Scoring — дерево, лес, нейросети — https://habr.com/ru/articles/1062568

---

## 12. Оценка времени

| Этап | Время |
|------|-------|
| EDA | 0.5–1 ч |
| Preprocessing + pipeline | 1 ч |
| 5 моделей + CV | 1–2 ч |
| Тюнинг гиперпараметров | 1–2 ч |
| Ансамбль | 0.5 ч |
| Визуализации + выводы | 1 ч |
| Оформление | 0.5–1 ч |

---

## 13. Критерии «лучшего F1» в отчёте

1. Указать baseline (всегда предсказываем majority) — показать, что F1 ≈ 0.
2. Показать топ-модель по F1 и её матрицу ошибок.
3. Объяснить компромисс precision/recall и выбранный порог.
4. Построить ROC всех моделей с AUC в легенде.
5. Вывод должен явно называть **номер/имя модели-победителя и её F1**.
