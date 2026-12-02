import os
import glob
import json
import time
import pickle
import platform

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from PIL import Image

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

from xgboost import XGBClassifier
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier


DATA_DIR = "dog-cat-full-dataset/data"
OUT_DIR = "my_dataset_results"
IMG_SIZE = 64
N_PER_CLASS = 100          # по 100 картинок каждого класса в train и test
RANDOM_STATE = 42
DATASET_NAME = "Cats vs Dogs"

os.makedirs(OUT_DIR, exist_ok=True)


def load_images_from_dir(class_dir, label, limit):
    paths = sorted(glob.glob(os.path.join(class_dir, "*")))
    X, y = [], []
    skipped = 0
    for path in paths:
        if len(X) >= limit:
            break
        try:
            img = Image.open(path).convert("L").resize((IMG_SIZE, IMG_SIZE))
            X.append(np.array(img, dtype=float).ravel() / 255.0)
            y.append(label)
        except Exception:
            skipped += 1
            continue
    return X, y, skipped


def load_split(split, limit=N_PER_CLASS):
    #Загружает limit котов (0) и limit собак
    X, y, skipped = [], [], 0
    for cls, label in (("cats", 0), ("dogs", 1)):
        cx, cy, sk = load_images_from_dir(os.path.join(DATA_DIR, split, cls), label, limit)
        print(f"  {split}/{cls}: {len(cy)} картинок")
        X += cx
        y += cy
        skipped += sk
    return np.array(X), np.array(y), skipped


print(f"Загрузка датасета {DATASET_NAME}...")
X_train, y_train, skipped_train = load_split("train")
X_test, y_test, skipped_test = load_split("test")

print(f"  Train: {len(y_train)} (коты 0: {(y_train == 0).sum()}, собаки 1: {(y_train == 1).sum()})")
print(f"  Test:  {len(y_test)} (коты 0: {(y_test == 0).sum()}, собаки 1: {(y_test == 1).sum()})")
print(f"  Признаков на объект: {X_train.shape[1]}")


# EDA
fig = plt.figure(figsize=(15, 6))
gs = fig.add_gridspec(2, 10, width_ratios=[4, 4, 4, 4, 4, 1, 1, 1, 1, 1],
                      height_ratios=[1, 1], hspace=0.35, wspace=0.3)

# Количество изображений по классам и сплитам
ax = fig.add_subplot(gs[:, :5])
class_labels = ["Кошки", "Собаки"]
x = np.arange(2)
w = 0.36
train_counts = [(y_train == 0).sum(), (y_train == 1).sum()]
test_counts = [(y_test == 0).sum(), (y_test == 1).sum()]
bars_train = ax.bar(x - w / 2, train_counts, w, label="Обучение", color="#284C69")
bars_test = ax.bar(x + w / 2, test_counts, w, label="Тест", color="#B66536")
for bars in (bars_train, bars_test):
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 2,
                f"{int(b.get_height())}", ha="center", va="bottom", fontsize=10)
ax.set_xticks(x)
ax.set_xticklabels(class_labels)
ax.set_ylabel("Количество изображений")
ax.set_title("(a) Количество изображений по классам")
ax.legend()

# Примеры изображений: 5 кошек и 5 собак
titles = ["Кошки", "Собаки"]
for row, (label, title) in enumerate([(0, titles[0]), (1, titles[1])]):
    idx = np.where(y_train == label)[0][:5]
    for col, i in enumerate(idx):
        sub = fig.add_subplot(gs[row, 5 + col])
        sub.imshow(X_train[i].reshape(IMG_SIZE, IMG_SIZE), cmap="gray")
        sub.axis("off")
        if col == 0:
            sub.set_ylabel(title, fontsize=10)

plt.suptitle("Cats vs Dogs: классы и примеры изображений 64×64", fontsize=13, y=1.02)
plt.savefig(os.path.join(OUT_DIR, "eda_images.png"), dpi=150, bbox_inches="tight")
plt.show()



# Обучение и сравнение 8 моделей
prep = Pipeline([
    ("scale", StandardScaler()),          # PCA требует масштабирования
    ("pca", PCA(n_components=100, random_state=RANDOM_STATE, whiten=True)),
])

models = {
    "XGBoost": XGBClassifier(
        n_estimators=100, max_depth=4, learning_rate=0.1,
        n_jobs=-1, random_state=RANDOM_STATE, eval_metric="logloss"
    ),
    "CatBoost": CatBoostClassifier(
        iterations=100, depth=4, learning_rate=0.1,
        verbose=0, allow_writing_files=False, random_seed=RANDOM_STATE
    ),
    "LightGBM": LGBMClassifier(
        n_estimators=100, max_depth=4, learning_rate=0.1,
        verbosity=-1, n_jobs=-1, random_state=RANDOM_STATE
    ),
    "SVM": SVC(random_state=RANDOM_STATE),
    "LogReg": LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
    "Decision Tree": DecisionTreeClassifier(max_depth=6, random_state=RANDOM_STATE),
    "Random Forest": RandomForestClassifier(
        n_estimators=100, max_depth=10, n_jobs=-1, random_state=RANDOM_STATE
    ),
    "Naive Bayes": GaussianNB(),
}

results = []
conf_matrices = {}
for model_name, model in models.items():
    print(f"{model_name}: ", end=" ")
    pipe = Pipeline([("prep", prep), ("model", model)])

    t = time.time()
    pipe.fit(X_train, y_train)
    train_time = time.time() - t

    y_pred = pipe.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average="macro")
    size_mb = len(pickle.dumps(pipe)) / 1024 ** 2

    results.append([DATASET_NAME, model_name, round(acc, 4), round(f1, 4),
                    round(train_time, 3), round(size_mb, 3)])
    conf_matrices[model_name] = confusion_matrix(y_test, y_pred).tolist()
    print(f"Acc: {acc:.3f} | F1: {f1:.3f} | Time: {train_time:.2f}с | Size: {size_mb:.3f}МБ")

df = pd.DataFrame(results, columns=[
    "dataset", "model", "accuracy", "f1_macro", "fit_s", "size_mib"
])

print("\nИтоговая таблица:")
print(df.to_string(index=False))
df.to_csv(os.path.join(OUT_DIR, "results.csv"), index=False, encoding="utf-8-sig")
with open(os.path.join(OUT_DIR, "confusion_matrices.json"), "w", encoding="utf-8") as f:
    json.dump(conf_matrices, f, ensure_ascii=False, indent=2)


# Графики
sns.set_theme(style="whitegrid")
MODEL_ORDER = list(df["model"])
COLORS = ["#284C69", "#B66536", "#0B847C"]


def style_axis(ax, title, xlabel):
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("")
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)


# (a) Accuracy, (б) F1-macro
fig, axes = plt.subplots(1, 2, figsize=(15, 7))
for ax, metric, label in zip(axes, ["accuracy", "f1_macro"], ["(a) Accuracy", "(б) F1-macro"]):
    values = df[metric].values
    bars = ax.barh(MODEL_ORDER, values, color=COLORS[0])
    ax.invert_yaxis()
    for b, v in zip(bars, values):
        ax.text(v + 0.008, b.get_y() + b.get_height() / 2,
                f"{v:.3f}", va="center", fontsize=9)
    ax.set_xlim(0, 1.08)
    style_axis(ax, label, "Значение метрики")

fig.suptitle("Качество моделей (Cats vs Dogs)", fontsize=14)
plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.savefig(os.path.join(OUT_DIR, "quality.png"), dpi=150)
plt.show()

# (a) время обучения, (б) размер модели
fig, axes = plt.subplots(1, 2, figsize=(15, 7))
for ax, metric, label, color, fmt in [
    (axes[0], "fit_s", "(a) Обучение, с", COLORS[1], "{:.4f}"),
    (axes[1], "size_mib", "(б) Размер, МиБ", COLORS[2], "{:.3f}"),
]:
    values = df[metric].values
    bars = ax.barh(MODEL_ORDER, values, color=color)
    ax.set_xscale("log")
    ax.invert_yaxis()
    for b, v in zip(bars, values):
        ax.text(v * 1.08, b.get_y() + b.get_height() / 2,
                fmt.format(v), va="center", fontsize=9)
    style_axis(ax, label, "Значение (логарифмическая шкала)")

fig.suptitle("Стоимость моделей (Cats vs Dogs)", fontsize=14)
plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.savefig(os.path.join(OUT_DIR, "cost.png"), dpi=150)
plt.show()

# (a) Accuracy, (б) F1-macro
fig, axes = plt.subplots(1, 2, figsize=(12, 7))
for ax, metric, label in zip(axes, ["accuracy", "f1_macro"], ["(a) Accuracy", "(б) F1-macro"]):
    matrix = df.pivot(index="model", columns="dataset", values=metric).loc[MODEL_ORDER]
    sns.heatmap(
        matrix, annot=True, fmt=".3f", cmap="YlGnBu", vmin=0, vmax=1,
        linewidths=0.5, cbar=(ax is axes[0]), ax=ax,
        cbar_kws={"label": "Значение"} if ax is axes[0] else None,
    )
    ax.set_title(label)
    ax.set_xlabel("")
    ax.set_ylabel("")

fig.suptitle("Тепловые карты качества", fontsize=14)
plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.savefig(os.path.join(OUT_DIR, "heatmap.png"), dpi=150)
plt.show()

print("\nЛучшие модели по F1-macro:")
best = df.loc[df["f1_macro"].idxmax()]
print(f"  {best['model']} — F1={best['f1_macro']:.4f}, Accuracy={best['accuracy']:.4f}")
print(f"\nВсе результаты и графики сохранены в папку: {OUT_DIR}/")
