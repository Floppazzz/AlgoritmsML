import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import (
    confusion_matrix, f1_score, precision_score,
    recall_score, roc_auc_score, roc_curve
)
from sklearn.calibration import CalibratedClassifierCV

RANDOM_STATE = 42

df = pd.read_csv('loan_default.csv')

df = df.drop(columns=['loan_id'])

print("Первые 5 строк датасета:")
print(df.head())
print("\nИнформация о структуре данных:")
print(df.info())
print("\nКоличество пропусков в столбцах:", df.isnull().sum().sum())
print(df[['annual_income', 'credit_score', 'loan_amount', 'default']].describe())

# Анализ дисбаланса классов
class_counts = df['default'].value_counts()
print("\nРаспределение целевой переменной default:")
print(class_counts)
print(f"Доля клиентов с дефолтом: {class_counts[1] / len(df) * 100:.3f}%")

# Распределение классов
plt.figure(figsize=(7, 5))
ax = sns.countplot(data=df, x='default', hue='default', palette=['skyblue', 'crimson'], legend=False)
plt.title('Распределение целевой переменной (default)', fontsize=14)
plt.xlabel('Класс клиента (0 — Нет дефолта, 1 — Дефолт)', fontsize=11)
plt.ylabel('Количество клиентов', fontsize=11)
plt.tight_layout()
plt.show()

# Матрица корреляций числовых признаков
corr_matrix = df.corr(numeric_only=True)
plt.figure(figsize=(8, 6))
sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap="coolwarm", center=0)
plt.title("Матрица корреляций")
plt.show()

# Подготовка данных
# One-hot кодирование категориальных признаков (у Косты их нет, у нас есть)
df = pd.get_dummies(df, columns=['home_ownership', 'loan_purpose'], drop_first=True, dtype=int)

X = df.drop(columns=['default'])
y = df['default']
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=RANDOM_STATE, stratify=y
)

# Масштабирование признаков
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Для ускорения обучения SVM формируем подвыборку из Train (8 000 строк)
X_train_svm, _, y_train_svm, _ = train_test_split(
    X_train_scaled, y_train, train_size=8000, random_state=RANDOM_STATE, stratify=y_train
)

models = {
    "Logistic Regression": LogisticRegression(class_weight='balanced', max_iter=1000, random_state=RANDOM_STATE),
    "SVM (RBF Kernel)": CalibratedClassifierCV(SVC(kernel='rbf', class_weight='balanced', random_state=RANDOM_STATE), cv=3, ensemble=False),
    "Decision Tree": DecisionTreeClassifier(max_depth=6, class_weight='balanced', random_state=RANDOM_STATE),
    "Naive Bayes (GaussianNB)": GaussianNB(),
    "Random Forest": RandomForestClassifier(n_estimators=100, max_depth=10, class_weight='balanced', n_jobs=-1,
                                            random_state=RANDOM_STATE)
}

results = []
roc_data = {}
conf_matrices = {}

for name, model in models.items():
    if name == "SVM (RBF Kernel)":
        model.fit(X_train_svm, y_train_svm)
    else:
        model.fit(X_train_scaled, y_train)

    y_pred = model.predict(X_test_scaled)
    y_proba = model.predict_proba(X_test_scaled)[:, 1]

    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_proba)

    results.append({
        "Модель": name,
        "Precision": round(prec, 4),
        "Recall": round(rec, 4),
        "F1-score": round(f1, 4),
        "ROC-AUC": round(auc, 4)
    })

    fpr, tpr, _ = roc_curve(y_test, y_proba)
    roc_data[name] = (fpr, tpr, auc)
    conf_matrices[name] = confusion_matrix(y_test, y_pred)

# Вывод сводной таблицы результатов
results_df = pd.DataFrame(results).sort_values(by="F1-score", ascending=False)
print("\nСводная таблица метрик качества на тестовой выборке:")
print(results_df.to_string(index=False))

# Матрицы ошибок
fig, axes = plt.subplots(2, 3, figsize=(16, 10))
axes = axes.flatten()

for idx, (name, cm) in enumerate(conf_matrices.items()):
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False, ax=axes[idx],
                xticklabels=['Нет дефолта (0)', 'Дефолт (1)'],
                yticklabels=['Нет дефолта (0)', 'Дефолт (1)'])
    axes[idx].set_title(f'Матрица ошибок: {name}', fontsize=12)
    axes[idx].set_xlabel('Предсказанный класс')
    axes[idx].set_ylabel('Истинный класс')


# ПОСТРОЕНИЕ ROC-КРИВЫХ
plt.figure(figsize=(9, 7))
for name, (fpr, tpr, auc) in roc_data.items():
    plt.plot(fpr, tpr, lw=2, label=f'{name} (AUC = {auc:.4f})')

plt.plot([0, 1], [0, 1], color='navy', lw=1.5, linestyle='--', label='Случайный классификатор (AUC = 0.5000)')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate (Доля ложных срабатываний)', fontsize=12)
plt.ylabel('True Positive Rate / Recall (Полнота)', fontsize=12)
plt.title('Сравнение ROC-кривых классификаторов на тестовой выборке', fontsize=14)
plt.legend(loc='lower right', fontsize=10)
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()
