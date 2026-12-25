from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# Шаг 1. Загружаем данные из Excel-файла
excel_path = Path(__file__).parent / 'lab2-03.xlsx' 
data = pd.read_excel(excel_path)
X = data.values  # берём координаты в виде массива
print(f"Загружено точек: {len(X)}")

# Шаг 2. Визуализируем исходные данные
plt.scatter(X[:, 0], X[:, 1], alpha=0.6)
plt.title('Исходные данные')
plt.xlabel('x1')
plt.ylabel('x2')
plt.grid(True)
plt.show()

# 3. Оцениваем число кластеров. Используется метод локтя: смотрим, где график резко сгибается
inertias = []
for k in range(2, 8):
    km = KMeans(n_clusters=k, random_state=42)
    km.fit(X)
    inertias.append(km.inertia_)

plt.plot(range(2, 8), inertias, marker='o')
plt.title('Метод локтя (выбор числа кластеров)')
plt.xlabel('Число кластеров (k)')
plt.ylabel('Инерция')
plt.grid(True)
plt.show()

# Шаг 4 и 5. Делим данные на обучение и тест и обучаем модель KMeans на 4 кластера
X_train, X_test = train_test_split(X, test_size=0.2, random_state=42)

model = KMeans(n_clusters=4, random_state=42)
model.fit(X_train)

# Шаг 6. Проверяем качество модели на тестовых данных
test_labels = model.predict(X_test)
score = silhouette_score(X_test, test_labels)

print(f"Качество модели (Silhouette Score на тесте): {score:.3f}")
print("Координаты центров кластеров:")
print(model.cluster_centers_)

# Шаг 7. Визуализируем результат кластеризации
plt.scatter(X_train[:, 0], X_train[:, 1], c=model.labels_, alpha=0.3, label='Обучение (train)')
plt.scatter(X_test[:, 0], X_test[:, 1], c=test_labels, edgecolors='black', label='Тест (test)')
plt.scatter(model.cluster_centers_[:, 0], model.cluster_centers_[:, 1],
            c='red', marker='X', s=200, label='Центры кластеров')

plt.title(f'Кластеризация KMeans (4 кластера, Silhouette = {score:.3f})')
plt.xlabel('x1')
plt.ylabel('x2')
plt.legend()
plt.grid(True)
plt.show()
