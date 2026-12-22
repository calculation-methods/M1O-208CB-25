# Лабораторная работа 2. Задача кластеризации
# Студентка: Мананникова А.Г., вариант 8


# Подключаем библиотеки 
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.cluster import KMeans

sns.set_theme(style="whitegrid")

# Шаг 1. Загрузка данных 
data = pd.read_excel("lab2-08.xlsx")
data.columns = ["x", "y"]

print("Количество точек:", len(data))
print(data.head())

X = data.values  # таблица чисел: 1000 строк, 2 столбца (x и y)

#  Шаг 2. Визуализация данных 
plt.figure(figsize=(8, 5))
plt.scatter(data["x"], data["y"], s=8)
plt.xlabel("x")
plt.ylabel("y")
plt.title("Исходные данные (вариант 8)")
plt.show()

#  Шаг 3. Разбиение на обучающую и тестовую выборки 
X_train, X_test = train_test_split(X, test_size=0.25, random_state=42)

print("Точек для обучения:", len(X_train))
print("Точек для проверки:", len(X_test))

#  Шаг 3. Оценка числа групп: метод локтя 
k_list = range(1, 11)
sums = []

for k in k_list:
    model = KMeans(n_clusters=k, random_state=42, n_init=10)
    model.fit(X_train)
    sums.append(model.inertia_)
    print(f"Групп: {k:2d}   сумма квадратов расстояний: {model.inertia_:.0f}")

plt.figure(figsize=(8, 5))
plt.plot(k_list, sums, marker="o")
plt.xlabel("Число групп")
plt.ylabel("Сумма квадратов расстояний")
plt.title("Метод локтя")
plt.show()

#  Шаг 4. Выбор модели кластеризации 
n_groups = 7  # число групп, найденное на шаге 3

model = KMeans(n_clusters=n_groups, random_state=42, n_init=10)

#  Шаг 5. Обучение модели на обучающих данных 
model.fit(X_train)

centers = pd.DataFrame(model.cluster_centers_, columns=["x", "y"])
print("Центры групп:")
print(centers.round(2))

groups_train = model.labels_  # номер группы (от 0 до 6) для каждой обучающей точки
print()
print("Сколько обучающих точек в каждой группе:")
for g in range(n_groups):
    print(f"Группа {g}: {(groups_train == g).sum()} шт.")

#  Шаг 6. Проверка качества на тестовых данных 
def average_distance(points, model):
    groups = model.predict(points)            # номер группы для каждой точки
    centers = model.cluster_centers_[groups]  # центр «своей» группы для каждой точки
    dx = points[:, 0] - centers[:, 0]
    dy = points[:, 1] - centers[:, 1]
    distance = np.sqrt(dx**2 + dy**2)         # теорема Пифагора
    return distance.mean()


groups_test = model.predict(X_test)

print(f"Среднее расстояние до центра, обучающие точки: {average_distance(X_train, model):.3f}")
print(f"Среднее расстояние до центра, тестовые точки:  {average_distance(X_test, model):.3f}")

#  Шаг 7. Визуализация результата 
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].scatter(X_train[:, 0], X_train[:, 1], c=groups_train, cmap="viridis", s=8)
axes[0].scatter(model.cluster_centers_[:, 0], model.cluster_centers_[:, 1],
                color="red", marker="X", s=200, label="Центры групп")
axes[0].set_title("Обучающие точки")
axes[0].set_xlabel("x")
axes[0].set_ylabel("y")
axes[0].legend()

axes[1].scatter(X_test[:, 0], X_test[:, 1], c=groups_test, cmap="viridis", s=15)
axes[1].scatter(model.cluster_centers_[:, 0], model.cluster_centers_[:, 1],
                color="red", marker="X", s=200, label="Центры групп")
axes[1].set_title("Тестовые точки")
axes[1].set_xlabel("x")
axes[1].set_ylabel("y")
axes[1].legend()

plt.show()
