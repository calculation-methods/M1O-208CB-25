# Лабораторная работа 1. Регрессионный анализ
# Студент: Смирнов Влад Андреевич, вариант 6
# Тот же код, что и в отчёте lab1.ipynb, одним файлом.

# ===== Подключаем библиотеки =====
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error

sns.set_theme(style="whitegrid")

# ===== Шаг 1. Загрузка данных =====
data = pd.read_csv("lab1-06.csv", header=None, names=["x", "y"])

print("Количество точек:", len(data))
print(data.head())

x = data["x"].values
y = data["y"].values

# ===== Шаг 2. Визуализация данных =====
plt.figure(figsize=(8, 5))
plt.scatter(x, y, s=15)
plt.xlabel("x")
plt.ylabel("y")
plt.title("Исходные данные (вариант 6)")
plt.show()

# ===== Шаг 3. Разбиение на обучающую и тестовую выборки =====
x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.25, random_state=42
)

print("Точек для обучения:", len(x_train))
print("Точек для проверки:", len(x_test))

# ===== Шаг 4. Выбор модели регрессии =====
# Для каждой формулы создаём "сборщик столбцов": degree=1 даёт x,
# degree=2 даёт x и x^2, degree=3 даёт x, x^2 и x^3
poly_line = PolynomialFeatures(degree=1, include_bias=False)
poly_parab = PolynomialFeatures(degree=2, include_bias=False)
poly_cub = PolynomialFeatures(degree=3, include_bias=False)

# reshape(-1, 1) превращает набор чисел в один столбец (так требует sklearn)
# Прямая: столбец x
X_train_line = poly_line.fit_transform(x_train.reshape(-1, 1))
X_test_line = poly_line.transform(x_test.reshape(-1, 1))

# Парабола: столбцы x и x^2
X_train_parab = poly_parab.fit_transform(x_train.reshape(-1, 1))
X_test_parab = poly_parab.transform(x_test.reshape(-1, 1))

# Кубическая кривая: столбцы x, x^2 и x^3
X_train_cub = poly_cub.fit_transform(x_train.reshape(-1, 1))
X_test_cub = poly_cub.transform(x_test.reshape(-1, 1))

# ===== Шаг 5. Обучение моделей =====
model_line = LinearRegression()
model_line.fit(X_train_line, y_train)

model_parab = LinearRegression()
model_parab.fit(X_train_parab, y_train)

model_cub = LinearRegression()
model_cub.fit(X_train_cub, y_train)

# ===== Шаг 6. Проверка качества на тестовых данных =====
pred_line = model_line.predict(X_test_line)
pred_parab = model_parab.predict(X_test_parab)
pred_cub = model_cub.predict(X_test_cub)

results = pd.DataFrame({
    "Формула": ["Прямая", "Парабола", "Кубическая кривая"],
    "R2": [r2_score(y_test, pred_line),
           r2_score(y_test, pred_parab),
           r2_score(y_test, pred_cub)],
    "Средняя ошибка": [mean_absolute_error(y_test, pred_line),
                       mean_absolute_error(y_test, pred_parab),
                       mean_absolute_error(y_test, pred_cub)],
})

print(results.round(3))

# ===== Эмпирическая формула (лучшая модель) =====
b0 = model_cub.intercept_
b1, b2, b3 = model_cub.coef_

print("Эмпирическая формула:")
print(f"y = {b0:.3f} {b1:+.3f}*x {b2:+.3f}*x^2 {b3:+.3f}*x^3")

# ===== Шаг 7. Визуализация результата: три формулы =====
x_plot = np.linspace(x.min(), x.max(), 200)

x_plot_col = x_plot.reshape(-1, 1)
y_plot_line = model_line.predict(poly_line.transform(x_plot_col))
y_plot_parab = model_parab.predict(poly_parab.transform(x_plot_col))
y_plot_cub = model_cub.predict(poly_cub.transform(x_plot_col))

plt.figure(figsize=(8, 5))
plt.scatter(x, y, s=15, color="gray", label="Точки")
plt.plot(x_plot, y_plot_line, label="Прямая")
plt.plot(x_plot, y_plot_parab, label="Парабола")
plt.plot(x_plot, y_plot_cub, label="Кубическая кривая")
plt.xlabel("x")
plt.ylabel("y")
plt.title("Сравнение трёх формул")
plt.legend()
plt.show()

# ===== Шаг 7. Визуализация результата: лучшая формула =====
plt.figure(figsize=(8, 5))
plt.scatter(x_train, y_train, s=15, label="Обучающие точки")
plt.scatter(x_test, y_test, s=25, color="orange", label="Тестовые точки")
plt.plot(x_plot, y_plot_cub, color="red", linewidth=2, label="Кубическая кривая")
plt.xlabel("x")
plt.ylabel("y")
plt.title("Лучшая формула: кубическая кривая")
plt.legend()
plt.show()
