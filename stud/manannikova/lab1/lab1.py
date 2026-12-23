# %% [markdown]
# # Лабораторная работа 1. Регрессионный анализ
#
# **Студентка:** Мананникова А.Г.
# **Вариант:** 8 (файл `lab1-08.csv`)
#
# **Цель:** научиться применять модели линейной регрессии библиотеки scikit-learn к набору экспериментальных данных.
#
# **Дано:** csv-файл с точками (x, y).
#
# **Результат:** эмпирическая формула, позволяющая по значению x прогнозировать значение y.

# %% [markdown]
# ## 1. Загрузка исходных данных
#
# В файле `lab1-08.csv` содержится 200 пар (x, y). По значению x модель прогнозирует y.

# %%
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import mean_absolute_error, r2_score

folder = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
x, y = np.loadtxt(folder / "lab1-08.csv", delimiter=",").T
print(f"Число наблюдений — {len(x)}, диапазон x от {x.min():g} до {x.max():g}")

# %% [markdown]
# ## 2. Визуализация исходных данных
#
# На диаграмме рассеяния каждая точка соответствует одной паре (x, y).

# %%
def style_axes(ax):
    ax.set_facecolor("#f6f5fa")
    ax.spines[["top", "right", "left", "bottom"]].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="white", linewidth=1.5)
    ax.tick_params(length=0, pad=6, colors="#48445d")

fig, ax = plt.subplots(figsize=(8, 3.6))
style_axes(ax)
plt.scatter(x, y, s=25, facecolors="none", edgecolors="#584495")
plt.xlabel("x")
plt.ylabel("y")
ax.set_title("Наблюдения варианта 8", loc="left", weight="bold", pad=12)
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 3. Разбиение данных на обучающую и тестовую выборки
#
# Для обучения используем 75 % наблюдений, для проверки оставляем 25 %. Параметр `random_state=42` позволяет воспроизвести разбиение.

# %%
X = x.reshape(-1, 1)  # Одна строка на наблюдение, один исходный признак
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)
print(f"Обучение — {len(y_train)}, проверка — {len(y_test)}")

# %% [markdown]
# ## 4. Выбор модели регрессии
#
# При малых x значения y быстро снижаются, затем снижение замедляется. Чтобы описать изменение наклона, выберем квадратичную модель.
#
# **Почему для параболы подходит `LinearRegression`?**
#
# В формуле ŷ = ax² + bx + c в квадрат возводится x. Коэффициенты a, b и c входят в формулу в первой степени и не перемножаются между собой. Поэтому зависимость квадратична по x и линейна по коэффициентам.
#
# Например, при x = 3 преобразование `PolynomialFeatures(degree=2, include_bias=False)` даёт два признака — 3 и 9. Для этой точки формула принимает вид ŷ = 9a + 3b + c. По всем обучающим точкам `LinearRegression` подбирает общие коэффициенты a, b и c так, чтобы сумма квадратов ошибок была минимальной.
#
# Свободный член c модель оценивает сама, поэтому столбец единиц исключён (`include_bias=False`). Благодаря `make_pipeline` одно и то же преобразование применяется при обучении и при прогнозировании.

# %%
model = make_pipeline(
    PolynomialFeatures(degree=2, include_bias=False),
    LinearRegression()
)

# %% [markdown]
# ## 5. Обучение модели и получение эмпирической формулы
#
# Обучаем модель только на обучающей выборке. Признаки идут в порядке x, x², поэтому первый коэффициент соответствует b, второй — a.

# %%
model.fit(X_train, y_train)
b, a = model[-1].coef_  # Сначала x, затем x²
c = model[-1].intercept_
print(f"ŷ = {a:.5f}x² {b:+.5f}x {c:+.5f}")
print(f"Минимум параболы при x = {-b / (2*a):.2f}")

# %% [markdown]
# ## 6. Оценка качества модели на тестовой выборке
#
# R² показывает, какую долю разброса y объясняет модель. MAE — среднее абсолютное отклонение прогноза от фактического значения в единицах y. Для расчёта используем полную точность коэффициентов.

# %%
pred = model.predict(X_test)
print(f"R² = {r2_score(y_test, pred):.4f}")
print(f"MAE = {mean_absolute_error(y_test, pred):.4f}")

# %% [markdown]
# ## 7. Визуализация результатов
#
# Отклонение фактического значения от прогнозируемого вычисляется по формуле y − ŷ. Точка выше нулевой линии на правом графике означает, что модель занизила прогноз.

# %%
grid = np.linspace(x.min(), x.max(), 300).reshape(-1, 1)
fig, (fit, errors) = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
for ax in (fit, errors):
    style_axes(ax)
    ax.set_xlabel("x")

fit.scatter(X_train[:, 0], y_train, s=20, color="#aaa0ce", label="Обучение")
fit.scatter(X_test[:, 0], y_test, s=30, marker="D", facecolors="none",
            edgecolors="#00786e", label="Проверка")
fit.plot(grid[:, 0], model.predict(grid), color="#412979", lw=2, label="Парабола")
fit.set_title("Модель и наблюдения", loc="left", weight="bold", pad=12)
fit.set_ylabel("y")
fit.legend(frameon=False)

residuals = y_test - pred
errors.axhline(0, color="#48445d", lw=1)
for mask, color, label in [(residuals >= 0, "#00786e", "Прогноз занижен"),
                           (residuals < 0, "#bb502c", "Прогноз завышен")]:
    xs = X_test[mask, 0]
    errors.vlines(xs, 0, residuals[mask], color=color, alpha=0.55)
    errors.scatter(xs, residuals[mask], s=21, color=color, label=label)
errors.set_title("Отклонения на тестовой выборке", loc="left", weight="bold", pad=12)
errors.set_ylabel("y − ŷ")
errors.legend(frameon=False, loc="upper right", fontsize=9)
errors.set_ylim(-5, 9)
plt.show()

# %% [markdown]
# ## Вывод
# $$\hat{y} = 0{,}34482x^2 - 3{,}85865x + 6{,}62858$$
#
# На 50 тестовых точках R² ≈ 0,937, а средняя абсолютная ошибка составляет 1,783 единицы y.
#
# Парабола описывает общее снижение y, но после минимума при x ≈ 5,60 начинает расти. При x > 7 отклонения для всех четырёх тестовых точек отрицательны, то есть модель завышает прогнозируемые значения. Поэтому у правой границы диапазона формулу стоит применять с осторожностью.
