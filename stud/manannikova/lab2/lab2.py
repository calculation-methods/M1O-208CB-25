# %% [markdown]
# # Лабораторная работа 2. Задача кластеризации
# 
# **Студентка:** Мананникова А.Г.
# **Вариант:** 8 (файл `lab2-08.xlsx`)
# 
# **Цель:** научиться применять модели кластеризации библиотеки scikit-learn к набору экспериментальных данных.
# 
# **Дано:** excel-файл с точками (x, y).
# 
# **Результат:** число кластеров и обученная модель.
# %% [markdown]
# ## 1. Загрузка данных из Excel
# В таблице два столбца с координатами точек. Обозначим их x и y.
# %%
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score, silhouette_samples
from sklearn.preprocessing import StandardScaler

folder = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
data = pd.read_excel(folder / "lab2-08.xlsx")
data.columns = ["x", "y"]
X = data.to_numpy(dtype=float)
print("Количество точек:", len(X))
print(data.head().round(3))
# %% [markdown]
# ## 2. Диаграмма рассеяния
# Сохраним одинаковый масштаб осей, чтобы видеть форму групп и расстояния между ними.
# %%
fig, ax = plt.subplots(figsize=(8, 5))
ax.scatter(*X.T, s=12, color="#286583", alpha=0.65)
ax.set(xlabel="x", ylabel="y", aspect="equal")
ax.set_title("Расположение исходных точек", loc="left")
ax.set_axisbelow(True)
ax.grid(alpha=0.2)
plt.tight_layout()
plt.show()
# %% [markdown]
# ## 3. Оценка числа кластеров
# Отложим 25 % точек для проверки. На оставшихся данных сравним пробные гауссовы смеси с числом компонент от 1 до 10. Каждую компоненту будем считать отдельным кластером.
#
# Перед сравнением моделей приведём координаты к одному масштабу. Для каждого признака `StandardScaler` вычитает среднее и делит результат на стандартное отклонение. Оба значения вычисляем только по обучающим точкам. К тестовым точкам применяем те же параметры.
#
# Байесовский информационный критерий (BIC) учитывает, насколько хорошо модель описывает данные, и вводит штраф за дополнительные параметры. Выберем число компонент с минимальным BIC.
# %%
X_train, X_test = train_test_split(X, test_size=0.25, random_state=42)
print("Обучение:", len(X_train), "  Проверка:", len(X_test))
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

sizes = range(1, 11)
scores = []
for k in sizes:
    trial = GaussianMixture(n_components=k, n_init=5, random_state=42)
    trial.fit(X_train_scaled)
    scores.append(trial.bic(X_train_scaled))

best_k = sizes[np.argmin(scores)]
print(f"Число групп — {best_k}, минимум BIC — {min(scores):.2f}")
fig, ax = plt.subplots(figsize=(8, 3.5))
ax.plot(sizes, scores, "o-", color="#286583")
ax.scatter(best_k, min(scores), s=100, color="#d85425", zorder=3,
           label=f"Минимум при k = {best_k}")
ax.set(xticks=list(sizes), xlabel="Число компонент", ylabel="BIC")
ax.legend(frameon=False)
ax.grid(axis="y", alpha=0.25)
plt.tight_layout()
plt.show()
# %% [markdown]
# ## 4. Выбор модели кластеризации
# Выбираем GaussianMixture с семью компонентами. У каждой группы есть свой центр, разброс и направление вытянутости. Модель оценивает вероятность принадлежности точки к каждой группе и выбирает наиболее вероятную.
#
# Параметр n_init задаёт пять запусков с разными начальными значениями. Модель сохраняет лучшее решение по результатам обучения.
# %%
model = GaussianMixture(n_components=best_k, covariance_type="full",
                        n_init=5, random_state=42)
# %% [markdown]
# ## 5. Обучение модели
# Метод fit определяет параметры смеси по 750 обучающим точкам. Для удобства пронумеруем группы с единицы.
# %%
model.fit(X_train_scaled)
train_labels = model.predict(X_train_scaled)
groups = np.arange(1, best_k + 1)
# Возвращаем центры в исходные координаты для таблицы и графика.
centers = scaler.inverse_transform(model.means_)
summary = pd.DataFrame(centers, columns=["Центр x", "Центр y"], index=groups)
summary.index.name = "Группа"
summary["Точек"] = np.bincount(train_labels, minlength=best_k)
print(summary.round(2))
# %% [markdown]
# ## 6. Проверка качества на тестовых данных
# Для каждой точки сравним среднее расстояние до остальных точек своей группы со средним расстоянием до ближайшей другой группы. Силуэт близок к 1, если точка хорошо отделена от соседних групп. При значении около нуля расстояния сопоставимы. Отрицательный силуэт означает, что в среднем точка ближе к другой группе.
# %%
test_labels = model.predict(X_test_scaled)
print(f"Силуэт на обучающих данных: {silhouette_score(X_train_scaled, train_labels):.3f}")
print(f"Силуэт на тестовых данных:  {silhouette_score(X_test_scaled, test_labels):.3f}")
# %% [markdown]
# **Проверка каждого кластера**
#
# Сначала вычислим силуэт каждой точки среди всех точек её выборки. Затем найдём среднее по каждому кластеру и посчитаем, сколько тестовых точек получили отрицательный силуэт. Их можно встретить и в группе с положительным средним.
# %%
train_s = silhouette_samples(X_train_scaled, train_labels)
test_s = silhouette_samples(X_test_scaled, test_labels)
rows = []
for i in range(best_k):
    train_values = train_s[train_labels == i]
    test_values = test_s[test_labels == i]
    rows.append([i + 1, len(test_values), train_values.mean(),
                 test_values.mean(), (test_values < 0).sum()])

quality = pd.DataFrame(rows, columns=[
    "Кластер", "Точек в тесте", "Силуэт (обучение)", "Силуэт (тест)", "В тесте < 0"
])
print(quality.round(3).to_string(index=False))
print("Тестовых точек с отрицательным силуэтом:", (test_s < 0).sum())
# %% [markdown]
# Для первых пяти тестовых точек покажем вероятности принадлежности к группам. До округления вероятности в каждой строке в сумме дают единицу. Номер группы соответствует наибольшей вероятности.
# %%
prob = model.predict_proba(X_test_scaled[:5])
examples = pd.DataFrame(prob, columns=[f"P{i}" for i in groups], index=range(1, 6))
examples["Группа"] = test_labels[:5] + 1
print(examples.round(3).to_string())
# %% [markdown]
# ## 7. Визуализация результата
# Цвет фона показывает, какую группу модель выбрала бы для точки в этом месте. Кружками отмечены тестовые точки, цифрами — центры компонент, найденные при обучении.
# %%
from matplotlib.colors import ListedColormap

low, high = X.min(axis=0) - 0.5, X.max(axis=0) + 0.5
xx, yy = np.meshgrid(np.linspace(low[0], high[0], 350),
                     np.linspace(low[1], high[1], 350))
grid = np.c_[xx.ravel(), yy.ravel()]
regions = model.predict(scaler.transform(grid)).reshape(xx.shape)
palette = ListedColormap(plt.get_cmap("tab10").colors[:best_k])
fig, ax = plt.subplots(figsize=(10, 6))
ax.pcolormesh(xx, yy, regions, shading="nearest", cmap=palette,
              vmin=0, vmax=best_k-1, alpha=0.18)
ax.scatter(*X_test.T, c=test_labels, cmap=palette, vmin=0, vmax=best_k-1,
           s=32, edgecolors="white", linewidths=0.5)
ax.scatter(*X_test[test_s < 0].T, s=110, facecolors="none", edgecolors="#181421",
           linewidths=1.5, label="Силуэт ниже нуля")
ax.legend(loc="upper left", fontsize=9)
for i, (x, y) in enumerate(centers):
    ax.text(x, y, str(i+1), ha="center", va="center", weight="bold",
            bbox=dict(boxstyle="circle", facecolor="white", edgecolor=palette(i), lw=2))
ax.set(xlabel="x", ylabel="y", aspect="equal")
ax.set_title("Границы групп и 250 тестовых точек", loc="left")
plt.tight_layout()
plt.show()
# %% [markdown]
# ## Вывод
# Среди моделей с числом компонент от 1 до 10 минимальный BIC получен при семи компонентах. На 750 точках обучена гауссова смесь, которая распределяет новые точки по семи группам.
#
# Средний силуэт составил 0,638 на обучающей выборке и 0,592 на тестовой. На тестовых данных средний силуэт каждого из семи кластеров положителен. Лучше всего отделён кластер 3 (0,812), слабее всего — кластер 1 (0,498).
#
# У трёх из 250 тестовых точек силуэт отрицательный. Все три относятся к первому кластеру. В среднем они ближе к точкам соседней группы, поэтому их принадлежность к первому кластеру неоднозначна.
