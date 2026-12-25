from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Инструменты scikit-learn для разбиения данных, построения модели и оценки качества
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Шаг 1. Загрузка данных из CSV-файла
# Получаем путь к файлу lab1-03.csv, который лежит в одной папке со скриптом
csv_path = Path(__file__).parent / 'lab1-03.csv'

# header=None - в исходном файле нет строки заголовков, данные начинаются с 1-й строки.
data = pd.read_csv(csv_path, header=None, names=['x', 'y'])

print("Первые 5 строк загруженных данных:")
print(data.head())
print(f"Всего наблюдений (точек): {len(data)}\n")

# Для моделей scikit-learn матрица признаков X должна быть двумерной - столбец-вектор,
# поэтому используем двойные квадратные скобки [['x']]. Целевой вектор y - одномерный.
X = data[['x']].values
y = data['y'].values

# Шаг 2. Визуализация исходных данных
# Используем диаграмму рассеяния, так как точки в файле не отсортированы по x.
# График позволяет визуально оценить характер зависимости 
plt.figure(figsize=(8, 5))
plt.scatter(X, y, color='steelblue', alpha=0.7, label='Экспериментальные данные')
plt.title('Исходные эмпирические данные (lab1-03.csv)')
plt.xlabel('x')
plt.ylabel('y')
plt.legend()
plt.grid(True)
plt.show()

# Шаг 3. Разбиение данных на обучающую и тестовую выборки
# Делим данные в пропорции 80% на обучение и 20% на проверку 
# Параметр random_state=42 фиксирует генератор случайных чисел, чтобы разбиение
# было воспроизводимым при каждом запуске программы.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Шаги 4 и 5. Выбор модели и обучение на обучающей выборке
# По диаграмме рассеяния видно, что зависимость нелинейная,
# поэтому обычная прямая не сможет точно описать данные.
# Применяем полиномиальную регрессию: PolynomialFeatures добавляет степени x^2, x^3 и т.д.,
# после чего к этим признакам применяется стандартная линейная регрессия (LinearRegression)

print("Подбор оптимальной степени полинома (проверка на тестовой выборке):")
best_degree = 1
best_r2 = -np.inf
best_model = None

# Проверяем модели от 1-й до 5-й степени, чтобы выбрать баланс между точностью и переобучением
for degree in [1, 2, 3, 4, 5]:
    # make_pipeline объединяет преобразование признаков и обучение линейной модели в один шаг
    # include_bias=False отключает лишний единичный столбец, так как свободный член
    # учитывается самой моделью LinearRegression (параметр intercept_).
    model = make_pipeline(
        PolynomialFeatures(degree=degree, include_bias=False),
        LinearRegression()
    )

    # Обучаем модель строго на обучающей выборке
    model.fit(X_train, y_train)

    # Делаем предсказания на отложенных тестовых данных
    y_pred_test = model.predict(X_test)
    r2 = r2_score(y_test, y_pred_test)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred_test))
    print(f"Степень {degree}: R^2 на тесте = {r2:.4f}, RMSE = {rmse:.2f}")

    # Усложняем модель только в том случае, если это даёт ощутимый прирост R^2 (> 0.01),
    # чтобы избежать переобучения на случайном шуме.
    if r2 > best_r2 + 0.01:
        best_r2 = r2
        best_degree = degree
        best_model = model


# Шаг 6. Оценка качества лучшей модели и вывод эмпирической формулы
y_pred = best_model.predict(X_test)

# Основные метрики качества регрессии:
# - R^2: доля дисперсии y, объяснённая моделью 
# - MAE: средняя абсолютная ошибка предсказания 
# - RMSE: корень из среднеквадратичной ошибки 
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print(f"\nВыбрана полиномиальная модель степени {best_degree}:")
print(f"R^2 (коэффициент детерминации): {r2:.4f}")
print(f"MAE (средняя абсолютная ошибка): {mae:.2f}")
print(f"RMSE (среднеквадратичная ошибка): {rmse:.2f}")

# Извлекаем обученные коэффициенты из шага LinearRegression внутри pipeline
lin_reg = best_model.named_steps['linearregression']
intercept = lin_reg.intercept_   # Свободный член (a_0)
coefs = lin_reg.coef_            # Коэффициенты при x, x^2, ..., x^n

# Формируем читаемую запись эмпирической формулы
terms = [f"{intercept:.2f}"]
for power, coef in enumerate(coefs, start=1):
    sign = "+" if coef >= 0 else "-"
    if power == 1:
        terms.append(f"{sign} {abs(coef):.2f}*x")
    else:
        terms.append(f"{sign} {abs(coef):.2f}*x^{power}")

print("\nИтоговая эмпирическая формула:")
print("y =", " ".join(terms))

# Шаг 7. Визуализация итоговой модели
# Создаём равномерную отсортированную сетку значений x,
# чтобы линия регрессии на графике построилась плавно, а не ломаной линией.
x_grid = np.linspace(X.min(), X.max(), 300).reshape(-1, 1)
y_grid = best_model.predict(x_grid)

plt.figure(figsize=(9, 5))
plt.scatter(X_train, y_train, color='steelblue', alpha=0.6, label='Обучающая выборка (80%)')
plt.scatter(X_test, y_test, color='orange', alpha=0.9, label='Тестовая выборка (20%)')
plt.plot(
    x_grid, y_grid, color='red', linewidth=2.5,
    label=f'Модель (полином {best_degree}-й степени)'
)
plt.title(f'Результат регрессионного анализа (R^2 = {r2:.3f})')
plt.xlabel('x')
plt.ylabel('y')
plt.legend()
plt.grid(True)
plt.show()