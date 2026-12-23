import csv
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import make_pipeline
from sklearn.metrics import mean_squared_error, r2_score

way = r'C:\Users\Savi\Desktop\Pivovarov_LR\LR_1\lab1\dataset\lab1-04.csv'   # так как вариант 4 - берем 4-й датасет

# загрузка даннных из csv файла
def read_csv(fname):
    x = []
    y = []
    init = False
    with open(fname, newline = '') as csvfile:
        datareader = csv.reader(csvfile)
        for row in datareader:
            if (len(row)>=2):
                if init:
                    x.append(float(row[0]))
                    y.append(float(row[1]))
                else:
                    init=True
    return np.array(x).reshape(-1, 1), np.array(y)

x, y = read_csv(way)

# визуализация загруженных данных
plt.figure(figsize = (10, 5))
plt.scatter(x, y, color = 'blue', alpha = 0.5, label = 'Исходные данные')
plt.title('Диаграмма рассеяния исходных данных')
plt.xlabel('X')
plt.ylabel('Y')
plt.legend()
plt.grid(True)
plt.savefig('Диаграмма рассеяния исходных данных' + '.png', dpi = 300)
plt.show()

# разбиение данных на обучающую и тестовую выборки 80% и 20%
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size = 0.2, random_state = 42)

# выбор модели регрессии (случайный лес)
model = RandomForestRegressor(n_estimators = 100, max_depth = 4, random_state = 42)

# обучение модели
model.fit(x_train, y_train)

# проверка качества полученной модели на тестовых данных
y_pred = model.predict(x_test)  # записываем предсказанные значения y
mse = mean_squared_error(y_test, y_pred)    # считаем СКО (среднеквадратичную ошибку)
r2 = r2_score(y_test, y_pred)   # считаем коэф. детерминации

print(f'Среднеквадратичная ошибка (MSE): {mse:.2f}')    # 297855.26
print(f'Коэффициент детерминации (R^2): {r2:.4f}')      # 0.9507    (значение варьируется от 0 до 1). Значение близко к 1, след. хорошо подобрана модель.

# визуализируем результат
plt.figure(figsize = (10, 5))
plt.scatter(x_train, y_train, color = 'blue', alpha = 0.5, label = 'Обучающая выборка')
plt.scatter(x_test, y_test, color = 'green', alpha = 0.8, label = 'Тестовая выборка')

# строим гладкую кривую модели
x_line = np.linspace(x.min(), x.max(), 200).reshape(-1, 1)
y_line = model.predict(x_line)
plt.plot(x_line, y_line, color = 'red', linewidth = 2.5, label = 'Регрессия случайный лес')

plt.title('Результат регрессии')
plt.xlabel('X')
plt.ylabel('Y')
plt.legend()
plt.grid(True)
plt.savefig('Результат регрессии случайный лес' + '.png', dpi = 300)
plt.show()

# модель регрессии случайный лес без проблем справилась с данным датасетом, но результатом работы является эмпирическая формула. В случае со случайным лесом это будет 
# не формула, а набор правил такого вида:
# y =  -161.94,  при x <= 5.02 и x <= 3.59 и x <= 2.72 и x <= 1.30
# y =   589.16,  при x <= 5.02 и x <= 3.59 и x <= 2.72 и x > 1.30

# Поэтому предлагаю использовать кусочный полином для решения.

# выбраем модель регрессии кусочно-квадратичная модель
model_left = make_pipeline(PolynomialFeatures(2), LinearRegression())   # для левой части датасета
model_right = make_pipeline(PolynomialFeatures(2), LinearRegression())  # для правой части датасета

# разделяем данные на два списка
train_left = (x_train <= 5.0).ravel()   # ravel() позволяет обратно перевести набор данных в список
train_right = (x_train > 5.0).ravel()

# обучение модели на двух участках (до и после разрыва по линии x = 5.0)
model_left.fit(x_train[train_left], y_train[train_left])
model_right.fit(x_train[train_right], y_train[train_right])

# проверяем качество полученной модели на тестовых данных
y_pred = np.zeros_like(y_test)
test_left = (x_test <= 5.0).ravel()
test_right = (x_test > 5.0).ravel()

y_pred[test_left] = model_left.predict(x_test[test_left])
y_pred[test_right] = model_right.predict(x_test[test_right])

mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f'Среднеквадратичная ошибка (MSE): {mse:.2f}')    # 322045.98
print(f'Коэффициент детерминации (R^2): {r2:.4f}\n')    # 0.9467

# Извлечение коэффициентов для вывода эмпирической формулы
for part, m in [('при x <= 5.0', model_left), ('при x > 5.0', model_right)]:
    lin_reg = m.named_steps['linearregression']
    c0 = lin_reg.intercept_
    c1, c2 = lin_reg.coef_[1], lin_reg.coef_[2]
    print(f'Эмпирическая формула ({part}): y = {c2:.2f}*x^2 + ({c1:.2f})*x + ({c0:.2f})')   # y = 384.38*x^2 + (-299.87)*x + (-388.15)
                                                                                            # y = -26.01*x^2 + (701.46)*x + (-4932.98)
plt.figure(figsize=(10, 5))
plt.scatter(x_train, y_train, color = 'blue', alpha = 0.5, label = 'Обучающая выборка')
plt.scatter(x_test, y_test, color = 'green', label = 'Тестовая выборка')

x1 = np.linspace(x.min(), 5, 100).reshape(-1, 1)
x2 = np.linspace(5.01, x.max(), 100).reshape(-1, 1)

plt.plot(x1, model_left.predict(x1), color='red', label='Модель (x <= 5)')
plt.plot(x2, model_right.predict(x2), color='orange', label='Модель (x > 5)')
plt.legend()
plt.grid(True)
plt.savefig('Результат регрессии кусочный полином' + '.png', dpi = 300)
plt.show()