import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split

way = r'C:\Users\Savi\Desktop\Pivovarov_LR\LR_2\lab2\dataset\lab2-04.xlsx'   # так как вариант 4 - берем 4-й датасет

# загрузка даннных из csv файла
dataset = pd.read_excel(way)
x = dataset[[0, 1]].values

# визуализация загруженных данных
plt.figure(figsize = (8, 5))
plt.scatter(x[:, 0], x[:, 1], color = 'blue', alpha = 0.6)
plt.title('Диаграмма рассеяния исходных данных')
plt.xlabel('Признак 0')
plt.ylabel('Признак 1')
plt.grid(True)
plt.savefig('Диаграмма рассеяния исходных данных' + '.png', dpi = 300)
plt.show()

# на графике видно 4 кластера. на сайте scikit-learn с похожей задачей хорошо справились алгоритмы: KMeans и Ward. Выберем алгоритм Kmeans

# разбиение данных на обучающую и тестовую выборки 80% и 20%
x_train, x_test = train_test_split(x, test_size = 0.2, random_state = 42)

# выбираем мордель KMeans
model = KMeans(n_clusters = 4, random_state = 42, n_init = 'auto')

# обучаем модель
model.fit(x_train)

# проверка модели на тестовых данных
test_labels = model.predict(x_test)

# вытаскиваем координаты найденных центров
centers = model.cluster_centers_

# вычисляем число кластеров. число центров равняется числу кластеров, поэтому ...
count_cluster = len(model.cluster_centers_)
print(f'Число кластеров: {count_cluster}')  # 4

# визуализируем результат
plt.figure(figsize = (10, 5))
plt.scatter(x_train[:, 0], x_train[:, 1], c = model.labels_, cmap = 'viridis', alpha = 0.6, label = 'Обучающая выборка')
plt.scatter(x_test[:, 0], x_test[:, 1], c = test_labels, cmap = 'viridis', marker = '^', s = 60, edgecolor = 'black', label = 'Тестовая выборка')
plt.scatter(centers[:, 0], centers[:, 1], c = 'blue', s = 100, marker = 'o', label = 'Центры кластеров')

plt.title('Результат кластеризации (K = 4)')
plt.xlabel('Признак 0')
plt.ylabel('Признак 1')
plt.legend()
plt.grid(True)
plt.savefig('Результат кластеризации KMeans' + '.png', dpi=300)
plt.show()

# проверка оптимального значения числа кластеров
err_split = []

for k in range(1, 8):
    model_2 = KMeans(n_clusters = k, random_state = 42, n_init = 'auto')  # обучаем новую модель, каждый раз меняя число кластеров 1 - 7
    model_2.fit(x)
    err_split.append(model_2.inertia_)  # из каждой модели записываем ошибку разбиения

plt.figure(figsize = (10, 5))
plt.plot(range(1, 8), err_split, marker='o', color='blue')
plt.title('Ошибка разбиения')
plt.xlabel('Количество кластеров')
plt.ylabel('Сумма квадратов расстояний')
plt.grid(True)
plt.savefig('Ошибка разбиения' + '.png', dpi = 300)
plt.show()
