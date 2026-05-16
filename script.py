import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.decomposition import TruncatedSVD
from sklearn.pipeline import make_pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
from sklearn.preprocessing import Normalizer
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
from nltk.corpus import stopwords
from spacy import load

# %% Константы

N_CLUSTERS = 12
RANDOM_STATE = 543123

# %% Загрузка данных
#
# Загружаем файл с данными и присваиваем столбцам новые имена, чтобы
# в дальнейшем было удобнее с ними работать.

df = pd.read_csv('triathlon.csv',
                 sep=';', lineterminator='\r',
                 usecols=[0, 1])

df = df.rename(columns={'Формулировка': 'query_raw', 'Число запросов': 'freq'})

# %% Удаление пунктуации
#
# Операция производится с помощью регулярных выражений. Сперва пунктуационные
# знаки заменяются на пробелы, затем кратные пробелы заменяются одиночными.

df['query_no_punct'] = (df['query_raw']
                        .replace(r'(?u)[^\w\s]', ' ', regex=True)
                        .replace(r'\s+', ' ', regex=True)
                        .str.lower())

# %% Лемматизация
#
# Лемматизация приводит слова к начальной форме.

model_ru = load('ru_core_news_sm')
df['query_lem'] = pd.Series([n.lemma_ for n in query]
                            for query in model_ru.pipe(df['query_no_punct'].values))

# %% Удаление слов с малой смысловой нагрузкой
#
# Этот шаг позволяет получить более четкую кластеризацию. Попутно формы слова
# "триатлон" вручную заменяем на начальную форму, так как spaCy, по-видимому,
# не знает об этом слове.

stopwords_ru = stopwords.words('russian')


def filter_terms(terms):
    for term in terms:
        if 'триатлон' in term:
            yield 'триатлон'
        elif term not in stopwords_ru:
            yield term


df['query'] = df['query_lem'].apply(lambda terms:
                                    ' '.join(filter_terms(terms)))

# %% Векторизация поисковых запросов
#
# Каждому слову в поисковом запросе сопоставляется его вес, прямо
# пропорциональный частоте употребления слова в пределах одного запроса
# и одновременно обратно пропорциональный общности этого слова для
# всех запросов.

vectorizer = TfidfVectorizer(token_pattern=r'(?u)\b\w+\b',
                             sublinear_tf=True,
                             use_idf=True)
fm = vectorizer.fit_transform(df['query'])
features = vectorizer.get_feature_names_out()

# %% Оценка разреженности
#
# Получившаяся после векторизации матрица признаков является разреженной.
# Найдем соотношение количества ненулевых элементов к общему размеру матрицы,
# таким образом оценивая ее плотность.

density = fm.nnz / np.prod(fm.shape)

print(f'Плотность матрицы признаков: {density:.3f}', end='\n\n')

# %% Подготовка к кластеризации
#
# Для удобства зададим функцию, обучающую входную модель и выводящую
# центроиды кластеров, а также различные оценки качества модели.


def fit_and_evaluate(km, X, invert_cluster_centers=None):
    print('*' + '=' * 100 + '*', end='\n\n')
    km.fit(X)
    centers = km.cluster_centers_
    if invert_cluster_centers:
        centers = invert_cluster_centers(centers)
    for cluster_id in range(N_CLUSTERS):
        print('Центроид:',
              ' / '.join(features[centers[cluster_id]
                                       .argsort()[:-9:-1]]), end='\n\n')
    print('{:>29} {:>30} {:>30}'.format('Коэффициент силуэта',
                                        'Оценка Калинского-Харабаса',
                                        'Оценка Дэвиса-Болдина'),
          '{:>29.6f} {:>30.6f} {:>30.6f}'.format(silhouette_score(X, km.labels_),
                                                 calinski_harabasz_score(
                                                     X, km.labels_),
                                                 davies_bouldin_score(X, km.labels_)),
          sep='\n', end='\n\n')

# %% Кластеризация с исходной размерностью
#
# Сперва попробуем построить модель на исходных данных. Несмотря на плохие
# оценки, полученные центроиды несут полезную информацию и могут служить
# цели исследования.


km = KMeans(n_clusters=N_CLUSTERS, random_state=RANDOM_STATE)
X = fm.toarray()
fit_and_evaluate(km, X)

# %% Кластеризация с меньшей размерностью
#
# В этом случае оценки значительно лучше, однако центроиды кластеров намного
# менее информативны, чем при кластеризации с полной размерностью.

lsa = make_pipeline(TruncatedSVD(n_components=3), Normalizer(copy=False))
X_lsa = lsa.fit_transform(fm)

# explained_variance = lsa[0].explained_variance_ratio_.sum()
# print(f"Explained variance of the SVD step: {explained_variance * 100:.1f}%")

fit_and_evaluate(km, X_lsa, lsa[0].inverse_transform)

# %% Зрительное представление результатов
#
# Единственное преимущество маломерной модели -- возможность представить
# наблюдения в виде точек в пространстве признаков. Построим соответстующий
# график, окрашивая каждый кластер своим цветом.

plt.close('all')
plt.clf()

fig = plt.figure(1, figsize=(20, 20), dpi=5000)

colors = plt.cycler("color", plt.cm.tab20c(np.linspace(0, 1, N_CLUSTERS)))

ax = fig.add_subplot(projection='3d', azim=120)
for cluster_id, color in zip(range(N_CLUSTERS), colors):
    query_mask = km.labels_ == cluster_id
    center = km.cluster_centers_[cluster_id]
    ax.scatter(X_lsa[query_mask, 0],
               X_lsa[query_mask, 1],
               X_lsa[query_mask, 2], color=color['color'], marker='o')

fig.savefig('scatter.svg')
