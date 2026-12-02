import pandas as pd
import numpy as np
from scipy.sparse.linalg import svds
import matplotlib.pyplot as plt

file_path = 'ratings.csv'
df = pd.read_csv(file_path)
ratings_matrix = df.pivot(index='userId', columns='movieId', values='rating')
print('Poзмір df: ', df.shape)
print('Кількість NaN: ', ratings_matrix.isna().sum().sum())
print('Min and max: ', df['rating'].min(), 'і', df['rating'].max())

ratings_matrix = ratings_matrix.dropna(thresh=200, axis=0)
ratings_matrix = ratings_matrix.dropna(thresh=95, axis=1)
print('Poзмір ratings_matrix: ', ratings_matrix.shape)

ratings_matrix_filled = ratings_matrix.fillna(2.5)
R = ratings_matrix_filled.values
user_ratings_mean = np.mean(R, axis=1)
R_demeaned = R - user_ratings_mean.reshape(-1, 1)
print('Poзмір R_demeaned: ', R_demeaned.shape)

U, sigma, Vt = svds(R_demeaned, k=3)
print('Poзмір U: ', U.shape)
print('sigma: ', sigma)
print('Poзмір Vt: ', Vt.shape)
print('матриця V: ', Vt.T.shape)
print(U[:15])

n_users_plot = 15
U_sub = U[:n_users_plot]
fig = plt.figure(figsize=(10, 10))
ax = fig.add_subplot(projection='3d')
ax.scatter(U_sub[:, 0], U_sub[:, 1], U_sub[:, 2], s=50)
ax.set_title('Users')
plt.show()

V = Vt.T
fig2 = plt.figure(figsize=(10, 10))
ax2 = fig2.add_subplot(projection='3d')
ax2.scatter(V[:, 0], V[:, 1], V[:, 2], s=50)
ax2.set_title('Movies')
plt.show()