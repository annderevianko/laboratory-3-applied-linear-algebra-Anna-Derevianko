import pandas as pd
import numpy as np
from scipy.sparse.linalg import svds
import matplotlib.pyplot as plt

file_path = 'ratings.csv'
df = pd.read_csv(file_path)
ratings_matrix2 = df.pivot(index='userId', columns='movieId', values='rating')
movies_df = pd.read_csv('movies.csv')

ratings_matrix2 = ratings_matrix2.dropna(thresh=20, axis=0)
ratings_matrix2 = ratings_matrix2.dropna(thresh=30, axis=1)
print('Poзмір ratings_matrix: ', ratings_matrix2.shape)
print('Кількість NaN: ', ratings_matrix2.isna().sum().sum())

ratings_matrix_filled = ratings_matrix2.fillna(2.5)
R = ratings_matrix_filled.values
user_ratings_mean = np.mean(R, axis=1)
R_demeaned = R - user_ratings_mean.reshape(-1, 1)
print('Poзмір R_demeaned: ', R_demeaned.shape)

known_review = ratings_matrix2.notna().values
actual_ratings = ratings_matrix2.values[known_review]
for k in [2, 5, 8, 10, 25, 77, 100]:
    U, sigma, Vt = svds(R_demeaned, k=k)
    sigma_diag = np.diag(sigma) #для множення перетворюємо сігма на діагональну матрицю
    all_user_predicted_ratings = np.dot(np.dot(U, sigma_diag), Vt) + user_ratings_mean.reshape(-1, 1)
    preds_df = pd.DataFrame(
        all_user_predicted_ratings,
        columns=ratings_matrix2.columns, index=ratings_matrix2.index)
    predicted_known = preds_df.values[known_review]
    avg_diff = np.mean(np.abs(actual_ratings - predicted_known))
    print(f'Cередня різниця при k={k}: {avg_diff}')

# візьмкмо k=25
k = 25
U, sigma, Vt = svds(R_demeaned, k=k)
sigma_diag = np.diag(sigma)  # для множення перетворюємо сігма на діагональну матрицю
all_user_predicted_ratings = np.dot(np.dot(U, sigma_diag), Vt) + user_ratings_mean.reshape(-1, 1)
preds_df = pd.DataFrame(
    all_user_predicted_ratings,
    columns=ratings_matrix2.columns, index=ratings_matrix2.index)
only_predictions_df = preds_df.copy()
only_predictions_df [ratings_matrix2.notna()] = np.nan
print(preds_df.iloc[:5, :6]) #до видалення наявних відгуків
print(only_predictions_df.iloc[:5, :6]) #після видалення наявних відгуків


def recommend(user_id, only_predictions_df, movies_table, top_f=10):
    user_preds = only_predictions_df.loc[user_id].dropna()
    top_movie_ids = user_preds.sort_values(ascending=False).head(top_f).index

    recs = (movies_table.set_index('movieId')
        .loc[top_movie_ids, ['title', 'genres']]
        .reset_index(drop=True)
    )
    return recs

# id = 1
print('для юзера з id = 1')
print(recommend(1, only_predictions_df, movies_df, top_f=10))

# id = 3
print('для юзера з id = 3')
print(recommend(3, only_predictions_df, movies_df, top_f=10))

# id = 5
print('для юзера з id = 5')
print(recommend(5, only_predictions_df, movies_df, top_f=10))

# id = 12
print('для юзера з id = 12')
print(recommend(12, only_predictions_df, movies_df, top_f=10))

# id = 10
print('для юзера з id = 10')
print(recommend(10, only_predictions_df, movies_df, top_f=10))

# id = 45
print('для юзера з id = 45')
print(recommend(45, only_predictions_df, movies_df, top_f=10))