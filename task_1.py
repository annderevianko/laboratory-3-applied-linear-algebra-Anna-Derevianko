import numpy as np



def find_svd(A):
    A = np.array(A, dtype=float)
    m, n = A.shape
    eig_values, eig_vectors = np.linalg.eigh(A.T @ A)
    eig_values = np.maximum(eig_values, 0.0)

    ds_order = np.argsort(eig_values)[::-1]
    eig_values = eig_values[ds_order]
    V = eig_vectors[:, ds_order]     # знайшли стовпчики V які є right singular vectors
    V_t = V.T

    sigmas_num = np.sqrt(eig_values)
    sigma_matrix = np.zeros((m, n))
    k = min(m, n)
    for i in range(k):
        sigma_matrix[i, i] = sigmas_num[i]

    U = np.zeros((m, m))
    for i in range(m):
        if (i < len(sigmas_num)) and (sigmas_num[i] > 0):
            u = (A @ V[:, i]) / sigmas_num[i]
            U[:, i] = u / np.linalg.norm(u)

    return U, sigma_matrix, V_t



A = np.array([
    [6, 3, 1],
    [2, 10, -5]])

U, sigma_matrix, V_t = find_svd(A)
A_check = U @ sigma_matrix @ V_t

print(f'Matrix A: \n{A}')
print(f'Matrix U*sigma*V_t: \n{A_check}')
print('Are thet the same:', np.allclose(A, A_check))