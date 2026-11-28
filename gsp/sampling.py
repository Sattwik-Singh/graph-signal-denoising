import numpy as np
from scipy.spatial import cKDTree


def random_sample(n, m, seed=0):
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(n, m, replace=False))


def degree_sample(deg, m):
    return np.sort(np.argsort(-deg, kind="stable")[:m])


def ls_reconstruct(U, S, y_S, K):
    Us = U[S, :K]
    c, *_ = np.linalg.lstsq(Us, y_S, rcond=None)
    return U[:, :K] @ c


def nn_interpolate(coords, S, y_S):
    tree = cKDTree(coords[S])
    _, j = tree.query(coords, k=1)
    return y_S[j]


def condition(U, S, K):
    return np.linalg.cond(U[S, :K])
