import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix, diags


def random_stations(n, seed=0):
    rng = np.random.default_rng(seed)
    return rng.random((n, 2))


def knn_graph(coords, k=8, sigma=None):
    n = len(coords)
    tree = cKDTree(coords)
    dist, idx = tree.query(coords, k=k + 1)
    dist, idx = dist[:, 1:], idx[:, 1:]
    if sigma is None:
        sigma = np.mean(dist)
    w = np.exp(-(dist ** 2) / (2 * sigma ** 2))
    rows = np.repeat(np.arange(n), k)
    W = csr_matrix((w.ravel(), (rows, idx.ravel())), shape=(n, n))
    return W.maximum(W.T)


def laplacian(W, normalized=False):
    d = np.asarray(W.sum(axis=1)).ravel()
    if not normalized:
        return (diags(d) - W).toarray()
    dinv = diags(1 / np.sqrt(d))
    return (np.eye(len(d)) - dinv @ W @ dinv).toarray()


def gft_basis(L):
    lam, U = np.linalg.eigh(L)
    lam[0] = max(lam[0], 0.0)
    return lam, U


def degrees(W):
    return np.asarray(W.sum(axis=1)).ravel()
