import numpy as np


def nmse(x_hat, x):
    return float(np.sum((x_hat - x) ** 2) / np.sum(x ** 2))


def nmse_db(x_hat, x):
    return 10 * np.log10(nmse(x_hat, x))


def energy_fraction(U, x, K):
    xh = U.T @ x
    return float(np.sum(xh[:K] ** 2) / np.sum(xh ** 2))
