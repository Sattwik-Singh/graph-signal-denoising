import numpy as np


def gft(U, x):
    return U.T @ x


def igft(U, xh):
    return U @ xh


def lowpass(U, x, K):
    Uk = U[:, :K]
    return Uk @ (Uk.T @ x)


def lowpass_sweep(U, y, x_true, Ks):
    from .metrics import nmse
    return np.array([nmse(lowpass(U, y, K), x_true) for K in Ks])
