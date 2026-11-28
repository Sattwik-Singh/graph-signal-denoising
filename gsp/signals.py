import numpy as np


def temperature_field(coords, seed=0, n_bumps=4):
    rng = np.random.default_rng(seed)
    x, y = coords[:, 0], coords[:, 1]
    t = 3.0 * (x - 0.5) - 2.0 * (y - 0.5)
    t += 1.5 * np.sin(2 * np.pi * x) * np.cos(np.pi * y)
    for _ in range(n_bumps):
        c = rng.random(2)
        a = rng.uniform(-2, 2)
        s = rng.uniform(0.1, 0.2)
        t += a * np.exp(-((x - c[0]) ** 2 + (y - c[1]) ** 2) / (2 * s ** 2))
    return t - t.mean()


def bandlimited(U, K, seed=0):
    rng = np.random.default_rng(seed)
    c = rng.standard_normal(K)
    return U[:, :K] @ c


def add_noise(x, snr_db, seed=0):
    rng = np.random.default_rng(seed)
    p = np.mean(x ** 2)
    sigma = np.sqrt(p / 10 ** (snr_db / 10))
    return x + sigma * rng.standard_normal(x.shape), sigma
