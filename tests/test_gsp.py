import numpy as np
import gsp


def setup(n=120):
    c = gsp.random_stations(n, 1)
    W = gsp.knn_graph(c, 6)
    lam, U = gsp.gft_basis(gsp.laplacian(W))
    return c, W, lam, U


def test_laplacian_properties():
    c, W, lam, U = setup()
    L = gsp.laplacian(W)
    assert np.allclose(L, L.T)
    assert np.allclose(L.sum(axis=1), 0)
    assert lam.min() >= -1e-10
    assert np.allclose(U.T @ U, np.eye(len(lam)), atol=1e-8)


def test_gft_roundtrip():
    c, W, lam, U = setup()
    x = np.random.default_rng(0).standard_normal(len(c))
    assert np.allclose(gsp.igft(U, gsp.gft(U, x)), x)


def test_lowpass_keeps_bandlimited_signal():
    c, W, lam, U = setup()
    x = gsp.bandlimited(U, 10, 0)
    assert np.allclose(gsp.lowpass(U, x, 10), x)


def test_lowpass_reduces_noise():
    c, W, lam, U = setup()
    x = gsp.temperature_field(c, 0)
    y, _ = gsp.add_noise(x, 5, 0)
    assert gsp.nmse(gsp.lowpass(U, y, 15), x) < gsp.nmse(y, x)


def test_exact_recovery_from_samples():
    c, W, lam, U = setup()
    x = gsp.bandlimited(U, 10, 2)
    S = gsp.random_sample(len(c), 40, 0)
    assert gsp.nmse(gsp.ls_reconstruct(U, S, x[S], 10), x) < 1e-12


def test_nn_interpolation_exact_on_samples():
    c, W, lam, U = setup()
    x = gsp.temperature_field(c, 0)
    S = gsp.random_sample(len(c), 30, 0)
    assert np.allclose(gsp.nn_interpolate(c, S, x[S])[S], x[S])


def test_add_noise_snr():
    x = np.random.default_rng(0).standard_normal(200_000)
    y, _ = gsp.add_noise(x, 10, 0)
    snr = 10 * np.log10(np.mean(x ** 2) / np.mean((y - x) ** 2))
    assert abs(snr - 10) < 0.1
