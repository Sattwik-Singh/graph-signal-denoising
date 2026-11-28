"""
Graph signal denoising and sampling on a SYNTHETIC sensor graph.

No real weather-station data was downloaded in this run (time limit), so every
number here comes from synthetic random 2D "sensor" positions. Any CV bullet
built from it must say "synthetic sensor graph", not "weather stations".

Pipeline per seed (10 seeds):
  1. N random points in the unit square; symmetric k-NN graph (k = 8) with
     Gaussian edge weights.
  2. Combinatorial Laplacian L = D - W; its eigenvectors U play the role of a
     Fourier basis (graph Fourier transform, GFT).
  3. Smooth ground-truth signal: a sum of random Gaussian bumps (not exactly
     band-limited, so the test is not rigged for the GFT method).
  4. Denoising: observe f + noise, keep the K lowest-frequency GFT coefficients.
  5. Sampling: observe m nodes (uniform random or degree-proportional), then
     reconstruct either
       (a) band-limited least squares: fit K GFT coefficients to the samples, or
       (b) nearest-neighbour interpolation in the plane (value of nearest sample).
     Error is NMSE = ||x_hat - x||^2 / ||x||^2 over all nodes.

Only NumPy is used. Fixed seeds. Run: python3 graph_signal.py
"""
import numpy as np

N = 300          # nodes
KNN = 8          # neighbours per node
K_BAND = 20      # retained graph frequencies
M_SAMPLES = 40   # sampled nodes
NOISE_SD = 0.2   # observation noise for the denoising experiment
SEEDS = range(10)


def build_graph(pos):
    d2 = np.sum((pos[:, None, :] - pos[None, :, :]) ** 2, axis=2)
    np.fill_diagonal(d2, np.inf)
    nn = np.argsort(d2, axis=1)[:, :KNN]
    sigma2 = np.median(np.sqrt(d2[np.arange(N)[:, None], nn])) ** 2
    W = np.zeros((N, N))
    rows = np.repeat(np.arange(N), KNN)
    W[rows, nn.ravel()] = np.exp(-d2[rows, nn.ravel()] / (2 * sigma2))
    W = np.maximum(W, W.T)                    # symmetrise
    L = np.diag(W.sum(axis=1)) - W
    return W, L


def smooth_signal(pos, rng, n_bumps=5):
    f = np.zeros(N)
    for _ in range(n_bumps):
        c = rng.uniform(0, 1, size=2)
        amp = rng.uniform(-1, 1)
        width = rng.uniform(0.15, 0.35)
        f += amp * np.exp(-np.sum((pos - c) ** 2, axis=1) / (2 * width ** 2))
    return f


def nmse(xhat, x):
    return float(np.sum((xhat - x) ** 2) / np.sum(x ** 2))


def bandlimited_fit(U, idx, y, K, mu=1e-6):
    """Least-squares fit of K graph-Fourier coefficients to the samples at idx."""
    A = U[idx, :K]
    c = np.linalg.solve(A.T @ A + mu * np.eye(K), A.T @ y)
    return U[:, :K] @ c


def nearest_neighbour(pos, idx, y):
    d2 = np.sum((pos[:, None, :] - pos[idx][None, :, :]) ** 2, axis=2)
    return y[np.argmin(d2, axis=1)]


def run_seed(seed, K_SAMPLE=K_BAND):
    rng = np.random.default_rng(seed)
    pos = rng.uniform(0, 1, size=(N, 2))
    W, L = build_graph(pos)
    lam, U = np.linalg.eigh(L)
    f = smooth_signal(pos, rng)

    # 1. Denoising by graph low-pass filtering
    y = f + NOISE_SD * rng.standard_normal(N)
    f_lp = U[:, :K_BAND] @ (U[:, :K_BAND].T @ y)
    den = (nmse(y, f), nmse(f_lp, f))

    # 2. Sampling and reconstruction (noise-free samples)
    deg = W.sum(axis=1)
    p_deg = deg / deg.sum()
    idx_rand = rng.choice(N, size=M_SAMPLES, replace=False)
    idx_deg = rng.choice(N, size=M_SAMPLES, replace=False, p=p_deg)
    out = {}
    for name, idx in (("random", idx_rand), ("degree", idx_deg)):
        out[f"{name}_gft"] = nmse(bandlimited_fit(U, idx, f[idx], K_SAMPLE), f)
        out[f"{name}_nn"] = nmse(nearest_neighbour(pos, idx, f[idx]), f)
    return den, out


if __name__ == "__main__":
    print(f"SYNTHETIC sensor graph (not real weather data). N={N}, k={KNN}, K={K_BAND}, "
          f"m={M_SAMPLES}, noise sd={NOISE_SD}, seeds={len(SEEDS)}")
    dn, lp, rows = [], [], []
    for s in SEEDS:
        den, out = run_seed(s)
        dn.append(den)
        rows.append(out)
    dn = np.array(dn)
    print(f"Denoising NMSE: noisy input {dn[:,0].mean():.4f} +- {dn[:,0].std():.4f}  "
          f"graph low-pass {dn[:,1].mean():.4f} +- {dn[:,1].std():.4f}")
    for key in ("random_gft", "random_nn", "degree_gft", "degree_nn"):
        v = np.array([r[key] for r in rows])
        print(f"Sampling NMSE {key:11s}: {v.mean():.4f} +- {v.std():.4f}")
    print("Sampling sweep over the number of graph frequencies K used in the fit (same seeds):")
    for Ks in (5, 10, 20):
        rs = [run_seed(s, Ks)[1] for s in SEEDS]
        for name in ("random", "degree"):
            v = np.array([r[f"{name}_gft"] for r in rs])
            print(f"  K={Ks:2d} {name:6s} GFT fit NMSE: median {np.median(v):.4f}, mean {v.mean():.4f}, max {v.max():.2f}")
    wins = sum(r["random_gft"] < r["random_nn"] for r in rows)
    print(f"GFT fit beats nearest neighbour (random sampling) in {wins}/{len(rows)} seeds")
    wins_d = sum(r["degree_gft"] < r["degree_nn"] for r in rows)
    print(f"GFT fit beats nearest neighbour (degree sampling) in {wins_d}/{len(rows)} seeds")
    diff = np.array([r["random_nn"] / r["random_gft"] for r in rows])
    print(f"Ratio NN/GFT NMSE (random sampling): median {np.median(diff):.2f}, min {diff.min():.2f}, max {diff.max():.2f}")
