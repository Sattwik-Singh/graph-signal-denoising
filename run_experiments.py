import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import gsp

N, KNN, SEED = 300, 8, 0
SNRS = [0, 5, 10, 20]
MS = [20, 30, 40, 60, 80, 100, 150, 200]
BL_K = 20
SAMPLE_SNR = 20
TRIALS = 30


def setup():
    coords = gsp.random_stations(N, SEED)
    W = gsp.knn_graph(coords, KNN)
    lam, U = gsp.gft_basis(gsp.laplacian(W))
    return coords, W, lam, U


def edges(W):
    Wc = W.tocoo()
    m = Wc.row < Wc.col
    return Wc.row[m], Wc.col[m]


def plot_graph(ax, coords, W, values=None, S=None, cmap="coolwarm", title=""):
    r, c = edges(W)
    for i, j in zip(r, c):
        ax.plot(coords[[i, j], 0], coords[[i, j], 1], color="0.85", lw=0.4, zorder=0)
    if values is None:
        ax.scatter(coords[:, 0], coords[:, 1], s=8, c="0.4", zorder=1)
    else:
        v = np.max(np.abs(values))
        sc = ax.scatter(coords[:, 0], coords[:, 1], s=14, c=values, cmap=cmap, vmin=-v, vmax=v, zorder=1)
        plt.colorbar(sc, ax=ax, fraction=0.046)
    if S is not None:
        ax.scatter(coords[S, 0], coords[S, 1], s=40, facecolors="none", edgecolors="k", lw=0.9, zorder=2)
    ax.set_title(title, fontsize=10)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])


def exp_spectrum(out, coords, W, lam, U, x):
    fig, axes = plt.subplots(2, 3, figsize=(12, 7.5))
    for ax, k in zip(axes.ravel(), [1, 2, 5, 20, 100, 299]):
        plot_graph(ax, coords, W, U[:, k], title=f"eigenvector u{k}  (λ={lam[k]:.3f})")
    fig.suptitle("Graph Fourier modes: low index = smooth over the graph, high index = rough / localised")
    fig.tight_layout()
    fig.savefig(out / "eigenvectors.png", dpi=130)
    plt.close(fig)

    xh = U.T @ x
    cum = np.cumsum(xh ** 2) / np.sum(xh ** 2)
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4))
    a.semilogy(np.arange(N), xh ** 2 + 1e-12, ".", ms=3)
    a.set_xlabel("graph frequency index k")
    a.set_ylabel("|x̂_k|²")
    a.set_title("GFT energy of the temperature field")
    b.plot(np.arange(1, N + 1), cum)
    for K in [10, 20, 40]:
        b.axvline(K, ls=":", c="0.5")
        b.text(K, 0.5, f" K={K}\n {cum[K-1]:.1%}", fontsize=8)
    b.set_xlabel("number of modes kept K")
    b.set_ylabel("fraction of energy")
    b.set_title("Cumulative energy")
    fig.tight_layout()
    fig.savefig(out / "spectrum.png", dpi=130)
    plt.close(fig)
    return {K: float(cum[K - 1]) for K in [5, 10, 20, 40, 80]}


def exp_denoise(out, coords, W, U, x):
    Ks = np.arange(1, N + 1)
    curves, rows = {}, []
    for snr in SNRS:
        errs, noisy = [], []
        for t in range(TRIALS):
            y, _ = gsp.add_noise(x, snr, 1000 * snr + t)
            errs.append(gsp.lowpass_sweep(U, y, x, Ks))
            noisy.append(gsp.nmse(y, x))
        e = np.mean(errs, axis=0)
        curves[snr] = e
        kb = int(Ks[e.argmin()])
        rows.append(dict(snr_db=snr, nmse_noisy=np.mean(noisy), nmse_K20=e[19], best_K=kb, nmse_best=e.min(),
                         gain_db_best=10 * np.log10(np.mean(noisy) / e.min())))
    df = pd.DataFrame(rows)
    df.to_csv(out / "denoising.csv", index=False)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for snr, e in curves.items():
        ax.semilogy(Ks, e, label=f"SNR {snr} dB")
        ax.plot(Ks[e.argmin()], e.min(), "k.", ms=6)
    ax.set_xlabel("modes kept K")
    ax.set_ylabel("NMSE")
    ax.set_title(f"Low-pass graph denoising (mean of {TRIALS} noise draws)")
    ax.legend()
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(out / "denoising_vs_K.png", dpi=130)
    plt.close(fig)

    y, _ = gsp.add_noise(x, 5, 7)
    kb = int(df.loc[df.snr_db == 5, "best_K"].iloc[0])
    xd = gsp.lowpass(U, y, kb)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.3))
    plot_graph(axes[0], coords, W, x, title="clean temperature anomaly")
    plot_graph(axes[1], coords, W, y, title=f"noisy, SNR 5 dB  (NMSE {gsp.nmse(y, x):.3f})")
    plot_graph(axes[2], coords, W, xd, title=f"low-pass K={kb}  (NMSE {gsp.nmse(xd, x):.3f})")
    fig.tight_layout()
    fig.savefig(out / "denoising_example.png", dpi=130)
    plt.close(fig)
    return df


def sampling_curve(coords, U, deg, x, K_of_M, snr):
    rows = []
    for M in MS:
        K = K_of_M(M)
        Sd = gsp.degree_sample(deg, M)
        acc = {k: [] for k in ["ls_random", "nn_random", "ls_degree", "nn_degree", "cond_random"]}
        for t in range(TRIALS):
            xs, _ = gsp.add_noise(x, snr, 50_000 + 100 * M + t) if snr is not None else (x, 0)
            Sr = gsp.random_sample(N, M, 10_000 + 100 * M + t)
            acc["ls_random"].append(gsp.nmse(gsp.ls_reconstruct(U, Sr, xs[Sr], K), x))
            acc["nn_random"].append(gsp.nmse(gsp.nn_interpolate(coords, Sr, xs[Sr]), x))
            acc["ls_degree"].append(gsp.nmse(gsp.ls_reconstruct(U, Sd, xs[Sd], K), x))
            acc["nn_degree"].append(gsp.nmse(gsp.nn_interpolate(coords, Sd, xs[Sd]), x))
            acc["cond_random"].append(gsp.condition(U, Sr, K))
        row = dict(M=M, K=K, cond_degree=gsp.condition(U, Sd, K))
        row.update({k: float(np.median(v)) for k, v in acc.items()})
        rows.append(row)
    return pd.DataFrame(rows)


def plot_sampling(ax, df, title):
    ax.semilogy(df.M, df.ls_random, "o-", label="LS, random")
    ax.semilogy(df.M, df.ls_degree, "s-", label="LS, degree")
    ax.semilogy(df.M, df.nn_random, "o--", label="NN interp, random")
    ax.semilogy(df.M, df.nn_degree, "s--", label="NN interp, degree")
    ax.set_xlabel("sampled stations M")
    ax.set_ylabel("NMSE (median)")
    ax.set_title(title, fontsize=10)
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8)


def exp_sampling(out, coords, W, U, x):
    deg = gsp.degrees(W)
    xb = gsp.bandlimited(U, BL_K, 3)
    smooth = sampling_curve(coords, U, deg, x, lambda M: max(2, round(M / 3)), SAMPLE_SNR)
    band = sampling_curve(coords, U, deg, xb, lambda M: BL_K, SAMPLE_SNR)
    smooth.to_csv(out / "sampling_temperature.csv", index=False)
    band.to_csv(out / "sampling_bandlimited.csv", index=False)

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    plot_sampling(axes[0], smooth, f"Temperature field, K = M/3, samples at {SAMPLE_SNR} dB SNR")
    plot_sampling(axes[1], band, f"Exactly {BL_K}-bandlimited signal, K = {BL_K}, {SAMPLE_SNR} dB SNR")
    axes[1].set_ylim(top=1e3)
    axes[2].semilogy(band.M, band.cond_random, "o-", label="random (median)")
    axes[2].semilogy(band.M, band.cond_degree, "s-", label="degree")
    axes[2].set_xlabel("sampled stations M")
    axes[2].set_ylabel(f"cond(U[S, :{BL_K}])")
    axes[2].set_title("Why degree sampling hurts LS: conditioning", fontsize=10)
    axes[2].grid(alpha=0.3, which="both")
    axes[2].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "sampling_nmse.png", dpi=130)
    plt.close(fig)

    M = 40
    Sr = gsp.random_sample(N, M, 1)
    Sd = gsp.degree_sample(deg, M)
    K = round(M / 3)
    fig, axes = plt.subplots(2, 3, figsize=(14, 8.5))
    for row, (S, name) in enumerate([(Sr, "random"), (Sd, "degree")]):
        ls = gsp.ls_reconstruct(U, S, x[S], K)
        nn = gsp.nn_interpolate(coords, S, x[S])
        plot_graph(axes[row, 0], coords, W, x, S=S, title=f"{name} sampling, M={M} (circled)")
        plot_graph(axes[row, 1], coords, W, ls, title=f"LS, K={K}  NMSE {gsp.nmse(ls, x):.3f}")
        plot_graph(axes[row, 2], coords, W, nn, title=f"nearest neighbour  NMSE {gsp.nmse(nn, x):.3f}")
    fig.tight_layout()
    fig.savefig(out / "sampling_example.png", dpi=130)
    plt.close(fig)
    return smooth, band


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="results")
    out = Path(p.parse_args().out)
    out.mkdir(exist_ok=True)
    coords, W, lam, U = setup()
    x = gsp.temperature_field(coords, SEED)
    fig, ax = plt.subplots(figsize=(5, 4.5))
    plot_graph(ax, coords, W, title=f"{N} stations, {KNN}-NN graph")
    fig.tight_layout()
    fig.savefig(out / "graph.png", dpi=130)
    plt.close(fig)
    energy = exp_spectrum(out, coords, W, lam, U, x)
    den = exp_denoise(out, coords, W, U, x)
    smooth, band = exp_sampling(out, coords, W, U, x)
    pd.set_option("display.width", 160)
    print("energy in first K modes:", {k: round(v, 4) for k, v in energy.items()})
    print("\ndenoising\n", den.round(4).to_string(index=False))
    print("\nsampling, temperature\n", smooth.round(4).to_string(index=False))
    print("\nsampling, bandlimited\n", band.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
