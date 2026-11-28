# Graph Signal Denoising and Sampling

Measurements taken at points linked in a network, such as temperature at weather stations, can be treated as a **signal on a graph**. The eigenvectors of the graph Laplacian act as Fourier modes for that network. This project uses them to:

1. **Denoise** a noisy station signal by keeping only the low-frequency (smooth) modes.
2. **Reconstruct** the full signal from a subset of stations by least squares in the low-frequency basis, and compare it with nearest-neighbour interpolation for random and degree-based choices of stations.

## Setup

- **Stations:** 300 points placed uniformly at random in the unit square (seed 0).
- **Graph:** each station is connected to its 8 nearest neighbours with Gaussian weights `w_ij = exp(-d_ij² / 2σ²)`, where σ is the mean neighbour distance. The graph is then made symmetric.
- **Laplacian:** combinatorial `L = D − W`, with eigendecomposition `L = U Λ Uᵀ`. The eigenvalues are graph frequencies and the columns of `U` are the graph Fourier modes.
- **Signals:**
  - *Temperature anomaly:* a synthetic smooth field (a linear gradient, a slow sinusoid and four Gaussian warm/cold spots), sampled at the stations and centred to zero mean. It is smooth but **not** exactly bandlimited.
  - *Bandlimited test signal:* a random combination of the first 20 eigenvectors, used to test the sampling theory where it applies exactly.
- **Error metric:** `NMSE = ‖x̂ − x‖² / ‖x‖²`.

The data is synthetic, so every result is reproducible from fixed seeds.

## Method

**Graph Fourier transform.** `x̂ = Uᵀx` and `x = U x̂`. Low-index eigenvectors change slowly across edges and high-index ones change quickly or are localised (see `results/eigenvectors.png`).

**Low-pass denoising.** For noisy `y = x + n`, keep the first K modes: `x̃ = U_K U_Kᵀ y`. White noise spreads its energy evenly over all 300 modes, while the signal sits in the first few. Dropping the high modes therefore removes most of the noise and only a little signal.

**Sampling and reconstruction.** Observe the signal at a set S of M stations. Assume `x ≈ U_K c` and solve the small least-squares problem

```
c* = argmin_c ‖U_K[S,:] c − y_S‖²,     x̂ = U_K c*
```

How stable this is depends on `cond(U_K[S,:])`. The baseline is **nearest-neighbour interpolation**: each station takes the value of the closest sampled station.

**Station choices.**
- *Random:* M stations drawn uniformly. 30 draws per setting, median reported.
- *Degree-based:* the M stations with the highest weighted degree.

## Results

Run `python run_experiments.py` to regenerate everything in `results/`.

### Spectrum

| modes kept K | 5 | 10 | 20 | 40 | 80 |
|---|---|---|---|---|---|
| energy of temperature field | 69.8% | 84.5% | 96.1% | 98.3% | 99.6% |

96% of the signal's energy is in the first 20 of 300 modes. That concentration is what makes low-pass denoising work.

![spectrum](results/spectrum.png)

### Denoising

Mean over 30 noise draws:

| input SNR | NMSE noisy | NMSE, K = 20 | best K | NMSE, best K | improvement |
|---|---|---|---|---|---|
| 0 dB | 0.995 | 0.113 | 14 | 0.097 | 10.1 dB |
| 5 dB | 0.319 | 0.062 | 30 | 0.055 | 7.6 dB |
| 10 dB | 0.097 | 0.045 | 56 | 0.025 | 5.9 dB |
| 20 dB | 0.0098 | 0.039 | 83 | 0.0065 | 1.8 dB |

![denoising vs K](results/denoising_vs_K.png)
![denoising example](results/denoising_example.png)

- Each curve is U-shaped. With too few modes, real signal is cut off (bias). With too many, noise comes back (variance).
- The best K grows as the noise drops. At 0 dB it pays to keep only 14 modes. At 20 dB, keeping 83 is better because the signal's fine detail is worth more than the little noise that comes with it.
- A fixed K = 20 is good at high noise but **worse than doing nothing** at 20 dB (0.039 vs 0.0098). A low-pass filter has to be tuned to the noise level.

### Sampling and reconstruction

Samples carry 20 dB noise. For the temperature field `K = M/3`. For the bandlimited signal `K = 20`.

![sampling NMSE](results/sampling_nmse.png)

Median NMSE (selected rows):

| M | Temp. LS random | Temp. NN random | Temp. LS degree | BL LS random | BL NN random | BL LS degree |
|---|---|---|---|---|---|---|
| 30 | 0.293 | 0.184 | 1.23 | 0.501 | 0.314 | 442 |
| 40 | 0.113 | 0.148 | 2.29 | 0.057 | 0.204 | 51.2 |
| 60 | 0.075 | 0.088 | 1204 | 0.0076 | 0.122 | 50.8 |
| 100 | 0.051 | 0.052 | 2357 | 0.0024 | 0.052 | 0.68 |
| 200 | 0.046 | 0.019 | 1586 | 0.0010 | 0.021 | 0.0032 |

Full tables are in `results/sampling_temperature.csv` and `results/sampling_bandlimited.csv`.

![sampling example](results/sampling_example.png)

**What the numbers say**

- **On a truly bandlimited signal, LS with random sampling is far better than interpolation.** Once M is comfortably above K = 20, error falls to 10⁻²–10⁻³, about 15–20× lower than nearest-neighbour. The model fits the signal exactly, so a few samples pin down all 20 coefficients.
- **On the realistic temperature field, LS wins only in the middle range.** From about M = 40 to 100, LS beats nearest-neighbour. With many samples (M ≥ 150), nearest-neighbour wins: the field is not exactly bandlimited, the 4% of energy outside the low modes sets a floor for LS, and dense samples let plain interpolation follow that detail. With very few samples (M ≤ 30), even K = M/3 is too many coefficients to fit stably.
- **Degree-based sampling is bad, and badly so for LS.** High-degree stations sit in the densest clusters, so the chosen stations bunch together and leave large regions unobserved (bottom row of the example figure). The rows of `U_K[S,:]` become nearly dependent, with condition numbers mostly 10³ or more (up to 10⁸), against about 1–60 for random sets once M is above 25. LS then amplifies the sample noise into errors far larger than the signal. Nearest-neighbour is not unstable but is still worse than with random stations, because coverage is poor.
- **Good sampling is about spread, not centrality.** A good station set has a well-conditioned `U_K[S,:]`. Random sets get that almost for free. Degree ranking picks the opposite.

## Layout

```
gsp/
  graph.py      station placement, k-NN graph, Laplacian, eigenbasis
  signals.py    temperature field, bandlimited signal, noise at a given SNR
  filters.py    GFT, inverse GFT, low-pass filter
  sampling.py   random/degree sampling, LS reconstruction, NN interpolation
  metrics.py    NMSE, energy fraction
run_experiments.py   all experiments, figures and CSVs
tests/               unit tests
results/             generated figures and tables
```

## Run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q
python run_experiments.py
```

The full run takes about 15 seconds on a laptop.

## Possible extensions

- Choose K automatically, for example with generalised cross-validation, so no clean signal is needed.
- Greedy sampling that directly maximises the smallest singular value of `U_K[S,:]`.
- Tikhonov (`xᵀLx`) regularisation as a smooth alternative to the hard low-pass cut-off.
- Real station data, such as a national weather station network.
