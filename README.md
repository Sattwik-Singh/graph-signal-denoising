# Graph signal denoising and sampling (synthetic sensor graph)

This experiment runs on a **synthetic sensor graph**, not real weather-station data. Each run places 300 random points in the unit square, connects each point to its 8 nearest neighbours with Gaussian edge weights, and uses the graph Laplacian eigenvectors as a Fourier basis.

What it does:
1. Denoising: a smooth test signal plus noise is low-pass filtered by keeping the 20 lowest graph frequencies.
2. Sampling: 40 nodes are observed (uniformly at random, or proportional to degree), then the full signal is rebuilt either by a band-limited least-squares fit (20 graph frequencies) or by nearest-neighbour interpolation.

Results are mean ± standard deviation over 10 seeds (NMSE, lower is better), from `run_output.txt`:

- Denoising, noisy input: 0.4775 ± 0.5078
- Denoising, graph low-pass: 0.0418 ± 0.0389
- Sampling, random nodes, band-limited fit: 11.15 ± 31.69
- Sampling, random nodes, nearest neighbour: 0.0657 ± 0.0323
- Sampling, degree-proportional nodes, band-limited fit: 0.5246 ± 1.0143
- Sampling, degree-proportional nodes, nearest neighbour: 0.0614 ± 0.0301
- The band-limited fit beat nearest neighbour in 5/10 seeds (random) and 2/10 seeds (degree).

In this run, graph low-pass filtering clearly reduces noise. The band-limited sampling fit is unstable with 40 samples and 20 frequencies: its median error is small, but a few seeds blow up, so its mean is large. Nearest neighbour was better on average. The script also prints a sweep over 5, 10 and 20 frequencies in `run_output.txt`.

Run it (NumPy only):

```
pip install numpy
python3 graph_signal.py
```
