# Reproducing the finite examples

From the repository root, use Python 3.13 with NumPy 2.2.3 and Matplotlib 3.10.1.

```sh
python3.13 -B code/checks.py
python3.13 code/figures.py
pdflatex main.tex   # run three times
```

The scripts need no external data. The figure program uses the noninteractive Agg backend and requests one thread for BLAS. It replaces the PDF plots in `figures/` and the matching CSVs in `data/`. Memory and elapsed time are printed at the end. Do not use Python's `-O` option, which disables the checks.

The coordinate order is cell, spin, orbital. After the unitary change of basis the last four indices are the two lower and two upper columns, in that order. The finite matrices use periodic boundaries. Each random computation initializes its own NumPy generator. All seeds and averages are in the code.

| Figures | Function | Output stems | Seed | Data |
|---|---|---|---|---|
| 1–3 | clean | bands, chern, wannier | deterministic | Band path, integrated curvature and central differences, shell maxima |
| 4 | spacing | spacing | 45 | Histogram bin centers, densities, reference curves |
| 5–6 | decay | resolvent, correlator | 76 | Means over labels, cell shells and samples |
| 7–8 | response | size, mixing | 98 | Sine-difference traces and finite spectral distances |
| 9–10 | masks | masks, pattern | 129 for Fig. 9 | All retained spin eigenvalues, grouped by energy or side length |

The two suffixes 025 and 150 denote couplings 0.025 and 0.150. For Figure 10 sort each size group of the pattern table, plot the cumulative fraction and take the largest difference between successive entries. Rounding may vary between numerical libraries.

The companion checks cover direct Fourier sums, odd and even tori, both band edges, an exact cut at a sampled level, empty and full masks, the hole identity and one-site deletion. The main script also checks paired symmetry and doublets, the clean index convention and agreement of two finite spin computations. These are numerical diagnostics only.


## Checks for the finite-range and paired results

Run `python3.13 code/extensions.py` from the paper directory. This uses NumPy and seed 67388. It checks the 14-column unitary, the signed compression, the gap, an oriented overlap computation of the Chern number, support of every column and two kernels at the origin on sides 9 and 12. The control mass +1 reverses the sign. For this control an odd mesh misses the momentum π, so the expected finite gap differs from 1/3.

The second test constructs finite time-reversal invariant matrices with 3, 5 and 8 pairs. It checks scalar diagonal blocks at real and complex parameters, pair deletion, the independent-level replacement identity at visible eigenvalues, and the upper bound on the block correlator. The last check is a disconnected spectator with zero spectral weight at the source. These are finite tests, with no inference about infinite-volume localisation.
