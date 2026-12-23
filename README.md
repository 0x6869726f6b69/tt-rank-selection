# Code for "Tensor-train structure lowers the signal strength sufficient for rank selection under Gaussian noise"

Hiroki Hasegawa, Graduate School of Science and Technology, University of Tsukuba

This repository reproduces the numerical illustration (Section 4) and Figure 1 of the article.
All data are simulated. No external data are used.

## Quick start

```
pip install -r requirements.txt
python report.py          # every simulation result quoted in Section 4
python make_figure.py     # Figure 1 (add --no-tex if LaTeX is not installed)
```

Both scripts read the counts in `data/` and finish in seconds. The figure shows the same data as in the
article, with small differences in layout.

## Files

| File | Content |
|---|---|
| `ttrank.py` | Split, bases, projected and unprojected counts, estimate of sigma, signals of configurations 1 and 2, noise |
| `random_tt.py` | Random TT signals that satisfy the assumptions of Theorem 1, and signals with N(0,1) cores |
| `design_sweeps.py`, `design_map.py` | Settings of the simulations, by block |
| `run.py`, `run_random_tt.py` | Run the simulations |
| `summarize.py` | Raw logs to the counts in `data/` |
| `report.py`, `make_figure.py` | Results quoted in the text, and Figure 1 |

In the code, `r0` is the unprojected count, `rp` the projected count with the split, `rs` (or `rstar`)
the proposed estimate max(`rp`, `r0`), and `ns` the projected count without the split.
Configurations 1 and 2 are called `C1` and `C2`, and `C0` is the zero signal.

## Running the simulations again

```
python run.py --design sweeps --block ALL --out raw/sweeps
python run.py --design map --block ALL --out raw/map
python run_random_tt.py --block E2,E3a,E3c,E3b --out raw/random_tt
python run_random_tt.py --block E1 --procs 1 --threads 0 --out raw/random_tt
python summarize.py --study sweeps --raw raw/sweeps --out data
python summarize.py --study map --raw raw/map --out data
python summarize.py --study random_tt --raw raw/random_tt --out data
```

The full runs take many core-hours. `--dry-run` (in `run.py`) prints an estimate, and `--limit-reps 2`
runs only the first replications of each setting. Runs can be interrupted and resumed. Block E1 uses
tensors with 11^8 entries (it was run on a machine with 51 GB of memory).
Seeds are fixed for every replication.

| Block | Used for |
|---|---|
| random_tt E1, E2 | Check of Theorem 1 on signals that satisfy its assumptions |
| random_tt E3a, E3b, E3c | Figure 1(a), p = 40, and N(0,1) cores |
| sweeps P, PH, D and map B | Figure 1(b), and the effect of estimating sigma |
| map C1 | Figure 1(c) |
| sweeps B | Configuration 2 |
| sweeps A2 | Overestimation under Gaussian noise |
| sweeps W | With and without the split |
| sweeps N | Student t, Rademacher, uniform and heteroscedastic noise |

The article reports runs on Google Colab with Python 3.13, NumPy 2.4 and SciPy 1.16.

## License

MIT (see `LICENSE`).
