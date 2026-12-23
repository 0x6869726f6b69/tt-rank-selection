"""Design of the curves, the overestimation counts and the other noises: blocks -> cells.  A cell is one (configuration, theta) point.

Do not reorder or resize the cells of a block after it has been run: seeds are keyed by
(block code, cell index, replication) and chunk files by (cell index, first replication).
"""
import math

BASE_SEED = 20261220
ALPHA = 0.01
SIGMA = 1.0

# stable integer codes for seeding
BLOCK_CODE = {"smoke": 0, "A": 1, "B": 2, "P": 3, "PH": 4, "D": 5, "DH": 6, "W": 7, "S": 8, "N": 9, "A2": 10}

# blocks used in the article, in the order they are run (the heavy one last)
RUN_ORDER = ["B", "P", "D", "W", "A2", "N", "PH"]

# seconds per replication on one core of a desktop PC; used only to size chunks and to estimate cost
EST_SEC = {(3, 10): 0.008, (3, 20): 0.006, (4, 10): 0.020, (4, 14): 0.054, (4, 20): 0.192,
           (4, 28): 1.18, (4, 40): 8.57, (5, 10): 0.081, (5, 20): 3.94, (6, 10): 1.97}
CHUNK_TARGET_SEC = 150.0


def level_t(d, alpha=ALPHA):
    return math.sqrt(2.0 * math.log(2.0 * (d - 1) / alpha))


def auto_chunk(d, p, nrep):
    target = max(5, int(CHUNK_TARGET_SEC / EST_SEC.get((d, p), 0.2)))
    n_chunks = max(1, math.ceil(nrep / target))
    return math.ceil(nrep / n_chunks)


def _cell(config, d, p, S, theta, nrep, a_list=(1.0, 2.0), modes=("known", "est"),
          noise="gauss", nstrong=2, kstar=None, diag=True, nosplit=True, chunk=None, extra=0):
    return dict(config=config, d=d, p=p, dims=[p] * d, S=float(S), theta=float(theta),
                nrep=int(nrep), a_list=list(a_list), modes=list(modes), noise=noise,
                nstrong=nstrong, kstar=kstar, diag=diag, nosplit=nosplit, extra=int(extra),
                chunk=int(chunk) if chunk else auto_chunk(d, p, int(nrep)),
                alpha=ALPHA, sigma=SIGMA)


def bbp_point(m, n, sig, t):
    """Signal strength at which a rank-one spike in an m x n matrix with noise level sig
    reaches the threshold sig (sqrt(m) + sqrt(n) + t).  Used only to place the grids."""
    tau2 = (math.sqrt(m) + math.sqrt(n) + t) ** 2
    b = tau2 - m - n
    return sig * math.sqrt((b + math.sqrt(b * b - 4.0 * m * n)) / 2.0)


def predicted_points(d, p, nstrong=2):
    """Rough 50% points of the unprojected rule and of the projected rule (a = 1, 2)
    for the weak component of configuration C1 at unfolding k* = d // 2 (exact bases)."""
    t = level_t(d)
    k = d // 2
    P, Pp = p ** k, p ** (d - k)
    s = nstrong if k >= 2 else 1
    u = nstrong if k <= d - 2 else 1
    m, q = s * p, p * u
    return dict(un=bbp_point(min(P, Pp), max(P, Pp), 1.0, t),
                a1=bbp_point(min(m, q), max(m, q), math.sqrt(2.0), t),
                a2=bbp_point(min(m, q), max(m, q), math.sqrt(1.25), t))


def sweep_grid(d, p):
    """Theta grid of the size and order sweeps, fixed by the predicted points.
    Projected rules: step 1 from floor(a2 - 5) to ceil(a1 + 5).
    Unprojected rule: un - 7.5, ..., un + 7.5 in steps of 1.5."""
    pr = predicted_points(d, p)
    g = set(float(x) for x in range(math.floor(pr["a2"] - 5.0), math.ceil(pr["a1"] + 5.0) + 1))
    g |= set(round(pr["un"] + 1.5 * j, 2) for j in range(-5, 6))
    return sorted(x for x in g if x > 0)


def sweep_cells(d, p, nrep):
    S = 10.0 * p ** (d / 4.0)
    return [_cell("C1", d, p, S, th, nrep) for th in sweep_grid(d, p)]


BASE_THETAS = [float(th) for th in range(6, 47, 2)]


def cells_for(block):
    cells = []
    if block == "smoke":
        for config, thetas in (("C0", [0.0]), ("C1", [10.0, 30.0]), ("C2", [10.0, 30.0])):
            for th in thetas:
                cells.append(_cell(config, 4, 20, 200.0 if config != "C0" else 0.0, th, 5, chunk=5))
    elif block == "B":
        # detection curves: theta = 6, 8, ..., 46, 500 replications per point
        for config in ("C1", "C2"):
            for th in BASE_THETAS:
                cells.append(_cell(config, 4, 20, 200.0, th, 500, chunk=100))
    elif block == "P":
        # size sweep, order 4
        for p in (10, 14, 20, 28):
            cells += sweep_cells(4, p, 500)
    elif block == "PH":
        cells += sweep_cells(4, 40, 300)
    elif block == "D":
        # order sweep (order 4 is taken from block P)
        for d, p in ((3, 10), (3, 20), (5, 10)):
            cells += sweep_cells(d, p, 500)
    elif block == "W":
        # split versus no split with over-specified bases: count + e columns
        for e in (0, 1, 2, 4):
            cells.append(_cell("C0", 4, 20, 0.0, 0.0, 2000, extra=e))
            cells.append(_cell("C1", 4, 20, 200.0, 20.0, 2000, extra=e))
            cells.append(_cell("C2", 4, 20, 200.0, 30.0, 2000, extra=e))
        for e in (1, 2, 4):
            for th in BASE_THETAS:
                cells.append(_cell("C1", 4, 20, 200.0, th, 500, extra=e))
    elif block == "N":
        # noise outside the theorem (unit variance)
        for noise in ("t5", "rademacher", "uniform", "hetero"):
            cells.append(_cell("C0", 4, 20, 0.0, 0.0, 5000, noise=noise))
            cells.append(_cell("C1", 4, 20, 200.0, 20.0, 5000, noise=noise))
            for th in BASE_THETAS:
                cells.append(_cell("C1", 4, 20, 200.0, th, 300, noise=noise))
    elif block == "A2":
        cells.append(_cell("C0", 4, 20, 0.0, 0.0, 20000))
        cells.append(_cell("C1", 4, 20, 200.0, 20.0, 20000))
        cells.append(_cell("C2", 4, 20, 200.0, 30.0, 20000))
    else:
        raise ValueError("unknown block %r" % block)
    for i, c in enumerate(cells):
        c["cell"] = i
        c["block"] = block
    return cells


CELL_FIELDS = ["block", "cell", "config", "d", "p", "nstrong", "S", "theta", "noise", "extra", "rep"]
