"""Design of the third-order curves (B) and of the map in Figure 1(c) (C1): blocks -> cells.  A cell is one (configuration, theta) point.

Do not reorder or resize the cells of a block after it has been run: seeds are keyed by
(block code, cell index, replication) and chunk files by (cell index, first replication).
"""
import math

BASE_SEED = 20261223
ALPHA = 0.01
SIGMA = 1.0

# stable integer codes for seeding
BLOCK_CODE = {"smoke": 0, "A": 1, "B": 2, "C1": 3, "C2": 4, "A60": 5}

# blocks used in the article
RUN_ORDER = ["C1", "B"]

# seconds per replication on one core of a desktop PC; used only to size chunks and to estimate cost
EST_SEC = {(3, 40): 0.02, (3, 80): 0.05, (3, 160): 0.37, (4, 14): 0.01, (4, 20): 0.04,
           (4, 28): 0.2, (4, 40): 1.6, (4, 60): 23.5, (5, 20): 0.65, (6, 10): 0.4}
CHUNK_TARGET_SEC = 60.0


def level_t(d, alpha=ALPHA):
    return math.sqrt(2.0 * math.log(2.0 * (d - 1) / alpha))


def auto_chunk(d, p, nrep):
    target = max(5, int(CHUNK_TARGET_SEC / EST_SEC.get((d, p), 0.2)))
    n_chunks = max(1, math.ceil(nrep / target))
    return math.ceil(nrep / n_chunks)


def _cell(config, d, p, S, theta, nrep, a_list=(1.0, 2.0), modes=("known",),
          noise="gauss", nstrong=2, kstar=None, diag=True, nosplit=False, chunk=None, extra=0):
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


def half_edge(d, p):
    """Largest theta covered by Theorem 1(i): sigma p^(d/4) / 2."""
    return 0.5 * p ** (d / 4.0)


def neighbour_point(p, a=1.0):
    """Predicted strength at which a strong component is counted in the neighbouring
    p x p^3 unfolding of Y1 (order 4)."""
    return bbp_point(p, p ** 3, math.sqrt(1.0 + a * a), level_t(4))


MAP_S = [float(s) for s in range(20, 121, 10)] + [140.0, 200.0]


def cells_for(block):
    cells = []
    if block == "B":
        for p in (40, 80, 160):
            cells += sweep_cells(3, p, 500)
    elif block == "C1":
        for S in MAP_S:
            for th in range(8, 41, 2):
                if th < S:
                    cells.append(_cell("C1", 4, 20, S, float(th), 300))
    else:
        raise ValueError("unknown block %r" % block)
    for i, c in enumerate(cells):
        c["cell"] = i
        c["block"] = block
    return cells


CELL_FIELDS = ["block", "cell", "config", "d", "p", "nstrong", "S", "theta", "noise", "extra", "rep"]
