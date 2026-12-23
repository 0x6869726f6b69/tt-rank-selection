"""Random TT signals that satisfy (or leave) the assumptions of Theorem 1, and the two counts.

Unfolding k is 1-based, ranks r = (r_0=1, r_1, ..., r_d=1), all modes have size p, sigma = 1.
Everything concerns the rank of one unfolding k, as Theorem 1 does.
"""
import math

import numpy as np
from scipy import linalg as sla
from scipy.sparse.linalg import LinearOperator, eigsh

import ttrank

BASE_SEED = 2026122302
BLOCK_CODE = {"smoke": 0, "E2": 1, "E3a": 2, "E3b": 3, "E3c": 4, "E1": 5}
ALPHA = 0.01
REL = 1e-9  # neighbours are placed this much above the required strength


# ------------------------------------------------------------ assumptions

def sig1(a):
    return math.sqrt(1.0 + a * a)


def sig2(a):
    return math.sqrt(1.0 + 1.0 / (a * a))


def half_edge(d, p):
    """Theorem 1(i): largest lambda_k."""
    return 0.5 * p ** (d / 4.0)


def need_k(p, r, k, a):
    """Theorem 1(ii): smallest lambda_k."""
    return 16.0 * sig2(a) * math.sqrt(p) * (r[k - 1] * r[k + 1]) ** 0.25


def need_left(d, p, k, a):
    return 10.0 * sig1(a) * max(p ** (d / 4.0), p ** ((k - 1) / 2.0)) if k >= 2 else 0.0


def need_right(d, p, k, a):
    return 10.0 * sig1(a) * max(p ** (d / 4.0), p ** ((d - k - 1) / 2.0)) if k <= d - 2 else 0.0


def check_i(d, p, t, lam_k):
    return bool(lam_k <= half_edge(d, p) * (1 + 1e-12) and t >= p ** -0.5)


def check_ii(d, p, r, k, a, t, lam_k, lam_l, lam_r):
    return bool(0 < t <= math.sqrt(p) and lam_k >= need_k(p, r, k, a)
                and lam_l >= need_left(d, p, k, a) and lam_r >= need_right(d, p, k, a))


def bound_i(p, t):
    return math.exp(-(t - p ** -0.5) ** 2 / 2.0)


def bound_ii(t):
    return min(1.0, 12.0 * math.exp(-t * t / 2.0))


# ------------------------------------------------------------ signals

def haar(rng, n, r):
    return np.linalg.qr(rng.standard_normal((n, r)))[0]


def random_tt(rng, d, p, r, k, theta, L):
    """Random TT signal whose k-th unfolding has smallest singular value theta and whose
    neighbouring unfoldings have min(lambda_{k-1}, lambda_{k+1}) = L (1 + REL).

    X_[k] = U diag(D) V^T, U = (U_{k-1} kron I) B, V = (I kron V_{k+1}) C with random
    orthonormal factors.  Needs 2 <= k <= d - 2.
    """
    UL = np.ones((1, 1))
    for j in range(1, k):
        UL = (UL @ haar(rng, r[j - 1] * p, r[j]).reshape(r[j - 1], -1)).reshape(p ** j, r[j])
    VR = np.ones((1, 1))
    for j in range(d - 1, k, -1):
        # rows (i_{j+1}, rest), columns r_j
        H = haar(rng, p * r[j + 1], r[j]).reshape(p, r[j + 1], r[j])
        VR = np.einsum("ibr,cb->icr", H, VR).reshape(p ** (d - j), r[j])
    rl, rk, rr = r[k - 1], r[k], r[k + 1]
    B, C = haar(rng, rl * p, rk), haar(rng, p * rr, rk)
    g = np.sort(1.0 + rng.random(rk - 1))[::-1]
    g = g / g[-1]
    C3 = C.reshape(p, rr, rk).transpose(1, 0, 2)

    def spectrum(s):
        return np.concatenate([g * s, [theta]])

    def neighbours(s):
        D = spectrum(s)
        return (float(np.linalg.svd((B * D).reshape(rl, -1), compute_uv=False)[rl - 1]),
                float(np.linalg.svd((C3 * D).reshape(rr, -1), compute_uv=False)[rr - 1]))

    lo, hi, target = theta, 100.0 * L + 100.0 * theta, L * (1 + REL)
    if min(neighbours(lo)) >= target or min(neighbours(hi)) < target:
        raise RuntimeError("neighbour strength cannot be reached")
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if min(neighbours(mid)) < target:
            lo = mid
        else:
            hi = mid
    D = spectrum(hi)
    lam_l, lam_r = neighbours(hi)
    U = (UL @ B.reshape(rl, -1)).reshape(p ** k, rk)
    V = np.einsum("ibr,cb->icr", C.reshape(p, rr, rk), VR).reshape(p ** (d - k), rk)
    return dict(rank=rk, U=U, V=V, sv=D), lam_l, lam_r


def gaussian_cores(rng, d, p, r, k, theta):
    """TT cores with iid N(0,1) entries; the tensor is scaled so that lambda_k = theta."""
    X = np.ones((1, 1))
    for j in range(1, d + 1):
        X = (X @ rng.standard_normal((r[j - 1], p, r[j])).reshape(r[j - 1], -1)).reshape(-1, r[j])
    X = X.ravel()

    def sv(j):
        return ttrank.svals_all(X.reshape(p ** j, -1))[0][r[j] - 1]

    U, s, Vt = np.linalg.svd(X.reshape(p ** k, -1), full_matrices=False)
    c = theta / s[r[k] - 1]
    st = dict(rank=r[k], U=U[:, :r[k]], V=Vt[:r[k]].T, sv=s[:r[k]] * c)
    return st, float(sv(k - 1) * c), float(sv(k + 1) * c)


# ------------------------------------------------------------ counts

def count_above(A, thr):
    """Number of singular values of A above thr."""
    if min(A.shape) <= 5000:
        G, _ = ttrank.gram_small(A)
        return int(sla.eigh(G, eigvals_only=True, subset_by_value=(thr * thr, np.inf)).size)
    # large unfolding: Lanczos on the Gram operator (the noise edge is about t below thr,
    # so an extra singular value above thr would be well separated from the bulk)
    if A.shape[0] > A.shape[1]:
        A = A.T
    n = A.shape[0]
    op = LinearOperator((n, n), matvec=lambda x: A @ (A.T @ np.ravel(x)), dtype=np.float64)
    v0 = np.random.default_rng(1).standard_normal(n)
    nev, tol = 4, 1e-3
    while True:
        s = np.sqrt(eigsh(op, k=nev, which="LA", v0=v0, tol=tol, return_eigenvectors=False))
        if np.all(s > thr):
            nev *= 2
        elif np.min(np.abs(s / thr - 1.0)) < 3e-3 and tol > 1e-9:
            tol = 1e-10
        else:
            return int(np.sum(s > thr))


def evaluate(Y, W, d, p, k, t, a_list, st=None):
    """Counts for unfolding k.  Y (flat) is modified in place and restored up to rounding."""
    dims = (p,) * d
    e = lambda j: math.sqrt(p ** j) + math.sqrt(p ** (d - j)) + t
    r0 = count_above(Y.reshape(p ** k, -1), e(k))
    out = []
    for a in a_list:
        add_scaled(Y, W, a)
        s_l, _, Q, _ = ttrank.count_and_basis(Y.reshape(p ** (k - 1), -1), sig1(a) * e(k - 1), True, False)
        s_r, _, _, R = ttrank.count_and_basis(Y.reshape(p ** (k + 1), -1), sig1(a) * e(k + 1), False, True)
        add_scaled(Y, W, -(a + 1.0 / a))
        T = ttrank.project(Y, dims, k, Q, R)
        add_scaled(Y, W, 1.0 / a)
        sv = np.linalg.svd(T, compute_uv=False)
        rp = int(np.sum(sv > sig2(a) * (math.sqrt(T.shape[0]) + math.sqrt(T.shape[1]) + t)))
        cL, cR, rho = ttrank.diagnostics(st, dims, k, Q, R) if st else (float("nan"),) * 3
        out.append(dict(a=a, r0=r0, rp=rp, rstar=max(r0, rp), s=Q.shape[1], u=R.shape[1],
                        cLcR=float("%.6g" % (cL * cR)), rho=float("%.8g" % rho)))
    return out


def add_scaled(Y, W, c, step=1 << 22):
    """Y += c W without a full-size temporary."""
    for i in range(0, Y.size, step):
        Y[i:i + step] += c * W[i:i + step]


def add_signal(Y, st, step=1024):
    M = Y.reshape(st["U"].shape[0], -1)
    US = st["U"] * st["sv"]
    for i in range(0, M.shape[0], step):
        M[i:i + step] += US[i:i + step] @ st["V"].T


# ------------------------------------------------------------ design

def cell(block, kind, role, d, p, k, r, theta, L, t, a_list, nrep, chunk):
    return dict(block=block, kind=kind, role=role, d=d, p=p, k=k, r=list(r), theta=float(theta),
                L=float(L), t=float(t), a_list=list(a_list), nrep=nrep, chunk=chunk)


THETA_GRID = [10.0] + [float(x) for x in range(12, 41, 2)] + [60.0, 80.0]
E1_CHOICES = {"d8p11": dict(d=8, p=11, theta=60.0, t=3.3), "d9p8": dict(d=9, p=8, theta=52.0, t=2.8)}


def up(x):
    """Round up to 4 decimals, so that a lower bound is met."""
    return math.ceil(x * 1e4) / 1e4


def cells_for(block, e1="d8p11"):
    out = []
    lev = lambda d: ttrank.level_t(d, ALPHA)
    r4, r5 = (1, 2, 3, 2, 1), (1, 2, 3, 2, 2, 1)
    if block == "E1":
        c = E1_CHOICES[e1]
        d, p, k = c["d"], c["p"], 4
        r = [1] * (d + 1)
        r[k] = 2
        L = max(need_left(d, p, k, 2.0), need_right(d, p, k, 2.0))
        out.append(cell("E1", "random", "both", d, p, k, r, c["theta"], L, c["t"], [2.0], 100, 1))
    elif block == "E2":
        for d, p, r, ch in ((4, 20, r4, 100), (5, 20, r5, 20)):
            k = 2
            Ls = {a: max(need_left(d, p, k, a), need_right(d, p, k, a)) for a in (1.0, 2.0)}
            out.append(cell("E2", "random", "i", d, p, k, r, half_edge(d, p), Ls[2.0], lev(d), [1.0, 2.0], 2000, ch))
            for a in (1.0, 2.0):
                out.append(cell("E2", "random", "ii", d, p, k, r, up(need_k(p, r, k, a)), Ls[a], lev(d), [a], 2000, ch))
    elif block in ("E3a", "E3c"):
        d, p, k = 4, 20, 2
        grid = THETA_GRID + [up(need_k(p, r4, k, 2.0)), up(need_k(p, r4, k, 1.0))]
        for th in grid:
            if block == "E3a":
                out.append(cell(block, "random", "outside", d, p, k, r4, th, need_left(d, p, k, 2.0), lev(d), [1.0, 2.0], 500, 100))
            else:
                out.append(cell(block, "cores", "outside", d, p, k, r4, th, float("nan"), lev(d), [1.0, 2.0], 500, 100))
    elif block == "E3b":
        d, p, k = 4, 40, 2
        out.append(cell(block, "random", "outside", d, p, k, r4, half_edge(d, p), need_left(d, p, k, 2.0), lev(d), [1.0, 2.0], 500, 10))
    else:
        raise ValueError(block)
    for i, c in enumerate(out):
        c["cell"] = i
    return out


FIELDS = ["block", "cell", "kind", "role", "d", "p", "k", "r_k", "theta", "L", "t", "rep", "a", "lam_k", "lam_left",
          "lam_right", "ok_i", "ok_ii", "r0", "rp", "rstar", "s", "u", "cLcR", "rho"]


def one_rep(c, rep, code=None):
    ss = np.random.SeedSequence(BASE_SEED, spawn_key=(BLOCK_CODE[c["block"]] if code is None else code, c["cell"], rep))
    rng = np.random.default_rng(ss)
    d, p, k, r, t = c["d"], c["p"], c["k"], c["r"], c["t"]
    if c["kind"] == "random":
        st, ll, lr = random_tt(rng, d, p, r, k, c["theta"], c["L"])
    else:
        st, ll, lr = gaussian_cores(rng, d, p, r, k, c["theta"])
    lam_k = float(min(st["sv"]))
    Y = rng.standard_normal(p ** d)
    W = rng.standard_normal(p ** d)
    add_signal(Y, st)
    rows = []
    for e in evaluate(Y, W, d, p, k, t, c["a_list"], st):
        ok_i, ok_ii = check_i(d, p, t, lam_k), check_ii(d, p, r, k, e["a"], t, lam_k, ll, lr)
        if (c["role"] in ("i", "both") and not ok_i) or (c["role"] in ("ii", "both") and not ok_ii):
            raise RuntimeError("assumption violated in %s cell %d rep %d" % (c["block"], c["cell"], rep))
        rows.append(dict(block=c["block"], cell=c["cell"], kind=c["kind"], role=c["role"], d=d, p=p, k=k, r_k=r[k],
                         theta=c["theta"], L=c["L"], t=t, rep=rep, lam_k=lam_k, lam_left=ll, lam_right=lr,
                         ok_i=int(ok_i), ok_ii=int(ok_ii), **e))
    return rows
