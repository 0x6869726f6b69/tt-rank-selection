"""Core routines for TT rank selection (Section 4 of the article).

Model: Y = X + sigma * Z.  Unfolding k (1-based) is the C-order reshape to
(p_1...p_k) x (p_{k+1}...p_d).

Rules computed for every k = 1..d-1:
  r0  unprojected count: #{ s_i(Y_[k]) > sig (sqrt(P_k) + sqrt(P'_k) + t) }
  rp  split + two-sided projection: #{ s_i(T_k) > sig2 (sqrt(m_k) + sqrt(q_k) + t) }
  ns  two-sided projection without a split (comparator, no guarantee)
Bases have max(count + extra, 1) columns; extra = 0 except in block W.
The proposed estimate is max(rp, r0); it is formed in summarize.py.
"""
import math

import numpy as np
from scipy import integrate, optimize
from scipy import linalg as sla

K_MAX = 5  # per-k columns written to the raw log (d <= 6)


def level_t(d, alpha):
    """Threshold constant of the final rule: t = sqrt(2 log(2 (d-1) / alpha))."""
    return math.sqrt(2.0 * math.log(2.0 * (d - 1) / alpha))


# ---------------------------------------------------------------- sigma-hat

_MP_CACHE = {}


def mp_median(beta):
    """Median of the Marchenko-Pastur law with ratio beta in (0, 1], unit variance.

    Density sqrt((b+ - x)(x - b-)) / (2 pi beta x) on [b-, b+], b+- = (1 +- sqrt(beta))^2.
    The substitution x = b- + (b+ - b-) sin^2(psi) removes the endpoint singularities.
    """
    key = round(float(beta), 12)
    if key in _MP_CACHE:
        return _MP_CACHE[key]
    lo = (1.0 - math.sqrt(beta)) ** 2
    hi = (1.0 + math.sqrt(beta)) ** 2
    w = hi - lo

    def g(psi):
        s2 = math.sin(psi) ** 2
        x = lo + w * s2
        if x <= 0.0:
            # beta = 1 and psi = 0: limit of 2 w^2 sin^2 cos^2 / (2 pi beta x)
            return w / (math.pi * beta)
        return 2.0 * w * w * s2 * (1.0 - s2) / (2.0 * math.pi * beta * x)

    total = integrate.quad(g, 0.0, math.pi / 2.0, epsabs=1e-13, epsrel=1e-13)[0]
    if abs(total - 1.0) > 1e-8:
        raise RuntimeError("MP density does not integrate to 1: %r" % total)

    def f(psi):
        return integrate.quad(g, 0.0, psi, epsabs=1e-13, epsrel=1e-13)[0] - 0.5

    psi = optimize.brentq(f, 1e-9, math.pi / 2.0 - 1e-9, xtol=1e-13)
    med = lo + w * math.sin(psi) ** 2
    _MP_CACHE[key] = med
    return med


def most_square_k(dims):
    """Unfolding index whose shape is closest to square (ties: smallest k)."""
    d = len(dims)
    best, best_ratio = 1, -1.0
    for k in range(1, d):
        P = int(np.prod(dims[:k]))
        Pp = int(np.prod(dims[k:]))
        ratio = min(P, Pp) / max(P, Pp)
        if ratio > best_ratio + 1e-15:
            best, best_ratio = k, ratio
    return best


def sigma_hat_from_svals(svals, m, n):
    """Median-based estimate y_med / sqrt(n mu_beta), m <= n, beta = m / n."""
    return float(np.median(svals)) / math.sqrt(n * mp_median(m / n))


# ---------------------------------------------------------------- signals

def pattern(config, d, nstrong=2, kstar=None):
    """CP pattern with orthonormal factor columns.

    Returns (cols, kinds): cols[i][j] is the factor column used by component i in
    mode j (0-based), kinds[i] is 'S' (strong) or 'theta' (weak).
      C0: no signal.
      C1: nstrong strong components plus a weak one that uses a new column in modes
          kstar and kstar+1 and the columns of component 1 elsewhere.  The weak
          component raises the rank of unfolding kstar only.
      C2: the weak component uses a new column in every mode.
    """
    if config == "C0":
        return [], []
    base = [[i] * d for i in range(nstrong)]
    if config == "C1":
        k = kstar if kstar else d // 2
        weak = [0] * d
        weak[k - 1] = nstrong
        weak[k] = nstrong
    elif config == "C2":
        weak = [nstrong] * d
    else:
        raise ValueError("unknown config %r" % config)
    return base + [weak], ["S"] * nstrong + ["theta"]


def kron_cols(F_list, tuples):
    """Columns that are Kronecker products (C order) of factor columns."""
    n = int(np.prod([F.shape[0] for F in F_list]))
    out = np.empty((n, len(tuples)))
    for c, tup in enumerate(tuples):
        v = F_list[0][:, tup[0]]
        for j in range(1, len(tup)):
            v = np.multiply.outer(v, F_list[j][:, tup[j]]).ravel()
        out[:, c] = v
    return out


def signal_structure(cols, weights, F, dims):
    """Exact singular structure of every unfolding of the CP signal.

    Returns {k: dict(rank, sv, U, V)} with U (P_k x rank) and V (P'_k x rank).
    Left (right) Kronecker vectors of distinct index tuples are orthonormal, so the
    SVD of X_[k] reduces to that of a small core matrix.
    """
    d = len(dims)
    out = {}
    R = len(cols)
    for k in range(1, d):
        lt = [tuple(c[:k]) for c in cols]
        rt = [tuple(c[k:]) for c in cols]
        lkeys = sorted(set(lt))
        rkeys = sorted(set(rt))
        core = np.zeros((len(lkeys), len(rkeys)))
        for i in range(R):
            core[lkeys.index(lt[i]), rkeys.index(rt[i])] += weights[i]
        Uc, sv, Vch = np.linalg.svd(core)
        rank = int(np.sum(sv > 1e-9 * max(sv[0], 1e-300))) if sv.size and sv[0] > 0 else 0
        UL = kron_cols(F[:k], lkeys)
        VR = kron_cols(F[k:], rkeys)
        out[k] = dict(rank=rank, sv=sv[:rank].copy(), U=UL @ Uc[:, :rank], V=VR @ Vch[:rank].T,
                      UL=UL, VR=VR, core=core)
    return out


def dense_signal(struct, dims):
    k = len(dims) // 2
    st = struct[k]
    return (st["UL"] @ st["core"] @ st["VR"].T).reshape(dims)


def draw_noise(rng, kind, dims):
    """Noise tensor with unit variance entries (heteroscedastic: unit average variance)."""
    if kind == "gauss":
        return rng.standard_normal(dims)
    if kind == "t5":
        return rng.standard_t(5, size=dims) / math.sqrt(5.0 / 3.0)
    if kind == "rademacher":
        return 2.0 * rng.integers(0, 2, size=dims).astype(np.float64) - 1.0
    if kind == "uniform":
        return rng.uniform(-math.sqrt(3.0), math.sqrt(3.0), size=dims)
    if kind == "hetero":
        z = rng.standard_normal(dims)
        var = np.where(np.arange(dims[0]) % 2 == 0, 0.5, 1.5)
        return z * np.sqrt(var).reshape((dims[0],) + (1,) * (len(dims) - 1))
    raise ValueError("unknown noise %r" % kind)


# ---------------------------------------------------------------- spectra

def gram_small(A):
    """Gram matrix on the smaller side; left=True means A A^T."""
    m, n = A.shape
    if m <= n:
        return A @ A.T, True
    return A.T @ A, False


def svals_all(A):
    """All singular values of A (descending) through the smaller Gram matrix."""
    G, left = gram_small(A)
    w = sla.eigvalsh(G)
    return np.sqrt(np.clip(w[::-1], 0.0, None)), G, left


def top_vectors(A, G, left, nvec, need_left, need_right):
    """Leading nvec singular vectors of A from its Gram matrix G."""
    n = G.shape[0]
    w, V = sla.eigh(G, subset_by_index=[n - nvec, n - 1])
    w = w[::-1]
    V = np.ascontiguousarray(V[:, ::-1])
    s = np.sqrt(np.clip(w, 0.0, None))
    U = Vr = None
    if left:
        U = V
        if need_right:
            Vr = (A.T @ V) / s
    else:
        Vr = V
        if need_left:
            U = (A @ V) / s
    return s, U, Vr


def count_and_basis(A, thr, need_left, need_right, extra=0):
    """Number of singular values of A above thr and the leading max(count + extra, 1) vectors."""
    G, left = gram_small(A)
    n = G.shape[0]
    w = sla.eigh(G, eigvals_only=True, subset_by_value=(thr * thr, np.inf))
    cnt = int(w.size)
    nvec = min(max(cnt + extra, 1), n)
    _, U, Vr = top_vectors(A, G, left, nvec, need_left, need_right)
    return cnt, nvec, U, Vr


def project(T, dims, k, Q, R):
    """T_k = (Q kron I_{p_k})^T T_[k] (I_{p_{k+1}} kron R).  Q or R may be None (= 1)."""
    Pl = int(np.prod(dims[:k - 1]))
    Pr = int(np.prod(dims[k + 1:]))
    pk, pk1 = dims[k - 1], dims[k]
    B = T.reshape(Pl, pk * pk1 * Pr)
    s = 1
    if Q is not None:
        B = Q.T @ B
        s = Q.shape[1]
    B = B.reshape(s * pk * pk1, Pr)
    u = 1
    if R is not None:
        B = B @ R
        u = R.shape[1]
    return B.reshape(s * pk, pk1 * u)


def diagnostics(st, dims, k, Q, R):
    """cL, cR and rho = s_r((Q kron I)^T X_[k] (I kron R)) for the true structure st."""
    r = st["rank"]
    if r == 0:
        return float("nan"), float("nan"), float("nan")
    Pl = int(np.prod(dims[:k - 1]))
    Pr = int(np.prod(dims[k + 1:]))
    pk, pk1 = dims[k - 1], dims[k]
    ML = st["U"]
    if Q is not None:
        ML = (Q.T @ ML.reshape(Pl, pk * r)).reshape(Q.shape[1] * pk, r)
    MR = st["V"]
    if R is not None:
        MR = np.einsum("jlr,lb->jbr", MR.reshape(pk1, Pr, r), R).reshape(pk1 * R.shape[1], r)
    sL = np.linalg.svd(ML, compute_uv=False)
    sR = np.linalg.svd(MR, compute_uv=False)
    cL = float(sL[r - 1]) if sL.size >= r else 0.0
    cR = float(sR[r - 1]) if sR.size >= r else 0.0
    sA = np.linalg.svd((ML * st["sv"]) @ MR.T, compute_uv=False)
    rho = float(sA[r - 1]) if sA.size >= r else 0.0
    return cL, cR, rho


# ---------------------------------------------------------------- one replication

def one_rep(cell, seed, return_debug=False):
    """Run every rule on one replication.  Returns one row (dict) per (a, sigma level)."""
    rng = np.random.default_rng(seed)
    dims = tuple(cell["dims"])
    d = len(dims)
    sigma = float(cell["sigma"])
    t = level_t(d, cell["alpha"])
    extra = int(cell.get("extra", 0))
    P = [int(np.prod(dims[:k])) for k in range(1, d)]
    Pp = [int(np.prod(dims[k:])) for k in range(1, d)]
    edge = [math.sqrt(P[i]) + math.sqrt(Pp[i]) + t for i in range(d - 1)]

    cols, kinds = pattern(cell["config"], d, cell.get("nstrong", 2), cell.get("kstar"))
    struct = None
    rtrue = [0] * (d - 1)
    if cols:
        ncol = 1 + max(max(c) for c in cols)
        F = [np.linalg.qr(rng.standard_normal((p, ncol)))[0] for p in dims]
        weights = [cell["S"] if kd == "S" else cell["theta"] for kd in kinds]
        struct = signal_structure(cols, weights, F, dims)
        rtrue = [struct[k]["rank"] for k in range(1, d)]
        X = dense_signal(struct, dims)
    Z = draw_noise(rng, cell.get("noise", "gauss"), dims)
    W = rng.standard_normal(dims)
    Y = sigma * Z
    if cols:
        Y += X
    del Z

    # --- unsplit data: all singular values of every unfolding
    sv_un, grams = {}, {}
    for k in range(1, d):
        A = Y.reshape(P[k - 1], Pp[k - 1])
        s_all, G, left = svals_all(A)
        sv_un[k] = s_all
        grams[k] = (G, left)
    ksq = most_square_k(dims)
    m_sq, n_sq = min(P[ksq - 1], Pp[ksq - 1]), max(P[ksq - 1], Pp[ksq - 1])
    sig_hat = sigma_hat_from_svals(sv_un[ksq], m_sq, n_sq)
    levels = {"known": sigma, "est": sig_hat}
    modes = list(cell.get("modes", ["known", "est"]))

    r0 = {md: [int(np.sum(sv_un[k] > levels[md] * edge[k - 1])) for k in range(1, d)] for md in modes}

    # --- comparator: projection of the unsplit data onto bases from the same data
    ns = {md: [-1] * (d - 1) for md in modes}
    if cell.get("nosplit", True):
        nmax = {k: min(max(max(r0[md][k - 1] for md in modes) + extra, 1), grams[k][0].shape[0]) for k in range(1, d)}
        Un, Vn = {}, {}
        for j in range(1, d):
            A = Y.reshape(P[j - 1], Pp[j - 1])
            _, Un[j], Vn[j] = top_vectors(A, grams[j][0], grams[j][1], nmax[j], j <= d - 2, j >= 2)
        for md in modes:
            sig = levels[md]
            for k in range(1, d):
                Q = Un[k - 1][:, :max(r0[md][k - 2] + extra, 1)] if k >= 2 else None
                R = Vn[k + 1][:, :max(r0[md][k] + extra, 1)] if k <= d - 2 else None
                Tk = project(Y, dims, k, Q, R)
                sv = np.linalg.svd(Tk, compute_uv=False)
                thr = sig * (math.sqrt(Tk.shape[0]) + math.sqrt(Tk.shape[1]) + t)
                ns[md][k - 1] = int(np.sum(sv > thr))
        del Un, Vn
    del grams

    rows = []
    debug = {}
    want_diag = bool(cell.get("diag", True)) and struct is not None
    for a in cell["a_list"]:
        for md in modes:
            sig = levels[md]
            sig1 = sig * math.sqrt(1.0 + a * a)
            sig2 = sig * math.sqrt(1.0 + 1.0 / (a * a))
            Y1 = Y + (a * sig) * W
            Y2 = Y - (sig / a) * W
            U1, V1, cnt = {}, {}, {}
            for j in range(1, d):
                A = Y1.reshape(P[j - 1], Pp[j - 1])
                cnt[j], _, U1[j], V1[j] = count_and_basis(A, sig1 * edge[j - 1], j <= d - 2, j >= 2, extra)
            del Y1
            rp, sk, uk, cc, rho = [], [], [], [], []
            for k in range(1, d):
                Q = U1[k - 1] if k >= 2 else None
                R = V1[k + 1] if k <= d - 2 else None
                Tk = project(Y2, dims, k, Q, R)
                sv = np.linalg.svd(Tk, compute_uv=False)
                thr = sig2 * (math.sqrt(Tk.shape[0]) + math.sqrt(Tk.shape[1]) + t)
                rp.append(int(np.sum(sv > thr)))
                sk.append(Q.shape[1] if Q is not None else 1)
                uk.append(R.shape[1] if R is not None else 1)
                if want_diag:
                    cL, cR, rh = diagnostics(struct[k], dims, k, Q, R)
                    cc.append(cL * cR)
                    rho.append(rh)
                else:
                    cc.append(float("nan"))
                    rho.append(float("nan"))
                if return_debug:
                    debug[(a, md, k)] = dict(Q=Q, R=R, T=Tk, sv=sv, thr=thr)
            del Y2
            row = dict(a=a, mode=md, sigma_hat=sig_hat)
            for i in range(K_MAX):
                ok = i < d - 1
                row["rtrue_%d" % (i + 1)] = rtrue[i] if ok else ""
                row["r0_%d" % (i + 1)] = r0[md][i] if ok else ""
                row["rp_%d" % (i + 1)] = rp[i] if ok else ""
                row["ns_%d" % (i + 1)] = ns[md][i] if ok else ""
                row["s_%d" % (i + 1)] = sk[i] if ok else ""
                row["u_%d" % (i + 1)] = uk[i] if ok else ""
                row["cLcR_%d" % (i + 1)] = ("%.5g" % cc[i]) if ok else ""
                row["rho_%d" % (i + 1)] = ("%.6g" % rho[i]) if ok else ""
            rows.append(row)
    if return_debug:
        debug.update(Y=Y, W=W, struct=struct, sv_un=sv_un, sig_hat=sig_hat, t=t, dims=dims)
        return rows, debug
    return rows


ROW_FIELDS = (["a", "mode", "sigma_hat"]
              + [f % (i + 1) for i in range(K_MAX)
                 for f in ("rtrue_%d", "r0_%d", "rp_%d", "ns_%d", "s_%d", "u_%d", "cLcR_%d", "rho_%d")])
