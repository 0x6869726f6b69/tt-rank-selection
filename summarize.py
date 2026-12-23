"""Reduce the raw replication logs to one row of counts per setting (the files in data/).

  python summarize.py --study sweeps    --raw raw/sweeps    --out data
  python summarize.py --study map       --raw raw/map       --out data
  python summarize.py --study random_tt --raw raw/random_tt --out data

Rules: r0 = unprojected count, rp = projected count with the split, rs = max(rp, r0) = the
proposed estimate, ns = projected count without the split.  For the sweeps and the map,
exact_* counts replications in which all TT ranks are correct, hit_* those in which the rank
of unfolding k = floor(d/2) is correct, and over_* those in which at least one rank is
overestimated.  For the random TT signals everything refers to unfolding k only.
"""
import argparse
import glob
import os

import pandas as pd

KEYS = ["block", "cell", "config", "d", "p", "S", "theta", "noise", "extra", "a", "mode"]


def sweep_chunk(df):
    d = int(df["d"].iloc[0])
    ks = range(1, d)
    get = lambda s: df[["%s_%d" % (s, k) for k in ks]].to_numpy(dtype=int)
    true, r0, rp, ns = get("rtrue"), get("r0"), get("rp"), get("ns")
    out = df[KEYS].copy()
    out["n"] = 1
    j = d // 2 - 1
    for name, v in (("r0", r0), ("rp", rp), ("rs", r0.clip(min=rp)), ("ns", ns)):
        out["exact_" + name] = (v == true).all(axis=1).astype(int)
        out["hit_" + name] = (v[:, j] == true[:, j]).astype(int)
        out["over_" + name] = (v > true).any(axis=1).astype(int)
    if (ns < 0).all():
        out[["exact_ns", "hit_ns", "over_ns"]] = 0  # not computed in this study
    return out.groupby(KEYS, as_index=False).sum()


def random_chunk(df):
    keys = ["block", "cell", "role", "d", "p", "k", "theta", "t", "a"]
    out = df[keys].copy()
    out["n"] = 1
    for name in ("r0", "rstar"):
        out["hit_" + name] = (df[name] == df["r_k"]).astype(int)
        out["over_" + name] = (df[name] > df["r_k"]).astype(int)
    out["reach_r0"] = (df["r0"] >= df["r_k"]).astype(int)
    return out.groupby(keys, as_index=False).sum()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--study", choices=["sweeps", "map", "random_tt"], required=True)
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    fn = random_chunk if args.study == "random_tt" else sweep_chunk
    parts = []
    for path in sorted(glob.glob(os.path.join(args.raw, "*", "cell*.csv")) + glob.glob(os.path.join(args.raw, "block_*.csv"))):
        df = pd.read_csv(path, encoding="utf-8")
        for _, g in df.groupby("d"):
            parts.append(fn(g))
    if not parts:
        raise SystemExit("no raw files in " + args.raw)
    allp = pd.concat(parts)
    cnt = [c for c in allp.columns if c == "n" or c.split("_")[0] in ("exact", "hit", "over", "reach")]
    keys = [c for c in allp.columns if c not in cnt]
    res = allp.groupby(keys, as_index=False)[cnt].sum().sort_values(["block", "cell", "a"] + (["mode"] if "mode" in keys else []))
    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, "cells_%s.csv" % args.study)
    res.to_csv(path, index=False, encoding="utf-8", lineterminator="\n")
    print("%s: %d settings, %d rows of raw data" % (path, len(res), res["n"].sum()))


if __name__ == "__main__":
    main()
