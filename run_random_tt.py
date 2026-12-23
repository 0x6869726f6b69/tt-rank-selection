"""Run the blocks.  Resumable: finished chunks are skipped.

  python run_random_tt.py --block E2,E3a,E3c,E3b --procs 8 --out DIR     (one BLAS thread per process)
  python run_random_tt.py --block E1 --procs 1 --threads 0 --out DIR     (one process, all cores)
"""
import argparse
import os
import sys

ap = argparse.ArgumentParser()
ap.add_argument("--block", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--procs", type=int, default=os.cpu_count() or 2)
ap.add_argument("--threads", type=int, default=1, help="BLAS threads per process, 0 = all cores")
ap.add_argument("--limit-reps", type=int, default=0, help="self-test: only the first replications")
if __name__ == "__main__":
    ARGS = ap.parse_args()
    if ARGS.threads:
        for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
            os.environ[v] = str(ARGS.threads)

import csv
import json
import multiprocessing as mp
import time
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import random_tt


def job(args):
    path, c, start, end = args
    t0 = time.perf_counter()
    try:
        rows = [row for rep in range(start, end) for row in random_tt.one_rep(c, rep)]
        for attempt in range(6):  # a network drive can fail transiently
            try:
                with open(path + ".part", "w", encoding="utf-8", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=random_tt.FIELDS)
                    w.writeheader()
                    w.writerows(rows)
                os.replace(path + ".part", path)
                break
            except OSError:
                if attempt == 5:
                    raise
                time.sleep(10.0)
        return end - start, time.perf_counter() - t0, ""
    except Exception:
        return 0, time.perf_counter() - t0, traceback.format_exc()


def main(args):
    e1 = "d8p11"
    cfg = os.path.join(args.out, "e1_config.json")
    if os.path.exists(cfg):
        with open(cfg, encoding="utf-8") as f:
            e1 = json.load(f)["choice"]
    n_err = 0
    for block in args.block.split(","):
        d = os.path.join(args.out, block)
        os.makedirs(d, exist_ok=True)
        todo = []
        for c in random_tt.cells_for(block, e1):
            n = min(c["nrep"], args.limit_reps) if args.limit_reps else c["nrep"]
            for s in range(0, n, c["chunk"]):
                path = os.path.join(d, "cell%03d_rep%05d.csv" % (c["cell"], s))
                if not os.path.exists(path):
                    todo.append((path, c, s, min(s + c["chunk"], n)))
        print("block %s: %d chunks to run, %d procs%s" % (block, len(todo), args.procs, " (%s)" % e1 if block == "E1" else ""), flush=True)
        t0, done = time.perf_counter(), 0
        if args.procs == 1:
            it, pool = map(job, todo), None
        else:
            pool = mp.Pool(args.procs)
            it = pool.imap_unordered(job, todo)
        for i, (n, sec, err) in enumerate(it, 1):
            done += n
            if err:
                n_err += 1
                print("ERROR " + err, flush=True)
            if i % max(1, len(todo) // 20) == 0 or i == len(todo):
                el = time.perf_counter() - t0
                print("  %s: %d/%d chunks, %d reps, elapsed %.0f s, eta %.0f s" % (block, i, len(todo), done, el, el / i * (len(todo) - i)), flush=True)
        if pool:
            pool.close()
            pool.join()
    print("ALL DONE: %d errors" % n_err, flush=True)
    return n_err


if __name__ == "__main__":
    sys.exit(1 if main(ARGS) else 0)
