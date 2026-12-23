"""Run blocks (or one shard of them) with a process pool.  Resumable.

  python run.py --design sweeps --block A2 --out raw/sweeps
  python run.py --design map --block ALL --shard 0 --nshards 2 --out raw/map
  python run.py --design sweeps --block ALL --dry-run --out x

--design is sweeps (design_sweeps.py) or map (design_map.py).  --block takes one name, a
comma separated list, or ALL.  One csv per chunk of replications is written to
<out>/<block>/, and finished chunks are skipped on restart.  Seeds depend only on
(block, cell, replication), so the result does not depend on the number of processes, the
chunking or the sharding.
"""
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse
import csv
import importlib
import json
import multiprocessing as mp
import sys
import time
import traceback

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ttrank

# worker processes read the name from the environment
if "--design" in sys.argv:
    os.environ["TT_DESIGN"] = sys.argv[sys.argv.index("--design") + 1]
design = importlib.import_module("design_" + os.environ.get("TT_DESIGN", "sweeps"))


def chunk_list(block):
    """All chunks of a block in a fixed order: (index, cell, rep_start, rep_end)."""
    out = []
    for cell in design.cells_for(block):
        for start in range(0, cell["nrep"], cell["chunk"]):
            out.append((len(out), cell, start, min(start + cell["chunk"], cell["nrep"])))
    return out


def chunk_path(out_dir, block, cell, start):
    return os.path.join(out_dir, block, "cell%04d_rep%06d.csv" % (cell["cell"], start))


def run_chunk(args):
    out_dir, block, cell, start, end = args
    path = chunk_path(out_dir, block, cell, start)
    t0 = time.perf_counter()
    try:
        rows = []
        code = design.BLOCK_CODE[block]
        for rep in range(start, end):
            seed = np.random.SeedSequence(design.BASE_SEED, spawn_key=(code, cell["cell"], rep))
            head = dict(block=block, cell=cell["cell"], config=cell["config"], d=cell["d"], p=cell["p"],
                        nstrong=cell["nstrong"], S=cell["S"], theta=cell["theta"], noise=cell["noise"],
                        extra=cell["extra"], rep=rep)
            for row in ttrank.one_rep(cell, seed):
                row["sigma_hat"] = "%.8g" % row["sigma_hat"]
                rows.append({**head, **row})
        tmp = path + ".part"
        for attempt in range(6):
            # a network drive can fail transiently: retry
            try:
                with open(tmp, "w", encoding="utf-8", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=design.CELL_FIELDS + ttrank.ROW_FIELDS)
                    w.writeheader()
                    w.writerows(rows)
                os.replace(tmp, path)
                break
            except OSError:
                if attempt == 5:
                    raise
                time.sleep(10.0)
        return end - start, time.perf_counter() - t0, ""
    except Exception:
        return 0, time.perf_counter() - t0, "%s: %s" % (os.path.basename(path), traceback.format_exc())


def est_core_hours(chunks):
    return sum((c[3] - c[2]) * design.EST_SEC.get((c[1]["d"], c[1]["p"]), 0.2) for c in chunks) / 3600.0


def run_block(block, args):
    chunks = [c for c in chunk_list(block) if c[0] % args.nshards == args.shard]
    if args.limit_reps:
        # self-test: only the first replications of the first chunk of every cell
        chunks = [(c[0], c[1], c[2], min(c[3], c[2] + args.limit_reps)) for c in chunks if c[2] == 0]
    total_reps = sum(c[3] - c[2] for c in chunks)
    if args.dry_run:
        print("block %-3s shard %d/%d: %4d cells, %5d chunks, %7d reps, about %6.2f core-hours"
              % (block, args.shard, args.nshards, len(set(c[1]["cell"] for c in chunks)), len(chunks),
                 total_reps, est_core_hours(chunks)), flush=True)
        return total_reps, est_core_hours(chunks), 0
    os.makedirs(os.path.join(args.out, block), exist_ok=True)
    todo = [(args.out, block, c[1], c[2], c[3]) for c in chunks
            if not os.path.exists(chunk_path(args.out, block, c[1], c[2]))]
    todo_reps = sum(c[4] - c[3] for c in todo)
    print("block %s shard %d/%d: %d chunks (%d reps), %d chunks (%d reps) to run, %d procs"
          % (block, args.shard, args.nshards, len(chunks), total_reps, len(todo), todo_reps, args.procs),
          flush=True)
    if not todo:
        return total_reps, 0.0, 0
    t0 = time.perf_counter()
    done_reps, cpu, errors = 0, 0.0, []
    status_path = os.path.join(args.out, block, "status_shard%d.json" % args.shard)
    with mp.Pool(args.procs) as pool:
        for i, (n, sec, err) in enumerate(pool.imap_unordered(run_chunk, todo), 1):
            done_reps += n
            cpu += sec
            if err:
                errors.append(err)
                print("ERROR in chunk " + err, flush=True)
            el = time.perf_counter() - t0
            eta = el * (todo_reps - done_reps) / max(done_reps, 1)
            if i % max(1, len(todo) // 40) == 0 or i == len(todo):
                print("  %s: %d/%d chunks, %d/%d reps, elapsed %.0f s, eta %.0f s, %.3f cpu-s/rep"
                      % (block, i, len(todo), done_reps, todo_reps, el, eta, cpu / max(done_reps, 1)), flush=True)
                with open(status_path, "w", encoding="utf-8") as f:
                    json.dump(dict(block=block, shard=args.shard, nshards=args.nshards,
                                   chunks_done=i, chunks_todo=len(todo), reps_done=done_reps,
                                   reps_todo=todo_reps, elapsed_s=el, errors=len(errors),
                                   cpu_s_per_rep=cpu / max(done_reps, 1)), f)
    print("block %s done in %.0f s, %d errors" % (block, time.perf_counter() - t0, len(errors)), flush=True)
    return total_reps, 0.0, len(errors)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--design", choices=["sweeps", "map"], required=True)
    ap.add_argument("--block", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--procs", type=int, default=os.cpu_count() or 2)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--limit-reps", type=int, default=0)
    args = ap.parse_args()
    blocks = design.RUN_ORDER if args.block == "ALL" else args.block.split(",")
    t0 = time.perf_counter()
    reps, hours, errors = 0, 0.0, 0
    for block in blocks:
        r, h, e = run_block(block, args)
        reps += r
        hours += h
        errors += e
    if args.dry_run:
        print("total: %d reps, about %.1f core-hours" % (reps, hours), flush=True)
    else:
        print("ALL DONE: %d reps in this shard, %.0f s, %d errors" % (reps, time.perf_counter() - t0, errors), flush=True)


if __name__ == "__main__":
    main()
