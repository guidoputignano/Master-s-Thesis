"""Regenerate everything in results/paper_v2/ (about a minute on eight cores):

    python -m paper_v2.run_all [--processes N] [--parts data compare sensitivity predict retention figures report]"""
import argparse
import json
import os
import time

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")           # parallel over jobs, one thread each
from multiprocessing import Pool               # noqa: E402

from . import compare, data, predict, retention  # noqa: E402

PARTS = ("data", "compare", "sensitivity", "predict", "retention", "figures", "report")


def _round(x):
    if isinstance(x, dict):
        return {str(k): _round(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_round(v) for v in x]
    return float(f"{x:.8g}") if isinstance(x, float) else x


def write(name, d):
    (data.OUT / name).write_text(json.dumps(_round(d), indent=1) + "\n")


def read(name):
    return json.loads((data.OUT / name).read_text())


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--processes", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--parts", nargs="+", choices=PARTS, default=PARTS)
    a = ap.parse_args()
    data.OUT.mkdir(parents=True, exist_ok=True)
    with Pool(a.processes) as pool:
        pmap = lambda f, jobs: pool.map(f, jobs, chunksize=1)
        for part in PARTS:
            if part not in a.parts:
                continue
            t = time.time()
            if part == "data":
                data.write_tables()
            elif part == "compare":
                write("comparison.json", compare.run(pmap))
            elif part == "sensitivity":
                c = read("comparison.json")
                write("sensitivity.json", compare.sensitivity(pmap, [*compare.CORE, *c["steps"]]))
            elif part == "predict":
                write("predictions.json", predict.run(pmap, read("comparison.json")))
            elif part == "retention":
                write("retention.json", retention.results())
            elif part == "figures":
                from . import figures
                figures.main()
            else:
                from . import report
                report.main()
            print(f"{part}: {time.time() - t:.1f} s", flush=True)


if __name__ == "__main__":
    main()
