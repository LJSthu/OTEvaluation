# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = ["numpy==2.2.2", "torch==2.5.1", "matplotlib==3.10.0"]
# [tool.uv]
# exclude-newer = "2025-01-22T09:58:24Z"
# ///
"""Reproduce Figures 2–5 of Stability Evaluation via Distributional Perturbation Analysis."""

import argparse
import csv
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import zip_longest
from multiprocessing import get_context
from pathlib import Path

from experiments import CURVES, curve, gaussian_figure

ROOT = Path(__file__).resolve().parent


def write_csv(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def figure5(out, version, results):
    from plots import convergence

    traces = {key: results[key][0] for key in CURVES}
    convergence(out, version, traces)
    write_csv(out / "figure5.csv", [results[k][1] for k in CURVES])
    with (out / "figure5_traces.csv").open("w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["step", *traces])
        for i, row in enumerate(zip_longest(*traces.values(), fillvalue="")):
            writer.writerow([i, *row])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--version",
        choices=["both", "original", "corrected", "paired"],
        default="both",
        help="paired runs the corrected solver with original settings",
    )
    parser.add_argument("--figures", type=int, choices=[2, 3, 4, 5], nargs="+", default=[2, 3, 4, 5])
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    parser.add_argument(
        "--jobs", type=int, default=min(4, os.cpu_count() or 1), help="parallel Figure 5 fits"
    )
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    os.environ["MPLBACKEND"] = "Agg"
    versions = ["original", "corrected"] if args.version == "both" else [args.version]
    for version in versions:
        (args.out / version).mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(
        max_workers=min(8 * len(versions), args.jobs), mp_context=get_context("spawn")
    ) as pool:
        tasks = {}
        if 5 in args.figures:
            print(
                "Figure 5 trains eight models per version on CPU. This can take several minutes.",
                flush=True,
            )
            for version in versions:
                for key in CURVES:
                    tasks[pool.submit(curve, version, key)] = (version, key)
        for version in versions:
            for fig in sorted(set(args.figures) - {5}):
                from plots import gaussian

                print(f"Drawing {version} figure {fig}", flush=True)
                data, rows = gaussian_figure(version, fig)
                gaussian(args.out / version, version, fig, *data)
                write_csv(args.out / version / f"figure{fig}.csv", rows)
        completed = {version: {} for version in versions}
        for i, future in enumerate(as_completed(tasks), 1):
            version, key = tasks[future]
            completed[version][key] = future.result()
            print(f"Figure 5  [{i}/{len(tasks)}]  {version}  {key}", flush=True)
            if len(completed[version]) == len(CURVES):
                figure5(args.out / version, version, completed[version])
    print(f"Figures and tables saved in {args.out.resolve()}")


if __name__ == "__main__":
    main()
