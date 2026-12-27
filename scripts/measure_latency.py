"""Measure local checkpoint-load plus inference latency on real data."""
import argparse
import json
import os
import platform
import time
from pathlib import Path

import numpy as np

from causal_graph.data import load
from causal_graph.models import induced_graph, predict


def measure(path, raw, edges, repeats):
    predict(path, raw, edges)
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        predict(path, raw, edges)
        times.append((time.perf_counter() - start) * 1000)
    return {"batch_nodes": len(raw), "repeats": repeats,
            "median_ms": float(np.median(times)), "samples_ms": times}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--checkpoints", nargs="+", required=True)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--out")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    d = load(args.data)
    step = int(d["t"][d["masks"]["test"]].min())
    x_step, e_step = induced_graph(d["raw"], d["edges"], d["t"] == step)
    i = int(np.flatnonzero(d["masks"]["test"])[0])
    results = {}
    for path in args.checkpoints:
        graph = path.endswith(".pt")
        x, edges = (x_step, e_step) if graph else (d["raw"][i:i+1], None)
        results[path] = measure(path, x, edges, args.repeats)
    report = json.dumps({"platform": platform.platform(), "processor": platform.processor(),
                         "logical_cpus": os.cpu_count(), "omp_threads": os.getenv("OMP_NUM_THREADS"),
                         "method": "one warmup, then checkpoint load, preprocessing and prediction",
                         "graph_step": step, "results": results}, indent=2)
    if args.out:
        Path(args.out).write_text(report, encoding="utf-8")
    print(report)
