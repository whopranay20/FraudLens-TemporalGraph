"""Export one row per saved chronological run for handover."""
import argparse
import csv
import json
from pathlib import Path

FIELDS = ["run", "seed", "threshold", "pr_auc", "roc_auc", "precision", "recall", "f1",
          "tn", "fp", "fn", "tp", "brier_platt", "ece_platt", "k", "precision_at_k", "recall_at_k"]


def export(runs, output):
    with Path(output).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        for folder in map(Path, runs):
            report = json.loads((folder / "results.json").read_text(encoding="utf-8"))
            for name, metrics in report["results"].items():
                tn, fp, fn, tp = metrics["confusion_tn_fp_fn_tp"]
                calibration = metrics.get("calibration", {}).get("platt", {})
                at_k = metrics["pooled_at_k"]
                row = {key: metrics.get(key) for key in FIELDS if key in metrics}
                row.update(run=name, seed=int(name.rsplit("_", 1)[1]), tn=tn, fp=fp, fn=fn, tp=tp,
                           brier_platt=calibration.get("brier"), ece_platt=calibration.get("ece_width"),
                           k=at_k["k"], precision_at_k=at_k["precision_at_k"], recall_at_k=at_k["recall_at_k"])
                writer.writerow(row)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    export(args.runs, args.output)
