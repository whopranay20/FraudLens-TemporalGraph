"""Export portable provenance for locally supplied, trusted research checkpoints."""
import argparse
import json
from pathlib import Path

from causal_graph.registry import model_record, read_metadata


def export(runs, output):
    records = {}
    for folder in map(Path, runs):
        report = json.loads((folder / "results.json").read_text(encoding="utf-8"))
        for stem in report["results"]:
            if stem in records:
                raise ValueError("Duplicate model: " + stem)
            path = folder / (stem + ".pt")
            if not path.exists():
                path = folder / (stem + ".joblib")
            meta = read_metadata(path)
            if meta["data_sha256"] != report["data"]["sha256"]:
                raise ValueError("Dataset fingerprint mismatch: " + stem)
            records[stem] = {"checkpoint": path.as_posix(), **model_record(path, meta)}
    Path(output).write_text(json.dumps(records, indent=2), encoding="utf-8")
    return len(records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    print("Exported", export(args.runs, args.output), "model records")
