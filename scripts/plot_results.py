"""Plot mean chronological test PR-AUC from saved run reports."""
import argparse
import html
import json
from collections import defaultdict
from pathlib import Path


def plot(runs, output):
    groups = defaultdict(list)
    for folder in map(Path, runs):
        report = json.loads((folder / "results.json").read_text(encoding="utf-8"))
        for name, result in report["results"].items():
            group, seed = name.rsplit("_", 1)
            if not seed.isdigit():
                raise ValueError("Expected a seed suffix: " + name)
            groups[group].append(result["pr_auc"])
    width, height = 820, 100 + 32 * len(groups)
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}">',
             f'<rect width="{width}" height="{height}" fill="#f4f7f8"/>',
             '<g font-family="Segoe UI,Arial,sans-serif" fill="#183044">',
             '<text x="20" y="30" font-size="20" font-weight="bold">Chronological test PR-AUC</text>',
             '<text x="20" y="51" font-size="12">Mean across saved runs; labels show run count.</text>']
    for i, (name, values) in enumerate(sorted(groups.items())):
        mean, y = sum(values) / len(values), 70 + 32 * i
        parts.extend([f'<text x="20" y="{y+15}" font-size="13">{html.escape(name)}</text>',
                      f'<rect x="205" y="{y}" width="480" height="20" rx="4" fill="#dce6e9"/>',
                      f'<rect x="205" y="{y}" width="{480*mean:.2f}" height="20" rx="4" fill="#177f83"/>',
                      f'<text x="700" y="{y+15}" font-size="12">{mean:.4f} (n={len(values)})</text>'])
    parts.append('</g></svg>')
    target = Path(output)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("\n".join(parts), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    plot(args.runs, args.output)
