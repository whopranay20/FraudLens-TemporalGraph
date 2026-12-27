"""Package the locally trained checkpoints and their inference score arrays."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def add_file(archive, path, name):
    info = ZipInfo(name, date_time=(2020, 1, 1, 0, 0, 0))
    info.compress_type = ZIP_DEFLATED
    with Path(path).open("rb") as source, archive.open(info, "w") as target:
        shutil.copyfileobj(source, target)


def package(runs, output):
    files = {}
    for folder in map(Path, runs):
        report = folder / "results.json"
        results = json.loads(report.read_text(encoding="utf-8"))["results"]
        files[report.as_posix()] = report
        for stem in results:
            checkpoint = folder / (stem + ".pt")
            if not checkpoint.exists():
                checkpoint = folder / (stem + ".joblib")
            scores = folder / (stem + "_scores.npz")
            for path in (checkpoint, scores):
                if not path.is_file():
                    raise FileNotFoundError(path)
                files[path.as_posix()] = path
    if not files:
        raise ValueError("No model runs supplied")
    manifest = {name: {"sha256": digest(path), "bytes": path.stat().st_size}
                for name, path in sorted(files.items())}
    with ZipFile(output, "x", compression=ZIP_DEFLATED) as archive:
        for name, path in sorted(files.items()):
            add_file(archive, path, name)
        archive.writestr("bundle_manifest.json", json.dumps(manifest, indent=2))
        archive.writestr("BUNDLE_README.txt",
            "Extract into the repository root. Supply the Elliptic CSVs in data/ separately.\n"
            "Verify with python -m scripts.package_models --verify <bundle.zip>.\n")
    return len(files)


def verify(path):
    with ZipFile(path) as archive:
        manifest = json.loads(archive.read("bundle_manifest.json"))
        for name, expected in manifest.items():
            data = archive.read(name)
            if len(data) != expected["bytes"] or hashlib.sha256(data).hexdigest() != expected["sha256"]:
                raise ValueError("Bundle entry differs: " + name)
        return len(manifest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", nargs="+")
    parser.add_argument("--output")
    parser.add_argument("--verify")
    args = parser.parse_args()
    if args.verify:
        print("Verified", verify(args.verify), "bundle entries")
    elif args.runs and args.output:
        print("Packaged", package(args.runs, args.output), "files")
    else:
        parser.error("Use --runs and --output, or --verify")
