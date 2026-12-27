import json
import xml.etree.ElementTree as ET
from zipfile import ZipFile

from scripts.export_metrics_csv import export
from scripts.package_models import package, verify
from scripts.plot_results import plot


def test_handover_exports_use_saved_run_files(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    from pathlib import Path
    run = Path("artifacts/run")
    run.mkdir(parents=True)
    metrics = {"pr_auc": 0.5, "roc_auc": 0.7, "threshold": 0.4,
               "precision": 0.5, "recall": 0.5, "f1": 0.5,
               "confusion_tn_fp_fn_tp": [4, 1, 1, 1],
               "pooled_at_k": {"k": 2, "precision_at_k": 0.5, "recall_at_k": 0.5}}
    (run / "results.json").write_text(json.dumps({"results": {"logreg_local_0": metrics}}))
    (run / "logreg_local_0.joblib").write_bytes(b"fixture checkpoint")
    (run / "logreg_local_0_scores.npz").write_bytes(b"fixture scores")
    assert package([run], "bundle.zip") == 3
    assert verify("bundle.zip") == 3
    with ZipFile("bundle.zip") as bundle:
        assert "artifacts/run/logreg_local_0.joblib" in bundle.namelist()
    export([run], "metrics.csv")
    assert "logreg_local_0" in Path("metrics.csv").read_text()
    plot([run], "figure.svg")
    ET.parse("figure.svg")
