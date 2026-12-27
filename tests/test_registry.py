import hashlib

from causal_graph.registry import dataset_version, model_record


def test_dataset_fingerprint_is_order_independent():
    assert dataset_version({"a": "1", "b": "2"}) == dataset_version({"b": "2", "a": "1"})
    assert dataset_version({"a": "1"}) != dataset_version({"a": "2"})


def test_model_record_identifies_checkpoint(tmp_path):
    path = tmp_path / "model.pt"
    path.write_bytes(b"example checkpoint")
    record = model_record(path, {"kind": "gat", "seed": 0, "feature_names": ["local_001"]})
    assert record["model_version"] == "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()
    assert record["feature_names"] == ["local_001"]
