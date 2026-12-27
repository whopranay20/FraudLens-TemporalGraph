"""Portable provenance for saved research checkpoints."""
import hashlib
import json
from pathlib import Path

import joblib
import torch


def dataset_version(hashes):
    """Fingerprint the supplied file hashes without implying an official release."""
    payload = json.dumps(hashes, sort_keys=True, separators=(",", ":")).encode()
    return "sha256:" + hashlib.sha256(payload).hexdigest()


def read_metadata(path):
    path = Path(path)
    checkpoint = torch.load(path, weights_only=True) if path.suffix == ".pt" else joblib.load(path)
    return checkpoint["meta"]


def model_record(path, meta):
    """Expose the recorded model contract and a fingerprint of its checkpoint."""
    with Path(path).open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    fields = ("kind", "seed", "feature_set", "n_features", "feature_names", "split",
              "config", "epochs", "versions", "data_sha256", "edge_direction")
    return {**{key: meta[key] for key in fields if key in meta},
            "model_version": "sha256:" + digest}
