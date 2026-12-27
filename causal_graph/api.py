"""Local research API backed by saved checkpoints and investigation records."""
import json
import os
from threading import Lock
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from sqlalchemy import Column, Integer, MetaData, String, Table, Text, create_engine, inspect, select
import joblib

from .data import FILES, N_LOCAL, load
from .registry import dataset_version, read_metadata, model_record
from .models import induced_graph, predict
from .temporal import MODES, predict_temporal
from .metrics import platt, disagreement_cutoff
from .explanations import graph_sensitivity


class PredictionRequest(BaseModel):
    transaction_id: int
    model: str


class InvestigationRequest(PredictionRequest):
    decision: str = Field(default="pending", pattern="^(pending|reviewed|escalated)$")
    notes: str = Field(default="", max_length=2000)


class Store:
    def __init__(self, url):
        self.engine = create_engine(url)
        self.meta = MetaData()
        self.table = Table("investigations", self.meta,
                           Column("id", Integer, primary_key=True),
                           Column("transaction_id", String, nullable=False),
                           Column("model", String, nullable=False),
                           Column("decision", String, nullable=False),
                           Column("notes", Text, nullable=False),
                           Column("created_at", String, nullable=False),
                           Column("evidence", Text, nullable=False))
        self.migrations = Table("schema_migrations", self.meta,
                                Column("version", Integer, primary_key=True),
                                Column("applied_at", String, nullable=False))
        self.meta.create_all(self.engine)
        # Adopt the original v1 table without changing existing review records.
        columns = {column["name"] for column in inspect(self.engine).get_columns("investigations")}
        if columns != set(self.table.columns.keys()):
            raise RuntimeError("Investigation schema differs from version 1")
        with self.engine.begin() as conn:
            versions = set(conn.execute(select(self.migrations.c.version)).scalars())
            if versions - {1}:
                raise RuntimeError("Database schema is newer than this application")
            if 1 not in versions:
                conn.execute(self.migrations.insert().values(
                    version=1, applied_at=datetime.now(timezone.utc).isoformat()))

    def add(self, request, evidence):
        row = {**request.model_dump(), "created_at": datetime.now(timezone.utc).isoformat(),
               "evidence": json.dumps(evidence)}
        row["transaction_id"] = str(row["transaction_id"])
        with self.engine.begin() as conn:
            result = conn.execute(self.table.insert().values(**row))
            row["id"] = result.inserted_primary_key[0]
        return {**row, "evidence": evidence}

    def list(self):
        with self.engine.connect() as conn:
            rows = conn.execute(select(self.table).order_by(self.table.c.id.desc()).limit(100)).mappings()
            return [{**dict(row), "evidence": json.loads(row["evidence"])} for row in rows]


class Service:
    def __init__(self, data, runs, database):
        self.d = load(data)
        self.ids = pd.read_csv(Path(data) / FILES[0], header=None, usecols=[0]).iloc[:, 0].to_numpy()
        self.positions = {int(v): i for i, v in enumerate(self.ids)}
        self.models = {}
        self.model_metadata = {}
        self.dataset_version = dataset_version(self.d["report"]["sha256"])
        self.disagreement = {}
        self.disagreement_thresholds = {}
        self.reports = []
        for folder in map(Path, runs):
            report = json.loads((folder / "results.json").read_text(encoding="utf-8"))
            if report["data"]["sha256"] != self.d["report"]["sha256"]:
                raise ValueError("model data hashes differ")
            self.reports.append(report["results"])
            for stem in report["results"]:
                path = folder / f"{stem}.pt"
                if not path.exists():
                    path = folder / f"{stem}.joblib"
                self.models[stem] = path
        groups = {}
        for stem, path in self.models.items():
            meta = read_metadata(path)
            self.model_metadata[stem] = model_record(path, meta)
            if meta["calibrator"]:
                with np.load(path.parent / f"{stem}_scores.npz") as saved:
                    prob = platt(saved["score"], meta["calibrator"])
                groups.setdefault((meta["kind"], meta["feature_set"]), []).append((stem, prob))
        for group in groups.values():
            if len(group) > 1:
                probabilities = np.stack([p for _, p in group])
                spread = np.std(probabilities, axis=0)
                cutoff = disagreement_cutoff(probabilities, self.d["masks"]["val"])
                for stem, _ in group:
                    self.disagreement[stem] = spread
                    self.disagreement_thresholds[stem] = cutoff
        self.store = Store(database)

    def index(self, tx):
        if tx not in self.positions:
            raise HTTPException(404, "Transaction not found")
        return self.positions[tx]

    def prediction(self, tx, model):
        i = self.index(tx)
        if model not in self.models:
            raise HTTPException(404, "Model not found")
        step = int(self.d["t"][i])
        keep = self.d["t"] == step
        raw, edges = induced_graph(self.d["raw"], self.d["edges"], keep)
        local = int(keep[:i].sum())
        path = self.models[model]
        if model.rsplit("_", 2)[0] in MODES:
            result = predict_temporal(path, raw, edges, self.d["t"][keep],
                                      self.d["raw"], self.d["t"])
        else:
            result = predict(path, raw, edges)
        probability = result["probability"]
        return {"transaction_id": tx, "step": step, "model": model,
                "dataset": "Elliptic Bitcoin", "dataset_version": self.dataset_version,
                "model_version": self.model_metadata[model]["model_version"],
                "score": float(result["score"][local]),
                "fraud_probability": float(probability[local]) if probability is not None else None,
                "anomaly_score": float(result["score"][local]) if probability is None else None,
                "uncertainty": float(self.disagreement[model][i]) if model in self.disagreement else None,
                "uncertainty_method": "seed probability standard deviation" if model in self.disagreement else None,
                "uncertainty_review": (bool(self.disagreement[model][i] > self.disagreement_thresholds[model])
                                       if model in self.disagreement else None),
                "uncertainty_cutoff": self.disagreement_thresholds.get(model),
                "review_flag": bool(result["flagged"][local]),
                "timestamp": datetime.now(timezone.utc).isoformat()}

    def graph(self, tx, limit):
        i = self.index(tx)
        edges = self.d["edges"]
        selected = np.flatnonzero((edges[0] == i) | (edges[1] == i))[:limit]
        pairs = edges[:, selected].T
        nodes = [i] + sorted({int(n) for pair in pairs for n in pair} - {i})
        return {"nodes": [{"id": int(self.ids[n]), "step": int(self.d["t"][n])} for n in nodes],
                "edges": [{"source": int(self.ids[a]), "target": int(self.ids[b])} for a, b in pairs]}


def create_app(service=None):
    app = FastAPI(title="CAUSAL-GRAPH research API")
    initialization = Lock()

    def current():
        nonlocal service
        with initialization:
            if service is None:
                runs = os.getenv("CG_RUNS", "artifacts/final_tabular,artifacts/final_verification,artifacts/portfolio/advanced").split(",")
                service = Service(os.getenv("CG_DATA", "data"), runs,
                                  os.getenv("CG_DATABASE", "sqlite:///investigations.db"))
        return service

    @app.get("/health")
    def health():
        s = current()
        return {"status": "ready", "models": len(s.models)}

    @app.get("/api/v1/models")
    def models():
        s = current()
        return {"models": list(s.models), "model_metadata": s.model_metadata}

    @app.get("/api/v1/metrics")
    def metrics():
        s = current()
        return {"runs": s.reports, "dataset": s.d["report"], "dataset_version": s.dataset_version}

    @app.get("/api/v1/transactions/{tx}")
    def transaction(tx: int):
        s = current()
        i = s.index(tx)
        width = s.d["raw"].shape[1]
        names = [f"local_{j+1:03}" for j in range(min(N_LOCAL, width))]
        names += [f"agg_{j+1:03}" for j in range(max(0, width - N_LOCAL))]
        return {"transaction_id": tx, "step": int(s.d["t"][i]),
                "dataset": "Elliptic Bitcoin", "dataset_version": s.dataset_version,
                "feature_names": names, "features": s.d["raw"][i].tolist()}

    @app.get("/api/v1/transactions/{tx}/graph")
    def graph(tx: int, limit: int = 20):
        if not 1 <= limit <= 100:
            raise HTTPException(422, "limit must be between 1 and 100")
        return current().graph(tx, limit)

    @app.get("/api/v1/transactions/{tx}/explain")
    def explain(tx: int, model: str):
        s = current()
        prediction = s.prediction(tx, model)
        attribution = None
        if model.startswith(("logreg_", "xgboost_")):
            import shap
            ck = joblib.load(s.models[model])
            meta = ck["meta"]
            i, n = s.index(tx), meta["n_features"]
            x = ((s.d["raw"][i:i+1, :n] - np.array(meta["scaler_mean"])) /
                 np.array(meta["scaler_std"]))
            explainer = (shap.LinearExplainer(ck["model"], np.zeros((1, n)))
                         if model.startswith("logreg_") else shap.TreeExplainer(ck["model"]))
            values = np.asarray(explainer.shap_values(x))[0]
            top = np.argsort(-np.abs(values))[:10]
            attribution = {"space": "standardized features, log odds",
                           "base_value": float(explainer.expected_value),
                           "features": [{"name": meta["feature_names"][j], "shap": float(values[j])} for j in top]}
        elif model.startswith(("graphsage_", "gat_", "graph_only_", "fusion_")):
            i = s.index(tx)
            keep = s.d["t"] == s.d["t"][i]
            raw, edges = induced_graph(s.d["raw"], s.d["edges"], keep)
            attribution = graph_sensitivity(s.models[model], raw, edges, s.d["t"][keep],
                                            s.d["raw"], s.d["t"], s.ids[keep], int(keep[:i].sum()))
        return {"prediction": prediction, "attribution": attribution, "neighbours": s.graph(tx, 20),
                "interpretation": "Observed edge context for human review; no causal attribution."}

    @app.post("/api/v1/predict")
    def predict_request(request: PredictionRequest):
        return current().prediction(request.transaction_id, request.model)

    @app.get("/api/v1/investigations")
    def investigations():
        return current().store.list()

    @app.post("/api/v1/investigate")
    def investigate(request: InvestigationRequest):
        s = current()
        evidence = explain(request.transaction_id, request.model)
        prediction = evidence["prediction"]
        state = "flagged for human review" if prediction["review_flag"] else "not flagged at the selected threshold"
        evidence["transaction_id"] = request.transaction_id
        evidence["summary"] = (f"Transaction {request.transaction_id} at step {prediction['step']} "
                               f"was {state} by {request.model}. "
                               f"{len(evidence['neighbours']['edges'])} observed edges are shown.")
        return s.store.add(request, evidence)

    frontend = Path("frontend/dist")
    if frontend.is_dir():
        app.mount("/", StaticFiles(directory=frontend, html=True), name="dashboard")
    return app


app = create_app()
