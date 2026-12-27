from pathlib import Path
import tempfile
import unittest

from fastapi.testclient import TestClient
from causal_graph.api import Service, create_app


@unittest.skipUnless(Path("artifacts/portfolio/advanced/results.json").exists() and
                     Path("data/elliptic_txs_features.csv").exists(), "real artifacts not available")
class ApiIntegrationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.service = Service("data", ["artifacts/final_tabular", "artifacts/final_verification",
                                       "artifacts/portfolio/advanced"],
                              "sqlite:///" + str(Path(cls.tmp.name) / "reviews.db"))
        cls.client = TestClient(create_app(cls.service))

    @classmethod
    def tearDownClass(cls):
        cls.client.close()
        cls.service.store.engine.dispose()
        cls.tmp.cleanup()

    def test_prediction_graph_and_review(self):
        tx = int(self.service.ids[self.service.d["masks"]["test"].nonzero()[0][0]])
        model = "fusion_local_0"
        self.assertEqual(self.client.get("/health").status_code, 200)
        model_info = self.client.get("/api/v1/models").json()
        self.assertIn(model, model_info["models"])
        self.assertTrue(model_info["model_metadata"][model]["model_version"].startswith("sha256:"))
        self.assertEqual(model_info["model_metadata"][model]["split"]["val_end"], 34)
        self.assertIn("dataset", self.client.get("/api/v1/metrics").json())
        response = self.client.post("/api/v1/predict", json={"transaction_id": tx, "model": model})
        self.assertEqual(response.status_code, 200)
        pred = response.json()
        self.assertEqual(pred["transaction_id"], tx)
        self.assertTrue(0 <= pred["fraud_probability"] <= 1)
        self.assertEqual(pred["model_version"], model_info["model_metadata"][model]["model_version"])
        self.assertTrue(pred["dataset_version"].startswith("sha256:"))
        self.assertIsNotNone(pred["uncertainty"])
        self.assertIsInstance(pred["uncertainty_review"], bool)
        graph = self.client.get(f"/api/v1/transactions/{tx}/graph?limit=3").json()
        self.assertLessEqual(len(graph["edges"]), 3)
        self.assertEqual(self.client.get(f"/api/v1/transactions/{tx}/graph?limit=101").status_code, 422)
        explain = self.client.get(f"/api/v1/transactions/{tx}/explain?model=logreg_local_0")
        self.assertEqual(explain.status_code, 200)
        self.assertTrue(explain.json()["attribution"]["features"])
        tree = self.client.get(f"/api/v1/transactions/{tx}/explain?model=xgboost_local_0")
        self.assertEqual(tree.status_code, 200)
        self.assertTrue(tree.json()["attribution"]["features"])
        graph_explain = self.client.get(f"/api/v1/transactions/{tx}/explain?model=fusion_local_0")
        self.assertEqual(graph_explain.status_code, 200)
        self.assertIn("logit gradient", graph_explain.json()["attribution"]["method"])
        review = self.client.post("/api/v1/investigate",
                                  json={"transaction_id": tx, "model": model, "decision": "pending"})
        self.assertEqual(review.status_code, 200)
        self.assertIn("summary", review.json()["evidence"])
        self.assertEqual(review.json()["evidence"]["prediction"]["model"], model)
        self.assertTrue(self.client.get("/api/v1/investigations").json())
        self.assertEqual(self.client.post("/api/v1/predict",
                                         json={"transaction_id": -1, "model": model}).status_code, 404)
