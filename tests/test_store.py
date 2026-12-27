from causal_graph.api import Store, InvestigationRequest


def test_store_reopens_without_losing_records(tmp_path):
    url = "sqlite:///" + str(tmp_path / "reviews.db")
    first = Store(url)
    first.add(InvestigationRequest(transaction_id=123, model="test", decision="reviewed"),
              {"transaction_id": 123})
    first.engine.dispose()
    second = Store(url)
    try:
        assert second.list()[0]["transaction_id"] == "123"
        assert second.list()[0]["evidence"]["transaction_id"] == 123
    finally:
        second.engine.dispose()
