"""The user's own name and rules: kept only in Yaadein, sent word for word by
every harness (in the briefing), edited over HTTP, every change audited."""
from fastapi.testclient import TestClient

import server
from yaadein.service import MemoryService
from yaadein.store import MemoryStore
from yaadein.vector_index import MemoryVectorIndex


class FakeEmbedder:
    def embed(self, text):
        return [0.5, 0.5, 0.5, 0.5]


def make_service(tmp_path):
    store = MemoryStore(tmp_path / "memories.db")
    index = MemoryVectorIndex(
        chroma_dir=tmp_path / "chroma", embedder=FakeEmbedder(), collection_name="test_rules"
    )
    return MemoryService(store=store, vector_index=index), store


def test_rules_start_empty_then_save_and_audit(tmp_path):
    service, store = make_service(tmp_path)
    assert service.rules() == {"name": "", "rules": "", "updated_at": None}

    saved = service.save_rules("Sam", "Keep replies short.")
    assert saved["name"] == "Sam" and saved["rules"] == "Keep replies short."
    assert saved["updated_at"]
    assert service.rules() == saved

    service.save_rules("Sam", "")
    assert service.rules()["rules"] == ""
    assert [row["action"] for row in store.audit_entries()].count("rules") == 2


def test_rules_are_trimmed_and_capped(tmp_path):
    service, _ = make_service(tmp_path)
    saved = service.save_rules("  Sam  " + "x" * 200, " r " + "y" * 5000)
    assert len(saved["name"]) == 80 and saved["name"].startswith("Sam")
    assert len(saved["rules"]) == 4000 and saved["rules"].startswith("r ")


def test_briefing_carries_the_rules(tmp_path):
    service, _ = make_service(tmp_path)
    service.save_rules("Sam", "Never push without asking.")
    rules = service.briefing()["rules"]
    assert (rules["name"], rules["rules"]) == ("Sam", "Never push without asking.")


def test_rules_over_http(tmp_path, monkeypatch):
    service, _ = make_service(tmp_path)
    monkeypatch.setattr(server, "get_memory_service", lambda: service)
    client = TestClient(server.app)

    assert client.get("/rules").json()["name"] == ""
    resp = client.put("/rules", json={"name": "Sam", "rules": "Be direct."})
    assert resp.status_code == 200
    assert client.get("/rules").json()["rules"] == "Be direct."
    assert client.put("/rules", json={"name": 5}).status_code == 422
