from fastapi.testclient import TestClient


def test_health(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GOOGLE_API_KEY", "offline-test")
    monkeypatch.setenv("PINECONE_API_KEY", "offline-test")
    monkeypatch.setenv("PINECONE_INDEX_NAME", "offline-test")

    from app.main import app

    with TestClient(app) as client:
        response = client.get("/api/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "service": "GDPR Compliance Analyzer"}
