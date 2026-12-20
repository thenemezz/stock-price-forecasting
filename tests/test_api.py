import os
import secrets
from collections.abc import Iterator
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, insert
from sqlalchemy.engine import Engine
from sqlalchemy.schema import CreateSchema, DropSchema

REQUEST = {"ticker": "SBER", "headlines": ["Сбербанк увеличил прибыль"]}


@pytest.fixture
def db(tmp_path: Path) -> Iterator[Engine]:
    url = os.getenv("TEST_DATABASE_URL")
    if not url:
        engine = create_engine(f"sqlite:///{tmp_path / 'test.db'}")
        try:
            yield engine
        finally:
            engine.dispose()
        return

    schema = "test_" + secrets.token_hex(8)
    admin = create_engine(url)
    with admin.begin() as conn:
        conn.execute(CreateSchema(schema))
    engine = create_engine(url, connect_args={"options": f"-csearch_path={schema}"})
    try:
        yield engine
    finally:
        engine.dispose()
        with admin.begin() as conn:
            conn.execute(DropSchema(schema, cascade=True))
        admin.dispose()


@pytest.fixture
def client(db: Engine, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    monkeypatch.setenv("DATABASE_URL", "sqlite://")
    monkeypatch.setenv("JWT_SECRET", secrets.token_hex(32))
    from app import database, main
    from app.services import predictions as prediction_service

    monkeypatch.setattr(database, "engine", db)
    monkeypatch.setattr(main, "load_laya", lambda: None)
    monkeypatch.setattr(main, "load_tfidf", lambda: None)
    monkeypatch.setattr(prediction_service, "predict_growth", lambda headlines, model: 0.75)
    command.upgrade(Config("alembic.ini"), "head")
    with TestClient(main.app) as api:
        yield api


def login(client: TestClient, username: str) -> dict[str, str]:
    credentials = {"username": username, "password": secrets.token_hex(12)}
    assert client.post("/register", json=credentials).status_code == 201
    response = client.post("/login", json=credentials)
    assert response.status_code == 200
    return {"Authorization": "Bearer " + response.json()["access_token"]}


def test_info(client: TestClient) -> None:
    response = client.get("/info")
    assert response.status_code == 200
    assert "tfidf" in response.json()["models"]
    assert client.get("/health").status_code == 200


def test_invalid_credentials(client: TestClient) -> None:
    credentials = {"username": "alice", "password": secrets.token_hex(12)}
    assert client.post("/register", json=credentials).status_code == 201
    assert client.post("/register", json=credentials).status_code == 400
    credentials["password"] = secrets.token_hex(12)
    assert client.post("/login", json=credentials).status_code == 401


def test_validation(client: TestClient) -> None:
    headers = login(client, "alice")
    response = client.post("/forward", headers=headers, json={"ticker": "SBER", "headlines": []})
    assert response.status_code == 422
    assert client.get("/history", headers=headers).json() == []


@pytest.mark.parametrize("token", ["", "Bearer invalid"])
def test_jwt(client: TestClient, token: str) -> None:
    headers = {"Authorization": token} if token else {}
    assert client.delete("/history", headers=headers).status_code in (401, 403)
    assert client.post("/forward", json=REQUEST, headers=headers).status_code in (401, 403)


def test_prediction_and_history(client: TestClient) -> None:
    alice = login(client, "alice")
    bob = login(client, "bob")
    response = client.post("/forward", headers=alice, json=REQUEST)
    assert response.status_code == 201
    forecast = response.json()
    assert forecast["direction"] == "up"
    assert client.get("/history", headers=alice).json() == [forecast]
    path = f"/history/{forecast['id']}"
    assert client.get(path, headers=alice).json()["headlines"] == REQUEST["headlines"]
    assert client.get(path, headers=bob).status_code == 404
    other = client.post("/forward", headers=bob, json=REQUEST)
    assert other.status_code == 201
    assert client.delete("/history", headers=alice).json() == {"deleted_count": 1}
    assert client.delete("/history", headers=alice).json() == {"deleted_count": 0}
    assert client.get("/history", headers=alice).json() == []
    assert client.get("/history", headers=bob).json() == [other.json()]


@pytest.mark.skipif(
    not os.getenv("TEST_DATABASE_URL"), reason="percentile_cont requires PostgreSQL"
)
def test_stats(client: TestClient, db: Engine) -> None:
    from app.database import RequestMetric

    assert client.get("/stats").json()["p50_ms"] is None
    with db.begin() as conn:
        conn.execute(
            insert(RequestMetric), [{"status_code": 200, "duration_ms": i} for i in range(101)]
        )
    data = client.get("/stats").json()
    assert [data[key] for key in ("avg_ms", "p50_ms", "p95_ms", "p99_ms")] == [50, 50, 95, 99]
    client.get("/health")
    client.get("/info")
    client.get("/history")
    data = client.get("/stats").json()
    assert data["total_requests"] == 103
    assert data["successful_requests"] == 102
    assert data["failed_requests"] == 1
