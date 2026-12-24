
import pytest
import csv
import io

from datetime import datetime
from fastapi.testclient import TestClient

import database


@pytest.fixture
def client(tmp_path, monkeypatch):

    monkeypatch.setattr(
        database,
        "DB_PATH",
        tmp_path / "test_api.db"
    )

    database.initialize_database()

    from server import app

    with TestClient(app) as test_client:

        yield test_client


def save_sample(speed=35.0):

    database.save_telemetry({
        "timestamp": datetime.now().isoformat(),
        "speed_mph": speed,
        "engine_rpm": 1800,
        "coolant_temp_f": 195.0,
        "battery_voltage": 14.2,
        "engine_load_pct": 40.0,
        "driving_mode": "Automated API Test"
    })


def test_dashboard(client):

    response = client.get("/")

    assert response.status_code == 200

    assert "DriveSense" in response.text


def test_api_status(client):

    response = client.get("/api/status")

    assert response.status_code == 200

    assert response.json()["status"] == "online"

    assert response.json()["trip_tracking"] is True


def test_latest_telemetry(client):

    save_sample()

    response = client.get("/api/telemetry/latest")

    assert response.status_code == 200

    assert response.json()["speed_mph"] == 35.0

    assert response.json()["engine_rpm"] == 1800


def test_empty_telemetry(client):

    response = client.get("/api/telemetry/latest")

    assert response.status_code == 200

    assert response.json()["status"] == (
        "No telemetry available"
    )


def test_telemetry_history(client):

    for speed in range(10):

        save_sample(float(speed))

    response = client.get(
        "/api/telemetry/history?limit=5"
    )

    assert response.status_code == 200

    assert len(response.json()) == 5

    assert response.json()[0]["speed_mph"] == 9.0


@pytest.mark.parametrize("limit", [0, -1, 1001])
def test_invalid_history_limit(client, limit):

    response = client.get(
        f"/api/telemetry/history?limit={limit}"
    )

    assert response.status_code == 422


def test_telemetry_statistics(client):

    save_sample(20.0)

    save_sample(40.0)

    save_sample(60.0)

    response = client.get("/api/statistics")

    assert response.status_code == 200

    stats = response.json()

    assert stats["total_readings"] == 3

    assert stats["average_speed_mph"] == 40.0

    assert stats["maximum_speed_mph"] == 60.0


def test_start_trip(client):

    response = client.post("/api/trips/start")

    assert response.status_code == 200

    assert response.json()["trip"]["status"] == "active"


def test_duplicate_trip(client):

    client.post("/api/trips/start")

    response = client.post("/api/trips/start")

    assert response.status_code == 409


def test_active_trip(client):

    client.post("/api/trips/start")

    response = client.get("/api/trips/active")

    assert response.status_code == 200

    assert response.json()["active"] is True


def test_no_active_trip(client):

    response = client.get("/api/trips/active")

    assert response.status_code == 200

    assert response.json()["active"] is False


def test_end_trip(client):

    client.post("/api/trips/start")

    save_sample()

    response = client.post("/api/trips/end")

    assert response.status_code == 200

    stats = response.json()["statistics"]

    assert stats["status"] == "completed"

    assert stats["total_samples"] == 1


def test_end_nonexistent_trip(client):

    response = client.post("/api/trips/end")

    assert response.status_code == 409


def test_trip_history(client):

    for _ in range(3):

        client.post("/api/trips/start")

        client.post("/api/trips/end")

    response = client.get("/api/trips")

    assert response.status_code == 200

    assert len(response.json()) == 3


def test_trip_statistics(client):

    response = client.post("/api/trips/start")

    trip_id = response.json()["trip_id"]

    save_sample(45.0)

    client.post("/api/trips/end")

    response = client.get(
        f"/api/trips/{trip_id}"
    )

    assert response.status_code == 200

    assert response.json()["maximum_speed_mph"] == 45.0


def test_trip_telemetry(client):

    response = client.post("/api/trips/start")

    trip_id = response.json()["trip_id"]

    for _ in range(5):

        save_sample()

    client.post("/api/trips/end")

    response = client.get(
        f"/api/trips/{trip_id}/telemetry"
    )

    assert response.status_code == 200

    assert len(response.json()) == 5


@pytest.mark.parametrize(
    "endpoint",
    [
        "/api/trips/99999",
        "/api/trips/99999/telemetry",
        "/api/trips/99999/export"
    ]
)
def test_nonexistent_trip(client, endpoint):

    response = client.get(endpoint)

    assert response.status_code == 404


def test_csv_export(client):

    response = client.post("/api/trips/start")

    trip_id = response.json()["trip_id"]

    save_sample(25.0)

    save_sample(45.0)

    client.post("/api/trips/end")

    response = client.get(
        f"/api/trips/{trip_id}/export"
    )

    assert response.status_code == 200

    assert "text/csv" in response.headers[
        "content-type"
    ]

    assert f"drivesense_trip_{trip_id}.csv" in (
        response.headers["content-disposition"]
    )

    reader = csv.DictReader(
        io.StringIO(response.text)
    )

    rows = list(reader)

    assert len(rows) == 2

    assert float(rows[0]["speed_mph"]) == 25.0

    assert float(rows[1]["speed_mph"]) == 45.0

    assert int(rows[0]["trip_id"]) == trip_id
