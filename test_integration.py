"""Integration checks using only synthetic inputs and the repository export."""

import re
from pathlib import Path

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

import database
from ai import (
    build_features,
    finalize_model,
    normalize_features,
    prediction_api,
    predictor,
    replay_history,
    temporal_features,
)
from ai.benchmark import metrics
from ai.loss import MaskedWeightedBCELoss
from simulator import VehicleSimulator

ROOT = Path(__file__).parent


@pytest.fixture
def engine(tmp_path, monkeypatch):
    monkeypatch.setattr(predictor, "BEST_CHECKPOINT_PATH", tmp_path / "missing.pt")
    return predictor.DriveSensePredictor()


def test_clean_install(tmp_path, monkeypatch):
    monkeypatch.setattr(database, "DB_PATH", tmp_path / "empty.db")
    monkeypatch.setattr(prediction_api, "REPLAY_PATH", tmp_path / "missing.json")
    import server

    database.initialize_database()
    server.initialize_historical_storage()
    with TestClient(server.app) as client:
        for path in [
            "/",
            "/historical",
            "/prediction",
            "/api/historical/summary",
            "/api/prediction/configuration",
            "/api/prediction/evaluation",
        ]:
            assert client.get(path).status_code == 200, path
        status = client.get("/api/prediction/status").json()
        assert not status["historical_results_snapshot"]
        assert not status["scores_are_calibrated_probabilities"]
        assert client.get("/api/prediction/historical/summary").status_code == 503


@pytest.mark.parametrize(
    "check",
    [
        temporal_features.run_unit_tests,
        build_features.run_batch_tests,
        normalize_features.run_unit_tests,
        replay_history.run_unit_tests,
        finalize_model.run_unit_tests,
    ],
)
def test_ai_math(check):
    check()


def test_masked_gradient():
    x = torch.zeros(1, 3, requires_grad=True)
    loss = MaskedWeightedBCELoss(torch.ones(3))
    loss(x, torch.tensor([[1, -1, 0]])).backward()
    assert x.grad.tolist() == [[-0.25, 0.0, 0.25]]


def test_metrics_ignore_excluded():
    result = metrics(np.array([0.5, 0.1, 0.9, 0.8]), np.array([1, 1, -1, 0]), 0.5)
    assert result["excluded"] == result["fp"] == result["fn"] == 1
    assert result["f1"] == 0.5


def test_stream_quality_and_gaps(engine):
    for t in range(30):
        result = engine.ingest(t, predictor.build_demo_telemetry(t))
    assert result["status"] == "ready"
    with pytest.raises(ValueError):
        engine.ingest(29, {})
    assert engine.ingest(60, {})["status"] == "warming_up"
    for t in range(61, 90):
        result = engine.ingest(t, {"coolant_temp_f": True, "speed_mph": float("inf")})
    assert result["status"] == "insufficient_data"
    assert engine.quality_rejections == 1
    assert np.isnan(engine.sanitize_value(True))


def test_persistent_warning(engine):
    target = "overheating_risk"
    transitions = [
        engine.update_warning(target, v, t * 5)["transition"]
        for t, v in enumerate([True, True, True, True, False])
    ]
    assert transitions == [None, None, "activated", None, "cleared"]


@pytest.mark.parametrize("mode", ["1", "2", "3"])
def test_injected_fault(mode):
    car = VehicleSimulator()
    car.set_fault(mode)
    row = car.generate_data()
    if mode == "1":
        assert row["coolant_temp_f"] >= 240
    elif mode == "2":
        assert row["adapter_voltage"] <= 11.5
    else:
        assert row["adapter_voltage"] >= 15.5


def test_ble_contract():
    def uuids(name):
        return dict(
            re.findall(r'(\w+_UUID)\[\]\s*=\s*"([^"]+)"', (ROOT / name).read_text())
        )

    service = uuids("OBD_Emulator/include/config.h")
    assert set(service) == {"SERVICE_UUID", "WRITE_UUID", "NOTIFY_UUID"}
    assert service == uuids("DriveSense_Firmware/src/bluetooth.cpp")


def test_anomaly_monitor():
    names = predictor.SENSOR_FEATURES
    window = np.ones((30, len(names)))
    idx = names.index("adapter_voltage")
    window[:, idx] = 14.2
    assert predictor.sensor_health(window)["unusual_changes"] == []
    window[-1, idx] = 11.0
    window[:3, 0] = np.nan
    report = predictor.sensor_health(window)
    assert report["unusual_changes"] == ["adapter_voltage"]
    assert report["incomplete_sensors"] == {names[0]: 0.9}


def test_live_controls():
    from ai.live_demo import app

    with TestClient(app) as client:
        for action in ["speed/10", "mode/overheating", "start", "pause"]:
            assert client.post("/api/live/" + action).status_code == 200
        state = client.get("/api/live/status").json()
        assert state["mode"] == "overheating" and not state["running"]
        assert client.post("/api/live/speed/0").status_code == 400
        assert client.post("/api/live/mode/invalid").status_code == 400
        assert client.post("/api/live/reset").status_code == 200
        assert client.get("/api/live/status").json()["mode"] == "normal"


def test_readiness_masks():
    from server import readiness_monitors

    assert readiness_monitors(None) == readiness_monitors(-1) == {}
    assert readiness_monitors(0x81132120) == {
        "Misfire": "Incomplete",
        "Fuel system": "Complete",
        "Catalyst": "Complete",
        "Oxygen sensor": "Incomplete",
    }
    assert readiness_monitors(0x00084C08) == {
        "Boost pressure": "Incomplete",
        "Particulate filter": "Complete",
    }
