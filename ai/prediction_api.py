
"""
DriveSense V1
Stage 19.9.1 - Predictive Intelligence API

Read-only access to:
    - Frozen model configuration
    - Independent evaluation metrics
    - Historical prediction results
    - Predictive warning events
    - Sensor compatibility information
"""

import json

from functools import lru_cache

from fastapi import APIRouter, HTTPException, Query

from ai.config import (
    REPORT_DIR,
    MODEL_VERSION,
    SENSOR_FEATURES,
    PREDICTION_TARGETS,
    OBSERVATION_WINDOW_SECONDS,
    PREDICTION_HORIZON_SECONDS,
    WINDOW_STRIDE_SECONDS,
    MIN_VALID_SENSOR_RATIO,
)

from ai.temporal_features import FEATURE_COUNT

from ai.validate_dataset import calculate_sha256


API_VERSION = "1.0.0"

router = APIRouter(
    prefix="/api/prediction",
    tags=["Predictive Intelligence"],
)

CONFIG_PATH = (
    REPORT_DIR / "frozen_prediction_configuration.json"
)

EVALUATION_PATH = (
    REPORT_DIR / "independent_test_evaluation.json"
)

REPLAY_PATH = (
    REPORT_DIR / "historical_replay_report.json"
)


@lru_cache(maxsize=8)
def load_cached_report(
    filename,
    modified_ns,
    size,
):

    with open(
        filename,
        "r",
        encoding="utf-8",
    ) as file:

        return json.load(file)


def read_report(path):

    try:

        metadata = path.stat()

        return load_cached_report(
            str(path),
            metadata.st_mtime_ns,
            metadata.st_size,
        )

    except FileNotFoundError:

        raise HTTPException(
            status_code=503,
            detail=f"Required report unavailable: {path.name}",
        )

    except (OSError, ValueError):

        raise HTTPException(
            status_code=503,
            detail=f"Unable to read report: {path.name}",
        )


def get_model_reports():

    configuration = read_report(CONFIG_PATH)

    evaluation = read_report(EVALUATION_PATH)

    if evaluation.get("evaluation_status") != "completed":

        raise HTTPException(
            status_code=503,
            detail="Model evaluation incomplete",
        )

    if (
        calculate_sha256(CONFIG_PATH)
        != evaluation.get("configuration_fingerprint")
    ):

        raise HTTPException(
            status_code=503,
            detail="Frozen configuration verification failed",
        )

    return configuration, evaluation


def get_replay_report():

    report = read_report(REPLAY_PATH)

    if report.get("replay_status") != "completed":

        raise HTTPException(
            status_code=503,
            detail="Historical replay incomplete",
        )

    return report


def require_session(session_id):

    report = get_replay_report()

    for session in report["session_results"]:

        if session["session_id"] == session_id:

            return session

    raise HTTPException(
        status_code=404,
        detail=f"Prediction session {session_id} not found",
    )


def summarize_session(session):

    return {
        key: value
        for key, value in session.items()
        if key not in (
            "prediction_history",
            "warning_events",
        )
    }


@router.get("/status")
def prediction_status():

    configuration, evaluation = get_model_reports()

    replay = get_replay_report() if REPLAY_PATH.is_file() else None

    return {
        "api_version": API_VERSION,
        "model_version": MODEL_VERSION,
        "status": "ready",
        "experimental": True,
        "real_vehicle_validated": False,
        "live_inference_enabled": False,
        "historical_inference_available": (
            replay is not None and replay["predictions_generated"] > 0
        ),
        "historical_results_snapshot": replay is not None,
        "prediction_method": "hybrid_and",
        "configuration_status": configuration[
            "configuration_status"
        ],
        "observation_window_seconds": (
            OBSERVATION_WINDOW_SECONDS
        ),
        "prediction_horizon_seconds": (
            PREDICTION_HORIZON_SECONDS
        ),
        "prediction_interval_seconds": (
            WINDOW_STRIDE_SECONDS
        ),
        "minimum_sensor_availability": (
            MIN_VALID_SENSOR_RATIO
        ),
        "required_sensors": list(SENSOR_FEATURES),
        "sensor_count": len(SENSOR_FEATURES),
        "feature_count": FEATURE_COUNT,
        "prediction_targets": list(PREDICTION_TARGETS),
        "independent_test_completed": evaluation[
            "test_model_evaluation_performed"
        ],
        "scores_are_calibrated_probabilities": False,
    }


@router.get("/configuration")
def prediction_configuration():

    configuration, _ = get_model_reports()

    return {
        "model_version": MODEL_VERSION,
        "experimental": True,
        "configuration_status": configuration[
            "configuration_status"
        ],
        "prediction_horizon_seconds": configuration[
            "prediction_horizon_seconds"
        ],
        "prediction_stride_seconds": configuration[
            "prediction_stride_seconds"
        ],
        "current_fault_suppression": configuration[
            "current_fault_suppression"
        ],
        "diagnostic_rules_independent": configuration[
            "diagnostic_rules_independent"
        ],
        "targets": configuration["targets"],
    }


@router.get("/evaluation")
def prediction_evaluation():

    _, evaluation = get_model_reports()

    return {
        "experimental": True,
        "evaluation_source": "synthetic",
        "real_vehicle_validated": False,
        "test_sessions": evaluation["test_sessions"],
        "test_windows": evaluation["test_windows"],
        "configuration_frozen_before_test": evaluation[
            "configuration_frozen_before_test"
        ],
        "validation_summary": evaluation[
            "validation_summary"
        ],
        "test_summary": evaluation["test_summary"],
        "test_results": evaluation["test_results"],
        "limitations": evaluation["limitations"],
    }


@router.get("/historical/summary")
def historical_prediction_summary():

    report = get_replay_report()

    return {
        "experimental": True,
        "source": "historical_bench_replay",
        "snapshot": True,
        "historical_sessions": report[
            "historical_sessions"
        ],
        "evaluated_sessions": report[
            "evaluated_sessions"
        ],
        "insufficient_data_sessions": report[
            "insufficient_data_sessions"
        ],
        "recorded_samples": report["recorded_samples"],
        "recorded_diagnostic_events": report[
            "recorded_diagnostic_events"
        ],
        "predictions_generated": report[
            "predictions_generated"
        ],
        "quality_rejections": report[
            "quality_rejections"
        ],
        "warning_activations": report[
            "warning_activations"
        ],
        "comparable_diagnostic_activations": len(
            report["diagnostic_comparisons"]
        ),
        "database_file_unchanged": report[
            "database_file_unchanged"
        ],
        "real_vehicle_validated": False,
        "limitations": report["limitations"],
    }


@router.get("/historical/sessions")
def historical_prediction_sessions():

    report = get_replay_report()

    sessions = [
        summarize_session(session)
        for session in report["session_results"]
    ]

    return {
        "count": len(sessions),
        "sessions": sessions,
    }


@router.get("/historical/sessions/{session_id}")
def historical_prediction_session(session_id: int):

    session = require_session(session_id)

    return summarize_session(session)


@router.get(
    "/historical/sessions/{session_id}/predictions"
)
def historical_prediction_history(
    session_id: int,
    target: str | None = None,
    offset: int = Query(0, ge=0),
    limit: int = Query(500, ge=1, le=5000),
):

    session = require_session(session_id)

    if (
        target is not None
        and target not in PREDICTION_TARGETS
    ):

        raise HTTPException(
            status_code=400,
            detail="Unknown prediction target",
        )

    history = session["prediction_history"]

    selected = history[offset:offset + limit]

    if target is not None:

        selected = [
            {
                "timestamp": result["timestamp"],
                "status": result["status"],
                "minimum_sensor_availability": result[
                    "minimum_sensor_availability"
                ],
                "prediction": result["targets"][target],
            }
            for result in selected
        ]

    return {
        "session_id": session_id,
        "target": target,
        "total": len(history),
        "offset": offset,
        "count": len(selected),
        "predictions": selected,
    }


@router.get(
    "/historical/sessions/{session_id}/warnings"
)
def historical_prediction_warnings(session_id: int):

    session = require_session(session_id)

    warnings = session["warning_events"]

    return {
        "session_id": session_id,
        "count": len(warnings),
        "warning_activations": session[
            "warning_activations"
        ],
        "warnings": warnings,
    }


@router.get(
    "/historical/sessions/{session_id}/coverage"
)
def historical_prediction_coverage(session_id: int):

    session = require_session(session_id)

    sensors = []

    for sensor in SENSOR_FEATURES:

        coverage = session["sensor_coverage"][sensor]

        sensors.append({
            "sensor": sensor,
            "coverage": coverage,
            "coverage_pct": coverage * 100,
            "meets_requirement": (
                coverage >= MIN_VALID_SENSOR_RATIO
            ),
        })

    return {
        "session_id": session_id,
        "minimum_required_coverage": (
            MIN_VALID_SENSOR_RATIO
        ),
        "missing_sensors": session["missing_sensors"],
        "low_coverage_sensors": session[
            "low_coverage_sensors"
        ],
        "sensors": sensors,
    }


@router.get("/historical/warnings")
def all_historical_prediction_warnings():

    report = get_replay_report()

    warnings = []

    for session in report["session_results"]:

        for warning in session["warning_events"]:

            warnings.append({
                "session_id": session["session_id"],
                "source": session["source"],
                **warning,
            })

    return {
        "count": len(warnings),
        "warnings": warnings,
    }


@router.get("/historical/diagnostic-comparison")
def historical_diagnostic_comparison():

    report = get_replay_report()

    comparisons = report["diagnostic_comparisons"]

    return {
        "count": len(comparisons),
        "comparison_available": bool(comparisons),
        "comparisons": comparisons,
        "experimental": True,
        "note": (
            "Recorded diagnostic activations are not "
            "independent physical ground truth."
        ),
    }


def main():

    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    app = FastAPI()

    app.include_router(router)

    with TestClient(app) as client:

        endpoints = (
            "/status",
            "/configuration",
            "/evaluation",
            "/historical/summary",
            "/historical/sessions",
            "/historical/sessions/5",
            "/historical/sessions/5/predictions",
            "/historical/sessions/6/warnings",
            "/historical/sessions/8/coverage",
            "/historical/warnings",
            "/historical/diagnostic-comparison",
        )

        print("=" * 80)
        print("DRIVESENSE PREDICTION API VALIDATION")
        print("=" * 80)

        for endpoint in endpoints:

            response = client.get(
                "/api/prediction" + endpoint
            )

            assert response.status_code == 200, (
                endpoint,
                response.status_code,
                response.text,
            )

            print(
                f"[PASS] GET {endpoint}"
            )

        status = client.get(
            "/api/prediction/status"
        ).json()

        assert status["feature_count"] == 108

        assert status["live_inference_enabled"] is False

        summary = client.get(
            "/api/prediction/historical/summary"
        ).json()

        assert summary["predictions_generated"] == 255

        assert summary["evaluated_sessions"] == 5

        session = client.get(
            "/api/prediction/historical/sessions/5"
        ).json()

        assert session["predictions_generated"] == 164

        history = client.get(
            "/api/prediction/historical/sessions/5/"
            "predictions?target=overheating_risk&limit=10"
        ).json()

        assert history["count"] == 10
        assert history["total"] == 164

        warnings = client.get(
            "/api/prediction/historical/sessions/6/warnings"
        ).json()

        assert warnings["warning_activations"] == 1

        insufficient = client.get(
            "/api/prediction/historical/sessions/8/predictions"
        ).json()

        assert insufficient["count"] == 0

        invalid_session = client.get(
            "/api/prediction/historical/sessions/999999"
        )

        assert invalid_session.status_code == 404

        invalid_target = client.get(
            "/api/prediction/historical/sessions/5/"
            "predictions?target=invalid"
        )

        assert invalid_target.status_code == 400

        invalid_limit = client.get(
            "/api/prediction/historical/sessions/5/"
            "predictions?limit=0"
        )

        assert invalid_limit.status_code == 422

        print()
        print("[PASS] Prediction counts verified")
        print("[PASS] Pagination verified")
        print("[PASS] Target filtering verified")
        print("[PASS] Warning history verified")
        print("[PASS] Insufficient data handling verified")
        print("[PASS] Invalid session handling verified")
        print("[PASS] Invalid target handling verified")
        print("[PASS] Query validation verified")

    print()
    print("=" * 80)
    print("PREDICTION API VALIDATION COMPLETE")
    print("11 ENDPOINTS AVAILABLE")
    print("READY FOR SERVER INTEGRATION")
    print("=" * 80)


if __name__ == "__main__":
    main()
