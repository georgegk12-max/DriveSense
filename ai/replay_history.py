
"""
DriveSense V1
Stage 19.8 - Historical Telemetry Replay

Read-only evaluation of recorded bench telemetry.

No database modifications.
No model retraining.
No fabricated sensor measurements.
"""

import json
import sqlite3
import time

from collections import defaultdict
from pathlib import Path

import numpy as np

from ai.config import (
    PROJECT_DIR,
    REPORT_DIR,
    SENSOR_FEATURES,
    PREDICTION_TARGETS,
    OBSERVATION_WINDOW_SECONDS,
    MIN_VALID_SENSOR_RATIO,
)

from ai.predictor import DriveSensePredictor

from ai.validate_dataset import calculate_sha256


REPLAY_VERSION = "1.0.0"

REPORT_PATH = (
    REPORT_DIR / "historical_replay_report.json"
)

SENSOR_ALIASES = {
    "throttle_pct": "throttle_position_pct",
    "ecu_voltage": "control_module_voltage",
}

FAULT_MAPPING = {
    "ENGINE_OVERHEATING": "overheating_risk",
    "LOW_CHARGING_VOLTAGE": "low_voltage_risk",
    "HIGH_CHARGING_VOLTAGE": "high_voltage_risk",
}


def find_database():

    candidates = []

    for path in PROJECT_DIR.glob("*.db"):

        if "backup" in path.name.lower():
            continue

        try:

            with sqlite3.connect(
                path.resolve().as_uri() + "?mode=ro",
                uri=True,
            ) as connection:

                tables = {
                    row[0]
                    for row in connection.execute(
                        "SELECT name FROM sqlite_master "
                        "WHERE type = 'table'"
                    )
                }

            if {
                "historical_sessions",
                "historical_telemetry",
                "historical_sensor_readings",
            }.issubset(tables):

                candidates.append(path)

        except sqlite3.Error:

            continue

    if len(candidates) != 1:

        raise RuntimeError(
            "Expected exactly one historical database. "
            f"Found: {candidates}"
        )

    return candidates[0]


def get_columns(connection, table):

    return {
        row["name"]
        for row in connection.execute(
            f'PRAGMA table_info("{table}")'
        )
    }


def resolve_column(
    columns,
    candidates,
    required=True,
):

    for candidate in candidates:

        if candidate in columns:
            return candidate

    if required:

        raise RuntimeError(
            f"Expected one of {candidates}. "
            f"Available columns: {sorted(columns)}"
        )

    return None


def read_database(path):

    connection = sqlite3.connect(
        path.resolve().as_uri() + "?mode=ro",
        uri=True,
    )

    connection.row_factory = sqlite3.Row

    try:

        connection.execute("PRAGMA query_only = ON")
        connection.execute("BEGIN")

        session_columns = get_columns(
            connection,
            "historical_sessions",
        )

        telemetry_columns = get_columns(
            connection,
            "historical_telemetry",
        )

        sensor_columns = get_columns(
            connection,
            "historical_sensor_readings",
        )

        session_id = resolve_column(
            session_columns,
            ("id", "session_id"),
        )

        telemetry_id = resolve_column(
            telemetry_columns,
            ("id", "telemetry_id"),
        )

        telemetry_session = resolve_column(
            telemetry_columns,
            ("session_id", "historical_session_id"),
        )

        elapsed = resolve_column(
            telemetry_columns,
            ("elapsed_ms", "elapsed_milliseconds"),
        )

        sensor_telemetry = resolve_column(
            sensor_columns,
            (
                "telemetry_id",
                "historical_telemetry_id",
                "sample_id",
            ),
        )

        sensor_name = resolve_column(
            sensor_columns,
            ("sensor_name", "name"),
        )

        sensor_value = resolve_column(
            sensor_columns,
            ("value", "sensor_value", "reading_value"),
        )

        sensor_status = resolve_column(
            sensor_columns,
            ("status", "sensor_status", "reading_status"),
            required=False,
        )

        sensor_valid = resolve_column(
            sensor_columns,
            ("valid", "is_valid"),
            required=False,
        )

        if sensor_status is None and sensor_valid is None:

            raise RuntimeError(
                "Sensor validity metadata unavailable"
            )

        sessions = [
            dict(row)
            for row in connection.execute(
                f'SELECT * FROM historical_sessions '
                f'ORDER BY "{session_id}"'
            )
        ]

        telemetry = [
            dict(row)
            for row in connection.execute(
                f'SELECT * FROM historical_telemetry '
                f'ORDER BY "{telemetry_session}", '
                f'"{elapsed}"'
            )
        ]

        readings = defaultdict(dict)

        for row in connection.execute(
            "SELECT * FROM historical_sensor_readings"
        ):

            name = row[sensor_name]

            name = SENSOR_ALIASES.get(
                name, name
            )

            if name not in SENSOR_FEATURES:
                continue

            if sensor_status is not None:

                status = str(
                    row[sensor_status]
                ).strip().lower()

                if status != "valid":
                    continue

            if sensor_valid is not None:

                if str(
                    row[sensor_valid]
                ).lower() not in ("1", "true"):

                    continue

            value = DriveSensePredictor.sanitize_value(
                row[sensor_value]
            )

            if np.isfinite(value):

                readings[
                    row[sensor_telemetry]
                ][name] = float(value)

        events = []

        tables = {
            row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_master "
                "WHERE type = 'table'"
            )
        }

        if "historical_diagnostic_events" in tables:

            events = [
                dict(row)
                for row in connection.execute(
                    "SELECT * FROM "
                    "historical_diagnostic_events"
                )
            ]

        connection.rollback()

        return {
            "sessions": sessions,
            "telemetry": telemetry,
            "readings": readings,
            "events": events,
            "session_id_column": session_id,
            "telemetry_id_column": telemetry_id,
            "telemetry_session_column": telemetry_session,
            "elapsed_column": elapsed,
        }

    finally:

        connection.close()


def align_samples(samples, data):

    """
    Convert recorded elapsed milliseconds to seconds.

    Retain the last recorded snapshot in each
    one-second bucket.

    Never interpolate or forward-fill missing readings.
    """

    buckets = {}

    elapsed_column = data["elapsed_column"]

    telemetry_id_column = data[
        "telemetry_id_column"
    ]

    for sample in samples:

        elapsed_ms = int(
            sample[elapsed_column]
        )

        if elapsed_ms < 0:

            raise ValueError(
                "Negative historical timestamp"
            )

        second = elapsed_ms // 1000

        values = data["readings"].get(
            sample[telemetry_id_column],
            {},
        )

        buckets[second] = dict(values)

    return sorted(buckets.items())


def calculate_coverage(observations):

    counts = {
        sensor: 0
        for sensor in SENSOR_FEATURES
    }

    if not observations:

        return {
            sensor: 0.0
            for sensor in SENSOR_FEATURES
        }

    duration = (
        observations[-1][0]
        - observations[0][0]
        + 1
    )

    for _, values in observations:

        for sensor in SENSOR_FEATURES:

            if sensor in values:

                counts[sensor] += 1

    return {
        sensor: count / duration
        for sensor, count in counts.items()
    }


def replay_session(
    predictor,
    session,
    samples,
    data,
):

    predictor.reset()

    observations = align_samples(
        samples,
        data,
    )

    coverage = calculate_coverage(
        observations
    )

    prediction_history = []
    warning_events = []

    peak_scores = {
        target: None
        for target in PREDICTION_TARGETS
    }

    status_counts = defaultdict(int)

    previous_active = set()

    for second, values in observations:

        result = predictor.ingest(
            second,
            values,
        )

        if result is None:
            continue

        status_counts[result["status"]] += 1

        current_active = set(
            result["active_warnings"]
        )

        for target in sorted(
            current_active - previous_active
        ):

            warning_events.append({
                "timestamp_second": second,
                "target": target,
                "transition": "activated",
                "prediction_score": result[
                    "targets"
                ][target]["prediction_score"],
            })

        for target in sorted(
            previous_active - current_active
        ):

            warning_events.append({
                "timestamp_second": second,
                "target": target,
                "transition": (
                    "cleared"
                    if result["status"] == "ready"
                    else "invalidated"
                ),
                "reason": result.get("reason"),
            })

        previous_active = current_active

        if result["status"] != "ready":
            continue

        prediction_history.append(result)

        for target, risk in result[
            "targets"
        ].items():

            score = risk["prediction_score"]

            previous = peak_scores[target]

            if previous is None or score > previous:

                peak_scores[target] = score

    activations = [
        event
        for event in warning_events
        if event["transition"] == "activated"
    ]

    missing_sensors = [
        sensor
        for sensor, ratio in coverage.items()
        if ratio == 0
    ]

    low_coverage_sensors = [
        sensor
        for sensor, ratio in coverage.items()
        if ratio < MIN_VALID_SENSOR_RATIO
    ]

    session_id = session[
        data["session_id_column"]
    ]

    return {
        "session_id": session_id,
        "source": session.get("source"),
        "recorded_samples": len(samples),
        "aligned_observations": len(observations),
        "sensor_coverage": coverage,
        "missing_sensors": missing_sensors,
        "low_coverage_sensors": low_coverage_sensors,
        "predictions_generated": (
            predictor.predictions_generated
        ),
        "quality_rejections": (
            predictor.quality_rejections
        ),
        "status_counts": dict(status_counts),
        "peak_prediction_scores": peak_scores,
        "warning_activations": len(activations),
        "warning_events": warning_events,
        "prediction_history": prediction_history,
        "status": (
            "evaluated"
            if prediction_history
            else "insufficient_data"
        ),
    }


def compare_diagnostic_events(
    session_results,
    recorded_events,
):

    results_by_id = {
        result["session_id"]: result
        for result in session_results
    }

    comparisons = []

    for event in recorded_events:

        session_id = event.get(
            "session_id",
            event.get("historical_session_id"),
        )

        fault = str(
            event.get(
                "fault_code",
                event.get("fault", ""),
            )
        ).upper()

        event_type = str(
            event.get(
                "event_type",
                event.get("transition", ""),
            )
        ).lower()

        target = FAULT_MAPPING.get(fault)

        if target is None:
            continue

        if event_type != "activated":
            continue

        if session_id not in results_by_id:
            continue

        elapsed_ms = event.get("elapsed_ms")

        if elapsed_ms is None:
            continue

        diagnostic_second = (
            float(elapsed_ms) / 1000.0
        )

        session = results_by_id[session_id]

        prior_warnings = [
            warning
            for warning in session["warning_events"]
            if warning["target"] == target
            and warning["transition"] == "activated"
            and 0 < (
                diagnostic_second
                - warning["timestamp_second"]
            ) <= 60
        ]

        if prior_warnings:

            first = min(
                prior_warnings,
                key=lambda warning: warning[
                    "timestamp_second"
                ],
            )

            lead = (
                diagnostic_second
                - first["timestamp_second"]
            )

        else:

            lead = None

        comparisons.append({
            "session_id": session_id,
            "target": target,
            "diagnostic_activation_second": (
                diagnostic_second
            ),
            "preceding_predictive_warning": (
                lead is not None
            ),
            "advance_warning_seconds": lead,
            "prediction_data_available": (
                session["predictions_generated"] > 0
            ),
        })

    return comparisons


def run_unit_tests():

    data = {
        "elapsed_column": "elapsed_ms",
        "telemetry_id_column": "id",
        "readings": {
            1: {"coolant_temp_f": 190.0},
            2: {"coolant_temp_f": 191.0},
            3: {"coolant_temp_f": 192.0},
        },
    }

    samples = [
        {"id": 1, "elapsed_ms": 100},
        {"id": 2, "elapsed_ms": 900},
        {"id": 3, "elapsed_ms": 2100},
    ]

    observations = align_samples(
        samples,
        data,
    )

    assert len(observations) == 2

    assert observations[0] == (
        0, {"coolant_temp_f": 191.0}
    )

    coverage = calculate_coverage(
        observations
    )

    assert np.isclose(
        coverage["coolant_temp_f"],
        2 / 3,
    )

    assert coverage["adapter_voltage"] == 0

    print("[PASS] Timestamp alignment tests")
    print("[PASS] Missing sensor accounting tests")


def main():

    started = time.perf_counter()

    print("=" * 90)
    print("DRIVESENSE HISTORICAL PREDICTION REPLAY")
    print("=" * 90)

    run_unit_tests()

    database = find_database()

    database_hash = calculate_sha256(
        database
    )

    print(f"Database: {database.name}")
    print("Database access: READ ONLY")

    data = read_database(database)

    print(
        f"Historical sessions: "
        f"{len(data['sessions'])}"
    )

    print(
        f"Recorded telemetry samples: "
        f"{len(data['telemetry'])}"
    )

    print(
        f"Recorded diagnostic events: "
        f"{len(data['events'])}"
    )

    predictor = DriveSensePredictor()

    grouped = defaultdict(list)

    for sample in data["telemetry"]:

        session_id = sample[
            data["telemetry_session_column"]
        ]

        grouped[session_id].append(sample)

    results = []

    for session in data["sessions"]:

        session_id = session[
            data["session_id_column"]
        ]

        result = replay_session(
            predictor,
            session,
            grouped[session_id],
            data,
        )

        results.append(result)

        print()
        print("-" * 90)

        print(f"SESSION {session_id}")

        print(
            f"Recorded samples: "
            f"{result['recorded_samples']}"
        )

        print(
            f"Aligned observations: "
            f"{result['aligned_observations']}"
        )

        print(
            f"Predictions generated: "
            f"{result['predictions_generated']}"
        )

        print(
            f"Quality rejections: "
            f"{result['quality_rejections']}"
        )

        print(
            f"Warning activations: "
            f"{result['warning_activations']}"
        )

        print(
            f"Status: {result['status']}"
        )

        print()
        print("Sensor coverage:")

        for sensor, ratio in result[
            "sensor_coverage"
        ].items():

            marker = (
                "OK"
                if ratio >= MIN_VALID_SENSOR_RATIO
                else "LOW"
            )

            print(
                f"  {sensor:<28}"
                f"{ratio:>8.1%}  {marker}"
            )

        for warning in result[
            "warning_events"
        ]:

            print(
                f"  [{warning['transition'].upper()}] "
                f"{warning['target']} at "
                f"{warning['timestamp_second']}s"
            )

    comparisons = compare_diagnostic_events(
        results,
        data["events"],
    )

    total_predictions = sum(
        result["predictions_generated"]
        for result in results
    )

    total_rejections = sum(
        result["quality_rejections"]
        for result in results
    )

    total_warnings = sum(
        result["warning_activations"]
        for result in results
    )

    evaluated_sessions = sum(
        result["status"] == "evaluated"
        for result in results
    )

    require_unchanged = (
        calculate_sha256(database)
        == database_hash
    )

    if not require_unchanged:

        raise RuntimeError(
            "Database file changed during replay"
        )

    elapsed = time.perf_counter() - started

    report = {
        "validation_stage": "19.8",
        "replay_version": REPLAY_VERSION,
        "replay_status": "completed",
        "database_filename": database.name,
        "database_fingerprint": database_hash,
        "database_file_unchanged": True,
        "database_access": "read_only",
        "historical_sessions": len(results),
        "evaluated_sessions": evaluated_sessions,
        "insufficient_data_sessions": (
            len(results) - evaluated_sessions
        ),
        "recorded_samples": len(data["telemetry"]),
        "recorded_diagnostic_events": len(
            data["events"]
        ),
        "predictions_generated": total_predictions,
        "quality_rejections": total_rejections,
        "warning_activations": total_warnings,
        "session_results": results,
        "diagnostic_comparisons": comparisons,
        "model_retrained": False,
        "configuration_modified": False,
        "real_vehicle_validation_performed": False,
        "historical_inference_demonstrated": (
            total_predictions > 0
        ),
        "execution_time_seconds": round(elapsed, 3),
        "limitations": [
            "Historical bench recordings only",
            "Missing readings are not fabricated",
            "Latest snapshot retained per second",
            "Snapshot timestamps quantized to seconds",
            "Diagnostic comparisons are exploratory",
            "Recorded diagnostic activation is not physical ground truth",
            "Session coverage does not guarantee window coverage",
            "Prediction scores are not calibrated probabilities",
            "No real vehicle reliability established",
        ],
    }

    temporary = REPORT_PATH.with_suffix(".tmp")

    with temporary.open(
        "w", encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=4,
            allow_nan=False,
        )

    temporary.replace(REPORT_PATH)

    print()
    print("=" * 90)
    print("HISTORICAL REPLAY SUMMARY")
    print("=" * 90)

    print(
        f"Evaluated sessions: "
        f"{evaluated_sessions}/{len(results)}"
    )

    print(f"Predictions: {total_predictions}")
    print(f"Quality rejections: {total_rejections}")
    print(f"Warning activations: {total_warnings}")

    print(
        f"Comparable diagnostic activations: "
        f"{len(comparisons)}"
    )

    for comparison in comparisons:

        print(
            f"Session {comparison['session_id']}: "
            f"{comparison['target']} | "
            f"Lead: "
            f"{comparison['advance_warning_seconds']}s"
        )

    print()
    print("Database unchanged: YES")
    print("Model retrained: NO")
    print("Missing data fabricated: NO")

    print(f"Execution time: {elapsed:.2f}s")
    print(f"Report: {REPORT_PATH}")

    if total_predictions:

        print("HISTORICAL INFERENCE DEMONSTRATED")

    else:

        print(
            "REPLAY COMPLETE - "
            "INSUFFICIENT COMPATIBLE TELEMETRY"
        )


if __name__ == "__main__":
    main()
