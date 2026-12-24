
"""
DriveSense V1
Dataset Structural Integrity Validator

Independently verifies the exported synthetic
telemetry dataset and session manifest.

Read-only validation. No dataset modifications.
"""

import hashlib
import json
import time

import numpy as np
import pandas as pd

from ai.config import (
    DATASET_PATH,
    MANIFEST_PATH,
    REPORT_DIR,
    DATASET_VERSION,
    TOTAL_SESSIONS,
    SENSOR_FEATURES,
    FAULT_TYPES,
    DRIVING_PROFILES,
    MIN_SESSION_SECONDS,
    MAX_SESSION_SECONDS,
    NORMAL_SESSION_RATIO,
)

from ai.generate_dataset import (
    TELEMETRY_COLUMNS,
    MANIFEST_COLUMNS,
    GROUND_TRUTH_FIELDS,
)


# ==========================================================
# VERIFICATION UTILITIES
# ==========================================================

def require(condition, message):

    if not condition:

        raise AssertionError(
            f"[FAIL] {message}"
        )

    print(
        f"[PASS] {message}",
        flush=True,
    )


def calculate_sha256(path):

    digest = hashlib.sha256()

    with path.open("rb") as file:

        while True:

            block = file.read(
                1024 * 1024
            )

            if not block:
                break

            digest.update(block)

    return digest.hexdigest()


# ==========================================================
# LOAD EXPORTED DATASET
# ==========================================================

def load_dataset():

    require(
        DATASET_PATH.is_file(),
        "Telemetry dataset exists",
    )

    require(
        MANIFEST_PATH.is_file(),
        "Session manifest exists",
    )

    print("\nLoading telemetry dataset...")

    started = time.perf_counter()

    numeric_columns = (
        *SENSOR_FEATURES,
        *(
            f"truth_{feature}"
            for feature in GROUND_TRUTH_FIELDS
        ),
    )

    dtypes = {
        column: np.float64
        for column in numeric_columns
    }

    dtypes["elapsed_sec"] = np.int32
    dtypes["session_id"] = "string"

    telemetry = pd.read_csv(
        DATASET_PATH,
        dtype=dtypes,
    )

    manifest = pd.read_csv(
        MANIFEST_PATH,
        dtype={
            "session_id": "string",
            "session_seed": "int64",
        },
    )

    elapsed = (
        time.perf_counter()
        - started
    )

    print(
        f"Telemetry rows: "
        f"{len(telemetry):,}"
    )

    print(
        f"Manifest rows:  "
        f"{len(manifest):,}"
    )

    print(
        f"Loading time:   "
        f"{elapsed:.2f}s"
    )

    return telemetry, manifest


# ==========================================================
# SCHEMA VALIDATION
# ==========================================================

def validate_schema(
    telemetry,
    manifest,
):

    print("\nSCHEMA VALIDATION")

    require(
        tuple(telemetry.columns)
        == TELEMETRY_COLUMNS,
        "Telemetry column schema matches",
    )

    require(
        tuple(manifest.columns)
        == MANIFEST_COLUMNS,
        "Manifest column schema matches",
    )

    require(
        len(manifest) == TOTAL_SESSIONS,
        "Expected manifest session count",
    )

    require(
        manifest["dataset_version"]
        .eq(DATASET_VERSION)
        .all(),
        "Dataset version is consistent",
    )

    require(
        manifest["source"]
        .eq("Synthetic")
        .all(),
        "All sessions identified as synthetic",
    )

    require(
        telemetry["session_id"]
        .notna()
        .all(),
        "No missing telemetry session IDs",
    )

    require(
        manifest["session_id"]
        .notna()
        .all(),
        "No missing manifest session IDs",
    )

    require(
        manifest["session_id"].is_unique,
        "Manifest session IDs are unique",
    )

    require(
        manifest["session_seed"].is_unique,
        "Session random seeds are unique",
    )

    expected_ids = {
        f"SYN_{index:06d}"
        for index in range(
            1,
            TOTAL_SESSIONS + 1,
        )
    }

    require(
        set(manifest["session_id"])
        == expected_ids,
        "Complete expected session ID sequence",
    )


# ==========================================================
# SESSION RELATIONSHIPS
# ==========================================================

def validate_session_relationships(
    telemetry,
    manifest,
):

    print("\nSESSION RELATIONSHIPS")

    telemetry_ids = set(
        telemetry["session_id"]
    )

    manifest_ids = set(
        manifest["session_id"]
    )

    require(
        telemetry_ids == manifest_ids,
        "Telemetry and manifest session IDs match",
    )

    require(
        not telemetry.duplicated(
            subset=[
                "session_id",
                "elapsed_sec",
            ]
        ).any(),
        "No duplicate session timestamps",
    )

    require(
        manifest["duration_seconds"]
        .between(
            MIN_SESSION_SECONDS,
            MAX_SESSION_SECONDS,
        )
        .all(),
        "All session durations within bounds",
    )

    require(
        manifest["duration_seconds"]
        .eq(manifest["sample_count"])
        .all(),
        "Duration and sample counts agree",
    )

    require(
        int(manifest["sample_count"].sum())
        == len(telemetry),
        "Total manifest sample count matches CSV",
    )

    actual_counts = (
        telemetry.groupby("session_id")
        .size()
        .sort_index()
    )

    expected_counts = (
        manifest.set_index("session_id")
        ["sample_count"]
        .sort_index()
    )

    require(
        np.array_equal(
            actual_counts.to_numpy(),
            expected_counts.to_numpy(),
        ),
        "Every individual session count matches",
    )


# ==========================================================
# TIME SEQUENCE VALIDATION
# ==========================================================

def validate_time_sequences(
    telemetry,
):

    print("\nTIME SEQUENCE VALIDATION")

    grouped = telemetry.groupby(
        "session_id",
        sort=False,
    )

    expected_elapsed = (
        grouped.cumcount()
        .to_numpy()
    )

    actual_elapsed = telemetry[
        "elapsed_sec"
    ].to_numpy()

    require(
        np.array_equal(
            actual_elapsed,
            expected_elapsed,
        ),
        "Every session has a continuous "
        "one-second timeline",
    )

    session_changes = (
        telemetry["session_id"]
        .ne(
            telemetry["session_id"]
            .shift()
        )
        .fillna(True)
    )

    require(
        int(session_changes.sum())
        == TOTAL_SESSIONS,
        "Sessions occupy contiguous CSV blocks",
    )

    require(
        np.all(actual_elapsed >= 0),
        "No negative elapsed timestamps",
    )


# ==========================================================
# SENSOR DATA INTEGRITY
# ==========================================================

def validate_sensor_integrity(
    telemetry,
    manifest,
):

    print("\nSENSOR DATA INTEGRITY")

    observed = telemetry[
        list(SENSOR_FEATURES)
    ].to_numpy()

    require(
        not np.isinf(observed).any(),
        "No infinite observed measurements",
    )

    require(
        observed.size
        == int(
            manifest["total_measurements"]
            .sum()
        ),
        "Total sensor measurement count matches",
    )

    for feature in GROUND_TRUTH_FIELDS:

        column = f"truth_{feature}"

        values = telemetry[
            column
        ].to_numpy()

        require(
            np.isfinite(values).all(),
            f"Complete finite ground truth: {feature}",
        )

    missing_per_row = np.isnan(
        observed
    ).sum(axis=1)

    actual_missing = int(
        missing_per_row.sum()
    )

    expected_missing = int(
        manifest["missing_measurements"]
        .sum()
    )

    require(
        actual_missing == expected_missing,
        "Total missing measurement count matches",
    )

    missing_by_session = (
        pd.Series(
            missing_per_row,
            index=telemetry.index,
        )
        .groupby(
            telemetry["session_id"]
        )
        .sum()
        .sort_index()
    )

    expected_by_session = (
        manifest.set_index("session_id")
        ["missing_measurements"]
        .sort_index()
    )

    require(
        np.array_equal(
            missing_by_session.to_numpy(),
            expected_by_session.to_numpy(),
        ),
        "Missing counts match for every session",
    )

    expected_measurements = (
        manifest["sample_count"]
        * len(SENSOR_FEATURES)
    )

    require(
        manifest["total_measurements"]
        .eq(expected_measurements)
        .all(),
        "Per-session measurement totals match",
    )

    calculated_availability = (
        100.0
        * (
            manifest["total_measurements"]
            - manifest["missing_measurements"]
        )
        / manifest["total_measurements"]
    )

    require(
        np.allclose(
            calculated_availability,
            manifest["availability_pct"],
            atol=1e-8,
            rtol=0,
        ),
        "Per-session availability statistics match",
    )

    availability = (
        100.0
        * (observed.size - actual_missing)
        / observed.size
    )

    print("\nPER-SENSOR AVAILABILITY")

    for index, feature in enumerate(
        SENSOR_FEATURES
    ):

        valid = int(
            np.isfinite(
                observed[:, index]
            ).sum()
        )

        percentage = (
            valid / len(telemetry)
            * 100.0
        )

        print(
            f"{feature:30s} "
            f"{percentage:6.2f}%"
        )

    return {
        "total_measurements": int(
            observed.size
        ),
        "missing_measurements": actual_missing,
        "availability_pct": float(
            availability
        ),
    }


# ==========================================================
# MANIFEST INTEGRITY
# ==========================================================

def validate_manifest(
    telemetry,
    manifest,
):

    print("\nMANIFEST INTEGRITY")

    require(
        manifest["fault_type"]
        .isin(FAULT_TYPES)
        .all(),
        "All fault types recognized",
    )

    require(
        manifest["driving_profile"]
        .isin(DRIVING_PROFILES)
        .all(),
        "All driving profiles recognized",
    )

    normal_count = int(
        manifest["fault_type"]
        .eq("normal")
        .sum()
    )

    expected_normal = int(
        round(
            TOTAL_SESSIONS
            * NORMAL_SESSION_RATIO
        )
    )

    require(
        normal_count == expected_normal,
        "Expected normal session distribution",
    )

    fault_counts = (
        manifest["fault_type"]
        .value_counts()
    )

    abnormal_counts = [
        int(fault_counts.get(fault, 0))
        for fault in FAULT_TYPES
        if fault != "normal"
    ]

    require(
        max(abnormal_counts)
        - min(abnormal_counts) <= 1,
        "Balanced injected fault distribution",
    )

    profile_counts = (
        manifest["driving_profile"]
        .value_counts()
        .reindex(
            DRIVING_PROFILES,
            fill_value=0,
        )
    )

    require(
        int(profile_counts.max())
        - int(profile_counts.min()) <= 1,
        "Balanced driving profile distribution",
    )

    groups = telemetry.groupby(
        "session_id",
        sort=False,
    )

    total_outages = 0

    print("\nChecking communication outage records...")

    for row in manifest.itertuples(
        index=False
    ):

        outages = json.loads(
            row.communication_outages
        )

        if len(outages) != (
            row.communication_outage_count
        ):

            raise AssertionError(
                f"Outage count mismatch: "
                f"{row.session_id}"
            )

        session = groups.get_group(
            row.session_id
        )

        values = session[
            list(SENSOR_FEATURES)
        ].to_numpy()

        for outage in outages:

            start = outage[
                "start_second"
            ]

            end = outage[
                "end_second_exclusive"
            ]

            if not (
                0 <= start < end
                <= row.sample_count
            ):

                raise AssertionError(
                    f"Invalid outage bounds: "
                    f"{row.session_id}"
                )

            if (
                end - start
                != outage["duration_seconds"]
            ):

                raise AssertionError(
                    f"Outage duration mismatch: "
                    f"{row.session_id}"
                )

            if not np.isnan(
                values[start:end]
            ).all():

                raise AssertionError(
                    f"Outage contains valid readings: "
                    f"{row.session_id}"
                )

        total_outages += len(outages)

        for field in (
            "vehicle_parameters",
            "physics_parameters",
            "sensor_biases",
        ):

            parsed = json.loads(
                getattr(row, field)
            )

            if not isinstance(
                parsed,
                dict,
            ):

                raise AssertionError(
                    f"Invalid metadata: "
                    f"{row.session_id} / {field}"
                )

    require(
        total_outages
        == int(
            manifest["communication_outage_count"]
            .sum()
        ),
        "All communication outage records verified",
    )

    print(
        f"Verified outage records: "
        f"{total_outages:,}"
    )

    require(
        True,
        "All JSON metadata objects readable",
    )

    return {
        "communication_outages": total_outages,
        "fault_distribution": {
            key: int(value)
            for key, value
            in fault_counts.items()
        },
        "profile_distribution": {
            key: int(value)
            for key, value
            in profile_counts.items()
        },
    }


# ==========================================================
# VALIDATION REPORT
# ==========================================================

def save_validation_report(
    telemetry,
    manifest,
    sensor_summary,
    manifest_summary,
):

    print("\nCalculating dataset fingerprints...")

    report = {
        "dataset_version": DATASET_VERSION,

        "validation_stage": "19.3.1",

        "structural_validation": "passed",

        "source": "Synthetic",

        "sessions": len(manifest),

        "telemetry_rows": len(telemetry),

        **sensor_summary,

        **manifest_summary,

        "files": {
            "telemetry": {
                "filename": DATASET_PATH.name,
                "bytes": (
                    DATASET_PATH.stat().st_size
                ),
                "sha256": calculate_sha256(
                    DATASET_PATH
                ),
            },

            "manifest": {
                "filename": MANIFEST_PATH.name,
                "bytes": (
                    MANIFEST_PATH.stat().st_size
                ),
                "sha256": calculate_sha256(
                    MANIFEST_PATH
                ),
            },
        },
    }

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    report_path = (
        REPORT_DIR
        / "dataset_structural_validation.json"
    )

    report_path.write_text(
        json.dumps(
            report,
            indent=4,
        ),
        encoding="utf-8",
    )

    print(
        f"Validation report: {report_path}"
    )

    print(
        "\nTelemetry SHA-256: "
        + report["files"]["telemetry"]["sha256"]
    )

    print(
        "Manifest SHA-256:  "
        + report["files"]["manifest"]["sha256"]
    )


# ==========================================================
# MAIN VALIDATION PIPELINE
# ==========================================================

def main():

    started = time.perf_counter()

    print("=" * 65)
    print("DRIVESENSE V1 - DATASET STRUCTURAL VALIDATION")
    print("=" * 65)

    telemetry, manifest = load_dataset()

    validate_schema(
        telemetry,
        manifest,
    )

    validate_session_relationships(
        telemetry,
        manifest,
    )

    validate_time_sequences(
        telemetry,
    )

    sensor_summary = (
        validate_sensor_integrity(
            telemetry,
            manifest,
        )
    )

    manifest_summary = validate_manifest(
        telemetry,
        manifest,
    )

    save_validation_report(
        telemetry,
        manifest,
        sensor_summary,
        manifest_summary,
    )

    elapsed = (
        time.perf_counter()
        - started
    )

    print("\n" + "=" * 65)
    print("STRUCTURAL VALIDATION SUMMARY")
    print("=" * 65)

    print(
        f"Sessions verified:    "
        f"{len(manifest):,}"
    )

    print(
        f"Rows verified:        "
        f"{len(telemetry):,}"
    )

    print(
        f"Measurements verified: "
        f"{sensor_summary['total_measurements']:,}"
    )

    print(
        f"Missing measurements: "
        f"{sensor_summary['missing_measurements']:,}"
    )

    print(
        f"Sensor availability:  "
        f"{sensor_summary['availability_pct']:.2f}%"
    )

    print(
        f"Validation time:      "
        f"{elapsed:.2f}s"
    )

    print("\nDataset modifications: NONE")
    print("Production database writes: NONE")

    print("\n" + "=" * 65)
    print("ALL DATASET STRUCTURAL TESTS PASSED")
    print("=" * 65)


if __name__ == "__main__":
    main()
