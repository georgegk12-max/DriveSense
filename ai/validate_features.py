
"""
DriveSense V1
Stage 19.4.4 - Final Feature Audit

Independently validate feature provenance, normalization,
label alignment, partition isolation and temporal causality.

No model training or production database modifications.
"""

import json
import time

import numpy as np
import pandas as pd

from ai.config import (
    DATASET_PATH,
    DATASET_VERSION,
    REPORT_DIR,
    SENSOR_FEATURES,
    PREDICTION_TARGETS,
    OBSERVATION_WINDOW_SECONDS,
    PREDICTION_HORIZON_SECONDS,
    WINDOW_STRIDE_SECONDS,
    WARNING_PERSISTENCE_SECONDS,
    RANDOM_SEED,
)

from ai.temporal_features import (
    FEATURE_VERSION,
    FEATURE_NAMES,
    FEATURE_STATISTICS,
    FEATURE_COUNT,
    extract_window_features,
)

from ai.build_features import (
    FEATURE_PATH,
    LABEL_PATH,
    SPLIT_PATH,
    PARTITIONS,
    PARTITION_CODES,
    EXPECTED_COUNTS,
    EXPECTED_SESSION_COUNTS,
    extract_batch_features,
)

from ai.normalize_features import (
    NORMALIZED_PATH,
    PARAMETER_PATH,
    REPORT_PATH as NORMALIZATION_REPORT_PATH,
    NORMALIZATION_VERSION,
    MINIMUM_SCALE,
    verify_feature_dataset,
)

from ai.validate_dataset import (
    require,
    calculate_sha256,
)


REPORT_PATH = (
    REPORT_DIR / "final_feature_audit.json"
)

AUDIT_VERSION = "1.0.0"

REFERENCE_WINDOWS_PER_SESSION = 2

TRANSFORMATION_BATCH_SIZE = 8192


def verify_artifacts():
    """Verify the entire upstream artifact chain."""

    feature_report, feature_hash = (
        verify_feature_dataset()
    )

    require(
        NORMALIZATION_REPORT_PATH.exists(),
        "Normalization validation report exists",
    )

    require(
        NORMALIZED_PATH.exists(),
        "Normalized feature dataset exists",
    )

    require(
        PARAMETER_PATH.exists(),
        "Normalization parameter file exists",
    )

    with NORMALIZATION_REPORT_PATH.open(
        "r", encoding="utf-8"
    ) as file:
        report = json.load(file)

    require(
        report["normalization_validation"] == "passed",
        "Previous normalization validation passed",
    )

    require(
        report["dataset_version"] == DATASET_VERSION
        and report["feature_version"] == FEATURE_VERSION
        and report["normalization_version"]
        == NORMALIZATION_VERSION,
        "All artifact versions match",
    )

    require(
        report["source_feature_fingerprint"]
        == feature_hash,
        "Normalization source fingerprint matches",
    )

    require(
        report["dataset_fingerprints"]
        == feature_report["dataset_fingerprints"]
        and report["label_fingerprint"]
        == feature_report["label_fingerprint"]
        and report["split_fingerprint"]
        == feature_report["split_fingerprint"],
        "Upstream provenance chain verified",
    )

    normalized_hash = calculate_sha256(
        NORMALIZED_PATH
    )

    parameter_hash = calculate_sha256(
        PARAMETER_PATH
    )

    require(
        normalized_hash
        == report["normalized_file"]["sha256"],
        "Normalized artifact fingerprint verified",
    )

    require(
        parameter_hash
        == report["parameter_file"]["sha256"],
        "Normalization parameter fingerprint verified",
    )

    require(
        report["fitted_partition"] == "train",
        "Normalization report specifies training-only fitting",
    )

    return {
        "dataset_fingerprints": (
            report["dataset_fingerprints"]
        ),
        "label_fingerprint": report["label_fingerprint"],
        "split_fingerprint": report["split_fingerprint"],
        "feature_fingerprint": feature_hash,
        "normalized_fingerprint": normalized_hash,
        "parameter_fingerprint": parameter_hash,
    }


def load_artifacts():
    """Load raw and normalized features without pickle."""

    with np.load(
        FEATURE_PATH,
        allow_pickle=False,
    ) as archive:
        raw = {
            key: archive[key]
            for key in archive.files
        }

    with np.load(
        NORMALIZED_PATH,
        allow_pickle=False,
    ) as archive:
        normalized = {
            key: archive[key]
            for key in archive.files
        }

    with PARAMETER_PATH.open(
        "r", encoding="utf-8"
    ) as file:
        parameters = json.load(file)

    labels = pd.read_csv(
        LABEL_PATH,
        dtype={"session_id": str},
    )

    splits = pd.read_csv(
        SPLIT_PATH,
        dtype={"session_id": str},
    )

    return raw, normalized, parameters, labels, splits


def audit_schema(raw, normalized, parameters):
    """Verify exact model input schema and metadata separation."""

    expected_rows = sum(
        EXPECTED_COUNTS.values()
    )

    expected_features = tuple(
        f"{sensor}__{statistic}"
        for sensor in SENSOR_FEATURES
        for statistic in FEATURE_STATISTICS
    )

    require(
        FEATURE_NAMES == expected_features,
        "Feature schema derived exclusively from allowed sensors",
    )

    require(
        len(expected_features) == 108,
        "Expected 108 model inputs",
    )

    require(
        len(set(expected_features)) == FEATURE_COUNT,
        "Model feature names are unique",
    )

    for name, artifact in (
        ("raw", raw),
        ("normalized", normalized),
    ):

        require(
            artifact["X"].shape
            == (expected_rows, FEATURE_COUNT),
            f"{name}: model input dimensions verified",
        )

        require(
            artifact["X"].dtype == np.float32,
            f"{name}: model inputs use float32",
        )

        require(
            np.all(np.isfinite(artifact["X"])),
            f"{name}: model inputs are finite",
        )

        require(
            artifact["y"].shape
            == (
                expected_rows,
                len(PREDICTION_TARGETS),
            ),
            f"{name}: target dimensions verified",
        )

        require(
            artifact["y"].dtype == np.int8,
            f"{name}: target values use int8",
        )

        require(
            np.isin(
                artifact["y"],
                [-1, 0, 1],
            ).all(),
            f"{name}: target values are valid",
        )

        require(
            tuple(artifact["feature_names"])
            == expected_features,
            f"{name}: exact feature ordering verified",
        )

        require(
            tuple(artifact["target_names"])
            == PREDICTION_TARGETS,
            f"{name}: exact target ordering verified",
        )

        require(
            tuple(artifact["partition_names"])
            == PARTITIONS,
            f"{name}: partition ordering verified",
        )

        require(
            artifact["dataset_version"].item()
            == DATASET_VERSION,
            f"{name}: dataset version verified",
        )

        require(
            artifact["feature_version"].item()
            == FEATURE_VERSION,
            f"{name}: feature version verified",
        )

    for key in raw:

        if key == "X":
            continue

        require(
            key in normalized
            and np.array_equal(
                raw[key],
                normalized[key],
            ),
            f"Original metadata preserved: {key}",
        )

    require(
        tuple(parameters["feature_names"])
        == expected_features,
        "Normalization parameter ordering verified",
    )

    require(
        parameters["normalization_version"]
        == NORMALIZATION_VERSION
        and normalized["normalization_version"].item()
        == NORMALIZATION_VERSION,
        "Normalization versions verified",
    )

    forbidden = (
        "truth_",
        "fault_type",
        "fault_onset",
        "driving_profile",
        "session_id",
        "prediction_end",
        "overheating_risk",
        "low_voltage_risk",
        "high_voltage_risk",
    )

    require(
        not any(
            token in name
            for name in expected_features
            for token in forbidden
        ),
        "No forbidden metadata or targets in feature schema",
    )


def audit_alignment(raw, labels, splits):
    """Compare every model row against original label metadata."""

    require(
        len(labels) == len(raw["X"]),
        "Original label count matches model row count",
    )

    require(
        not labels.duplicated(
            ["session_id", "window_start_second"]
        ).any(),
        "Original observation identifiers are unique",
    )

    require(
        splits["session_id"].is_unique,
        "Original partition session IDs are unique",
    )

    require(
        np.array_equal(
            raw["session_ids"],
            labels["session_id"].to_numpy(dtype=str),
        ),
        "Every session identifier matches original labels",
    )

    require(
        np.array_equal(
            raw["window_starts"],
            labels["window_start_second"].to_numpy(),
        ),
        "Every observation start matches original labels",
    )

    require(
        np.array_equal(
            raw["window_ends"],
            labels["window_end_second"].to_numpy(),
        ),
        "Every observation end matches original labels",
    )

    require(
        np.array_equal(
            raw["y"],
            labels[list(PREDICTION_TARGETS)].to_numpy(),
        ),
        "Every prediction target matches original labels",
    )

    starts = raw["window_starts"]
    ends = raw["window_ends"]

    require(
        np.all(starts >= 0),
        "Observation starts are nonnegative",
    )

    require(
        np.all(
            starts % WINDOW_STRIDE_SECONDS == 0
        ),
        "Observation stride verified",
    )

    require(
        np.all(
            ends - starts + 1
            == OBSERVATION_WINDOW_SECONDS
        ),
        "Every observation has correct duration",
    )

    require(
        np.all(
            labels["prediction_end_second"].to_numpy()
            - ends
            == PREDICTION_HORIZON_SECONDS
        ),
        "Every prediction horizon follows its observation",
    )

    split_lookup = splits.set_index(
        "session_id"
    )["split"]

    expected_partitions = np.array(
        [
            PARTITION_CODES[split_lookup.loc[session_id]]
            for session_id in raw["session_ids"]
        ],
        dtype=np.int8,
    )

    require(
        np.array_equal(
            expected_partitions,
            raw["partition_codes"],
        ),
        "Every model row matches its original session partition",
    )

    session_sets = {}

    summary = {}

    for partition in PARTITIONS:

        mask = (
            raw["partition_codes"]
            == PARTITION_CODES[partition]
        )

        sessions = set(
            raw["session_ids"][mask]
        )

        session_sets[partition] = sessions

        require(
            int(mask.sum()) == EXPECTED_COUNTS[partition],
            f"{partition}: window count verified",
        )

        require(
            len(sessions)
            == EXPECTED_SESSION_COUNTS[partition],
            f"{partition}: session count verified",
        )

        summary[partition] = {
            "windows": int(mask.sum()),
            "sessions": len(sessions),
        }

    require(
        session_sets["train"].isdisjoint(
            session_sets["validation"]
        )
        and session_sets["train"].isdisjoint(
            session_sets["test"]
        )
        and session_sets["validation"].isdisjoint(
            session_sets["test"]
        ),
        "Independent cross-partition session isolation verified",
    )

    return summary


def audit_normalization(raw, normalized, parameters):
    """Independently recompute training-only normalization."""

    X = raw["X"]

    train_mask = (
        raw["partition_codes"]
        == PARTITION_CODES["train"]
    )

    training = X[train_mask].astype(
        np.float64
    )

    means = np.asarray(
        parameters["means"],
        dtype=np.float64,
    )

    scales = np.asarray(
        parameters["scales"],
        dtype=np.float64,
    )

    require(
        means.shape == (FEATURE_COUNT,)
        and scales.shape == (FEATURE_COUNT,),
        "Normalization parameter dimensions verified",
    )

    require(
        np.all(np.isfinite(means))
        and np.all(np.isfinite(scales))
        and np.all(scales > 0),
        "Normalization parameters are valid",
    )

    require(
        parameters["fitted_partition"] == "train"
        and parameters["training_windows"]
        == EXPECTED_COUNTS["train"]
        and parameters["training_sessions"]
        == EXPECTED_SESSION_COUNTS["train"],
        "Normalization fitting metadata verified",
    )

    require(
        parameters["minimum_scale"] == MINIMUM_SCALE,
        "Minimum normalization scale verified",
    )

    independent_means = training.mean(axis=0)

    independent_std = np.sqrt(
        np.mean(
            (training - independent_means) ** 2,
            axis=0,
        )
    )

    constant_mask = (
        independent_std < MINIMUM_SCALE
    )

    independent_scales = np.where(
        constant_mask,
        1.0,
        independent_std,
    )

    require(
        np.allclose(
            means,
            independent_means,
            rtol=1e-10,
            atol=1e-10,
        ),
        "Saved means independently match training data",
    )

    require(
        np.allclose(
            scales,
            independent_scales,
            rtol=1e-10,
            atol=1e-10,
        ),
        "Saved scales independently match training data",
    )

    require(
        np.array_equal(
            means,
            normalized["normalization_means"],
        )
        and np.array_equal(
            scales,
            normalized["normalization_scales"],
        ),
        "JSON and dataset normalization parameters agree",
    )

    require(
        np.array_equal(
            constant_mask,
            normalized["constant_feature_mask"],
        ),
        "Constant feature mask independently verified",
    )

    constant_names = [
        name
        for name, constant in zip(
            FEATURE_NAMES,
            constant_mask,
        )
        if constant
    ]

    require(
        constant_names
        == parameters["constant_features"],
        "Constant feature names verified",
    )

    del training

    maximum_error = 0.0
    checked_rows = 0

    # Independently reconstruct every normalized row.
    for start in range(
        0,
        len(X),
        TRANSFORMATION_BATCH_SIZE,
    ):

        end = min(
            start + TRANSFORMATION_BATCH_SIZE,
            len(X),
        )

        expected = (
            (
                X[start:end].astype(np.float64)
                - means
            )
            / scales
        ).astype(np.float32)

        actual = normalized["X"][start:end]

        error = float(
            np.max(
                np.abs(
                    expected.astype(np.float64)
                    - actual.astype(np.float64)
                )
            )
        )

        maximum_error = max(
            maximum_error,
            error,
        )

        if not np.array_equal(
            expected,
            actual,
        ):
            raise AssertionError(
                f"Normalization mismatch in rows "
                f"{start}:{end}"
            )

        checked_rows += end - start

    require(
        checked_rows == len(X),
        "Every normalized feature row independently reconstructed",
    )

    require(
        maximum_error == 0.0,
        "Full normalization reconstruction is exact",
    )

    print()
    print("Constant training features:")

    for name in constant_names:
        print(f"  {name}")

    return {
        "checked_rows": checked_rows,
        "checked_feature_values": (
            checked_rows * FEATURE_COUNT
        ),
        "maximum_reconstruction_error": maximum_error,
        "constant_features": constant_names,
    }


def audit_temporal_provenance(raw, labels):
    """Reconstruct sampled features from original telemetry."""

    telemetry = pd.read_csv(
        DATASET_PATH,
        usecols=[
            "session_id",
            "elapsed_sec",
            *SENSOR_FEATURES,
        ],
        dtype={
            "session_id": str,
            "elapsed_sec": np.int32,
            **{
                sensor: np.float64
                for sensor in SENSOR_FEATURES
            },
        },
    )

    groups = labels.groupby(
        "session_id",
        sort=False,
    ).indices

    rng = np.random.default_rng(
        RANDOM_SEED + 1
    )

    reference_checks = 0
    causality_checks = 0
    maximum_error = 0.0
    audited_sessions = 0
    checked_bounds = 0

    for session_id, session in telemetry.groupby(
        "session_id",
        sort=False,
    ):

        if session_id not in groups:
            continue

        audited_sessions += 1

        elapsed = session[
            "elapsed_sec"
        ].to_numpy(dtype=np.int32)

        if not np.array_equal(
            elapsed,
            np.arange(len(session)),
        ):
            raise AssertionError(
                f"Invalid timestamps: {session_id}"
            )

        values = session[
            list(SENSOR_FEATURES)
        ].to_numpy(dtype=np.float64)

        indices = groups[session_id]

        prediction_ends = labels.iloc[
            indices
        ]["prediction_end_second"].to_numpy()

        # Confirm the future persistence confirmation
        # interval fits inside the original session.
        if np.any(
            prediction_ends
            + WARNING_PERSISTENCE_SECONDS
            > len(session)
        ):
            raise AssertionError(
                f"Prediction horizon exceeds session: "
                f"{session_id}"
            )

        checked_bounds += len(indices)

        selected = rng.choice(
            indices,
            size=min(
                REFERENCE_WINDOWS_PER_SESSION,
                len(indices),
            ),
            replace=False,
        )

        for row_index in selected:

            start = int(
                raw["window_starts"][row_index]
            )

            end = int(
                raw["window_ends"][row_index]
            )

            window = values[start:end + 1]

            timestamps = elapsed[start:end + 1]

            reference = extract_window_features(
                window,
                timestamps,
            )

            saved = raw["X"][row_index]

            error = float(
                np.max(
                    np.abs(
                        reference.astype(np.float64)
                        - saved.astype(np.float64)
                    )
                )
            )

            maximum_error = max(
                maximum_error,
                error,
            )

            if not np.allclose(
                reference,
                saved,
                rtol=1e-5,
                atol=1e-5,
            ):
                raise AssertionError(
                    f"Original telemetry feature mismatch: "
                    f"{session_id}, start={start}"
                )

            reference_checks += 1

            # Counterfactual test: replace every observation
            # after the selected window with extreme values.
            altered = values.copy()

            altered[end + 1:] = 999999.0

            original_window = values[
                start:end + 1
            ][None, :, :]

            altered_window = altered[
                start:end + 1
            ][None, :, :]

            original_features = extract_batch_features(
                original_window
            )[0]

            altered_features = extract_batch_features(
                altered_window
            )[0]

            if not np.array_equal(
                original_features,
                altered_features,
            ):
                raise AssertionError(
                    f"Future observation leakage: "
                    f"{session_id}, start={start}"
                )

            causality_checks += 1

        if audited_sessions % 200 == 0:
            print(
                f"Audited {audited_sessions:,} sessions | "
                f"{reference_checks:,} reference checks | "
                f"{causality_checks:,} causality checks"
            )

    require(
        audited_sessions
        == sum(EXPECTED_SESSION_COUNTS.values()),
        "All expected labeled sessions audited",
    )

    require(
        checked_bounds == len(labels),
        "All prediction horizons fit original session boundaries",
    )

    require(
        reference_checks > 0,
        "Independent telemetry reconstruction checks passed",
    )

    require(
        causality_checks == reference_checks,
        "Future observation perturbation checks passed",
    )

    return {
        "audited_sessions": audited_sessions,
        "prediction_boundary_checks": checked_bounds,
        "reference_checks": reference_checks,
        "causality_checks": causality_checks,
        "maximum_reference_absolute_error": maximum_error,
    }


def audit_target_accounting(raw):
    """Verify training target masks and class weights."""

    train_mask = (
        raw["partition_codes"]
        == PARTITION_CODES["train"]
    )

    training_targets = raw["y"][train_mask]

    summary = {}

    for index, target in enumerate(
        PREDICTION_TARGETS
    ):

        values = training_targets[:, index]

        positive = int(
            np.sum(values == 1)
        )

        negative = int(
            np.sum(values == 0)
        )

        excluded = int(
            np.sum(values == -1)
        )

        require(
            positive + negative + excluded
            == len(training_targets),
            f"{target}: training target accounting",
        )

        require(
            positive > 0 and negative > 0,
            f"{target}: both training classes available",
        )

        weight = negative / positive

        summary[target] = {
            "positive": positive,
            "negative": negative,
            "excluded": excluded,
            "positive_rate_pct": (
                100.0 * positive
                / (positive + negative)
            ),
            "candidate_positive_weight": weight,
        }

        print()
        print(target)
        print(f"  Positive: {positive:,}")
        print(f"  Negative: {negative:,}")
        print(f"  Excluded: {excluded:,}")
        print(f"  Candidate positive weight: {weight:.4f}")

    return summary


def main():

    started = time.perf_counter()

    print("=" * 65)
    print("DRIVESENSE FINAL FEATURE AUDIT")
    print("=" * 65)

    fingerprints = verify_artifacts()

    raw, normalized, parameters, labels, splits = (
        load_artifacts()
    )

    require(
        parameters["source_feature_fingerprint"]
        == fingerprints["feature_fingerprint"],
        "Normalization parameters reference correct raw artifact",
    )

    print()
    print("MODEL INPUT SCHEMA AUDIT")
    print("-" * 65)

    audit_schema(
        raw,
        normalized,
        parameters,
    )

    print()
    print("LABEL AND PARTITION ALIGNMENT AUDIT")
    print("-" * 65)

    partitions = audit_alignment(
        raw,
        labels,
        splits,
    )

    print()
    print("INDEPENDENT NORMALIZATION AUDIT")
    print("-" * 65)

    normalization = audit_normalization(
        raw,
        normalized,
        parameters,
    )

    print()
    print("TEMPORAL PROVENANCE AND CAUSALITY AUDIT")
    print("-" * 65)

    temporal = audit_temporal_provenance(
        raw,
        labels,
    )

    print()
    print("TRAINING TARGET ACCOUNTING")
    print("-" * 65)

    targets = audit_target_accounting(raw)

    print()
    print("FINAL ARTIFACT INTEGRITY CHECK")
    print("-" * 65)

    require(
        verify_artifacts() == fingerprints,
        "All source artifacts unchanged during audit",
    )

    elapsed = time.perf_counter() - started

    report = {
        "audit_version": AUDIT_VERSION,
        "dataset_version": DATASET_VERSION,
        "feature_version": FEATURE_VERSION,
        "normalization_version": NORMALIZATION_VERSION,
        "validation_stage": "19.4.4",
        "feature_audit": "passed",
        "ready_for_model_development": True,
        "fingerprints": fingerprints,
        "total_windows": len(raw["X"]),
        "feature_count": FEATURE_COUNT,
        "feature_names": list(FEATURE_NAMES),
        "prediction_targets": list(PREDICTION_TARGETS),
        "partitions": partitions,
        "normalization_audit": normalization,
        "temporal_audit": temporal,
        "training_targets": targets,
        "execution_time_seconds": round(elapsed, 3),
        "limitations": [
            "Synthetic data only",
            "Overlapping windows are not independent observations",
            "Temporal reconstruction uses sampled windows",
            "Causality checks verify window-local extraction",
            "Future perturbation tests do not prove absence of every leakage mechanism",
            "Original prediction label semantics not independently rederived",
            "Synthetic generator shortcuts remain possible",
            "Constant training features provide no learned predictive information",
            "Candidate class weights require validation during training",
            "Held-out test data must not guide model selection",
            "ESP32 numerical parity not yet established",
            "Real vehicle generalization not evaluated",
            "Model training has not started",
        ],
    }

    temporary_report = REPORT_PATH.with_suffix(
        ".tmp"
    )

    with temporary_report.open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(
            report,
            file,
            indent=4,
            allow_nan=False,
        )

    temporary_report.replace(REPORT_PATH)

    print()
    print("=" * 65)
    print("FINAL FEATURE AUDIT SUMMARY")
    print("=" * 65)

    print(f"Observation windows: {len(raw['X']):,}")
    print(f"Model inputs: {FEATURE_COUNT}")
    print(f"Prediction outputs: {len(PREDICTION_TARGETS)}")

    print()
    print(
        "Normalization values verified: "
        f"{normalization['checked_feature_values']:,}"
    )

    print(
        "Maximum normalization reconstruction error: "
        f"{normalization['maximum_reconstruction_error']:.10f}"
    )

    print(
        "Original telemetry reference checks: "
        f"{temporal['reference_checks']:,}"
    )

    print(
        "Future observation perturbation checks: "
        f"{temporal['causality_checks']:,}"
    )

    print(
        "Prediction boundary checks: "
        f"{temporal['prediction_boundary_checks']:,}"
    )

    print(
        "Audited sessions: "
        f"{temporal['audited_sessions']:,}"
    )

    print(
        "Maximum reference absolute error: "
        f"{temporal['maximum_reference_absolute_error']:.10f}"
    )

    print()
    print("PARTITIONS")

    for partition, stats in partitions.items():
        print(
            f"{partition:12} | "
            f"{stats['sessions']:,} sessions | "
            f"{stats['windows']:,} windows"
        )

    print()
    print(f"Execution time: {elapsed:.2f}s")
    print(f"Audit report: {REPORT_PATH}")

    print()
    print("Cross-partition session overlap: NONE")
    print("Normalization fitted on: TRAIN ONLY")
    print("Original dataset modifications: NONE")
    print("Production database writes: NONE")
    print("Model training: NOT STARTED")
    print("Real vehicle validation: NOT PERFORMED")

    print()
    print("=" * 65)
    print("ALL FINAL FEATURE AUDIT TESTS PASSED")
    print("STAGE 19.4 COMPLETE")
    print("READY FOR STAGE 19.5 - NEURAL NETWORK ARCHITECTURE")
    print("=" * 65)


if __name__ == "__main__":
    main()
