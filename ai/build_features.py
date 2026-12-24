
"""
DriveSense V1
Stage 19.4.2B - Full Dataset Feature Extraction

Build causal temporal features from validated telemetry.
Preserve session partitions and prediction labels.
"""

import json
import time

import numpy as np
import pandas as pd

from ai.config import (
    DATASET_PATH,
    DATASET_DIR,
    REPORT_DIR,
    DATASET_VERSION,
    SENSOR_FEATURES,
    PREDICTION_TARGETS,
    OBSERVATION_WINDOW_SECONDS,
    MIN_VALID_SENSOR_RATIO,
    PREDICTION_HORIZON_SECONDS,
    RANDOM_SEED,
)

from ai.temporal_features import (
    FEATURE_VERSION,
    FEATURE_NAMES,
    FEATURE_COUNT,
    FEATURE_STATISTICS,
    extract_window_features,
)

from ai.validate_dataset import (
    require,
    calculate_sha256,
)

from ai.analyze_dataset import (
    verify_dataset_fingerprints,
)


LABEL_PATH = DATASET_DIR / "prediction_labels.csv"
SPLIT_PATH = DATASET_DIR / "session_splits.csv"

LABEL_REPORT_PATH = (
    REPORT_DIR / "prediction_label_validation.json"
)

SPLIT_REPORT_PATH = (
    REPORT_DIR / "dataset_split_validation.json"
)

FEATURE_PATH = DATASET_DIR / "temporal_features.npz"

REPORT_PATH = (
    REPORT_DIR / "temporal_feature_validation.json"
)

PARTITIONS = ("train", "validation", "test")

PARTITION_CODES = {
    name: index
    for index, name in enumerate(PARTITIONS)
}

EXPECTED_COUNTS = {
    "train": 182154,
    "validation": 37732,
    "test": 38781,
}

EXPECTED_SESSION_COUNTS = {
    "train": 1400,
    "validation": 300,
    "test": 300,
}


def verify_inputs():
    """Verify upstream validation reports and file hashes."""

    fingerprints = verify_dataset_fingerprints()

    with LABEL_REPORT_PATH.open(
        "r", encoding="utf-8"
    ) as file:
        label_report = json.load(file)

    with SPLIT_REPORT_PATH.open(
        "r", encoding="utf-8"
    ) as file:
        split_report = json.load(file)

    require(
        label_report["label_validation"] == "passed",
        "Prediction label validation passed",
    )

    require(
        split_report["partition_validation"] == "passed",
        "Dataset partition validation passed",
    )

    require(
        label_report["dataset_version"] == DATASET_VERSION
        and split_report["dataset_version"] == DATASET_VERSION,
        "Dataset versions match",
    )

    require(
        label_report["dataset_fingerprints"] == fingerprints
        and split_report["dataset_fingerprints"] == fingerprints,
        "Upstream dataset fingerprints match",
    )

    label_hash = calculate_sha256(LABEL_PATH)
    split_hash = calculate_sha256(SPLIT_PATH)

    require(
        label_hash == label_report["labels_file"]["sha256"],
        "Prediction label fingerprint verified",
    )

    require(
        split_hash == split_report["split_file"]["sha256"],
        "Session partition fingerprint verified",
    )

    return fingerprints, label_hash, split_hash


def extract_batch_features(windows):
    """
    Extract features from multiple observation windows.

    Input shape:
        (number_of_windows, 30, 12)

    Output shape:
        (number_of_windows, 108)

    All calculations use only the observation window.
    """

    windows = np.asarray(windows, dtype=np.float64)

    if (
        windows.ndim != 3
        or windows.shape[1] != OBSERVATION_WINDOW_SECONDS
        or windows.shape[2] != len(SENSOR_FEATURES)
    ):
        raise ValueError("Invalid batch window dimensions")

    if len(windows) == 0:
        return np.empty(
            (0, FEATURE_COUNT),
            dtype=np.float32,
        )

    valid = np.isfinite(windows)

    counts = valid.sum(axis=1)
    availability = counts / OBSERVATION_WINDOW_SECONDS

    if np.any(availability < MIN_VALID_SENSOR_RATIO):
        raise ValueError(
            "Batch contains insufficient sensor availability"
        )

    # Relative timestamps preserve actual sample spacing.
    times = np.arange(
        OBSERVATION_WINDOW_SECONDS,
        dtype=np.float64,
    )[None, :, None]

    safe_values = np.where(valid, windows, 0.0)

    means = safe_values.sum(axis=1) / counts

    minimums = np.where(
        valid, windows, np.inf
    ).min(axis=1)

    maximums = np.where(
        valid, windows, -np.inf
    ).max(axis=1)

    centered_values = np.where(
        valid,
        windows - means[:, None, :],
        0.0,
    )

    standard_deviations = np.sqrt(
        np.sum(centered_values ** 2, axis=1)
        / counts
    )

    first_indices = np.argmax(valid, axis=1)

    last_indices = (
        OBSERVATION_WINDOW_SECONDS
        - 1
        - np.argmax(valid[:, ::-1, :], axis=1)
    )

    first_values = np.take_along_axis(
        windows,
        first_indices[:, None, :],
        axis=1,
    )[:, 0, :]

    latest_values = np.take_along_axis(
        windows,
        last_indices[:, None, :],
        axis=1,
    )[:, 0, :]

    changes = latest_values - first_values

    reading_ages = (
        OBSERVATION_WINDOW_SECONDS
        - 1
        - last_indices
    )

    # Least-squares regression slope.
    mean_times = (
        np.where(valid, times, 0.0).sum(axis=1)
        / counts
    )

    centered_times = np.where(
        valid,
        times - mean_times[:, None, :],
        0.0,
    )

    numerator = np.sum(
        centered_times * centered_values,
        axis=1,
    )

    denominator = np.sum(
        centered_times ** 2,
        axis=1,
    )

    slopes = np.divide(
        numerator,
        denominator,
        out=np.zeros_like(numerator),
        where=denominator > 0,
    )

    # Sensor-major ordering must match temporal_features.py.
    features = np.stack(
        [
            latest_values,
            means,
            minimums,
            maximums,
            standard_deviations,
            changes,
            slopes,
            availability,
            reading_ages,
        ],
        axis=-1,
    )

    features = features.reshape(
        len(windows),
        FEATURE_COUNT,
    ).astype(np.float32)

    if not np.all(np.isfinite(features)):
        raise ValueError("Non-finite batch features")

    return features


def run_batch_tests():
    """Compare optimized extraction with reference engine."""

    rng = np.random.default_rng(RANDOM_SEED)

    timestamps = np.arange(
        OBSERVATION_WINDOW_SECONDS,
        dtype=np.float64,
    )

    windows = rng.normal(
        loc=100.0,
        scale=20.0,
        size=(
            128,
            OBSERVATION_WINDOW_SECONDS,
            len(SENSOR_FEATURES),
        ),
    )

    # Introduce up to six missing readings per sensor.
    for window in windows:
        for sensor_index in range(len(SENSOR_FEATURES)):
            missing_count = int(rng.integers(0, 7))

            indices = rng.choice(
                OBSERVATION_WINDOW_SECONDS,
                size=missing_count,
                replace=False,
            )

            window[indices, sensor_index] = np.nan

    optimized = extract_batch_features(windows)

    reference = np.stack(
        [
            extract_window_features(window, timestamps)
            for window in windows
        ]
    )

    require(
        optimized.shape == reference.shape,
        "Batch and reference shapes match",
    )

    require(
        optimized.dtype == np.float32,
        "Batch output uses float32",
    )

    require(
        np.allclose(
            optimized,
            reference,
            rtol=1e-5,
            atol=1e-5,
        ),
        "Randomized batch/reference numerical parity",
    )

    constant_windows = np.full(
        (
            4,
            OBSERVATION_WINDOW_SECONDS,
            len(SENSOR_FEATURES),
        ),
        210.0,
    )

    constant_features = extract_batch_features(
        constant_windows
    ).reshape(
        4,
        len(SENSOR_FEATURES),
        len(FEATURE_STATISTICS),
    )

    require(
        np.all(constant_features[:, :, 4] == 0)
        and np.all(constant_features[:, :, 5] == 0)
        and np.all(constant_features[:, :, 6] == 0),
        "Constant windows have zero variation and slope",
    )

    invalid = windows[:1].copy()
    invalid[0, :7, 0] = np.nan

    try:
        extract_batch_features(invalid)
    except ValueError:
        rejected = True
    else:
        rejected = False

    require(
        rejected,
        "Invalid batch availability rejected",
    )

    require(
        np.array_equal(
            optimized,
            extract_batch_features(windows),
        ),
        "Batch extraction is deterministic",
    )


def load_inputs():
    """Load only permitted telemetry channels and metadata."""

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

    labels = pd.read_csv(
        LABEL_PATH,
        dtype={"session_id": str},
    )

    splits = pd.read_csv(
        SPLIT_PATH,
        dtype={"session_id": str},
    )

    require(
        len(labels) == sum(EXPECTED_COUNTS.values()),
        "Expected prediction window count",
    )

    require(
        not labels.duplicated(
            ["session_id", "window_start_second"]
        ).any(),
        "Prediction window identifiers are unique",
    )

    require(
        splits["session_id"].is_unique,
        "Session partition identifiers are unique",
    )

    require(
        set(splits["split"]) == set(PARTITIONS),
        "All expected partitions available",
    )

    require(
        set(labels["session_id"]).issubset(
            set(splits["session_id"])
        ),
        "Every labeled session has a partition",
    )

    require(
        set(splits["session_id"])
        == set(telemetry["session_id"]),
        "Telemetry and partition session IDs match",
    )

    require(
        np.isin(
            labels[list(PREDICTION_TARGETS)].to_numpy(),
            [-1, 0, 1],
        ).all(),
        "Prediction labels contain valid values",
    )

    return telemetry, labels, splits


def build_feature_matrix(telemetry, labels, splits):
    """Extract features while preserving exact label alignment."""

    total_windows = len(labels)

    feature_matrix = np.empty(
        (total_windows, FEATURE_COUNT),
        dtype=np.float32,
    )

    targets = labels[
        list(PREDICTION_TARGETS)
    ].to_numpy(dtype=np.int8)

    session_ids = labels[
        "session_id"
    ].to_numpy(dtype=str)

    window_starts = labels[
        "window_start_second"
    ].to_numpy(dtype=np.int32)

    window_ends = labels[
        "window_end_second"
    ].to_numpy(dtype=np.int32)

    split_lookup = splits.set_index(
        "session_id"
    )["split"].to_dict()

    partition_codes = np.array(
        [
            PARTITION_CODES[split_lookup[session_id]]
            for session_id in session_ids
        ],
        dtype=np.int8,
    )

    written = np.zeros(total_windows, dtype=bool)

    label_groups = labels.groupby(
        "session_id",
        sort=False,
    ).indices

    offsets = np.arange(
        OBSERVATION_WINDOW_SECONDS,
        dtype=np.int32,
    )

    reference_checks = 0
    processed_sessions = 0

    telemetry_groups = telemetry.groupby(
        "session_id",
        sort=False,
    )

    for session_id, session in telemetry_groups:

        processed_sessions += 1

        elapsed = session[
            "elapsed_sec"
        ].to_numpy(dtype=np.int32)

        if not np.array_equal(
            elapsed,
            np.arange(len(session)),
        ):
            raise ValueError(
                f"Invalid timestamps in {session_id}"
            )

        if session_id not in label_groups:
            continue

        row_indices = label_groups[session_id]

        starts = window_starts[row_indices]
        ends = window_ends[row_indices]

        if np.any(starts < 0):
            raise ValueError("Negative window start")

        if np.any(ends >= len(session)):
            raise ValueError("Window exceeds session bounds")

        if not np.all(
            ends - starts + 1
            == OBSERVATION_WINDOW_SECONDS
        ):
            raise ValueError("Incorrect window duration")

        prediction_ends = labels.iloc[
            row_indices
        ]["prediction_end_second"].to_numpy()

        if not np.all(
            prediction_ends - ends
            == PREDICTION_HORIZON_SECONDS
        ):
            raise ValueError("Incorrect prediction horizon")

        sensor_values = session[
            list(SENSOR_FEATURES)
        ].to_numpy(dtype=np.float64)

        # Gather exactly the observations inside each window.
        sample_indices = (
            starts[:, None] + offsets[None, :]
        )

        windows = sensor_values[sample_indices]

        batch_features = extract_batch_features(windows)

        # Verify availability against original label metadata.
        availability = np.isfinite(
            windows
        ).mean(axis=1).min(axis=1)

        expected_availability = labels.iloc[
            row_indices
        ]["minimum_sensor_availability"].to_numpy()

        if not np.allclose(
            availability,
            expected_availability,
            atol=1e-7,
            rtol=0,
        ):
            raise ValueError(
                f"Availability mismatch in {session_id}"
            )

        # Independently verify the first, middle and last
        # observation window from every labeled session.
        check_indices = sorted(
            {
                0,
                len(windows) // 2,
                len(windows) - 1,
            }
        )

        for index in check_indices:

            reference = extract_window_features(
                windows[index],
                elapsed[sample_indices[index]],
            )

            if not np.allclose(
                reference,
                batch_features[index],
                rtol=1e-5,
                atol=1e-5,
            ):
                raise AssertionError(
                    f"Reference mismatch: {session_id}, "
                    f"window {index}"
                )

            reference_checks += 1

        if np.any(written[row_indices]):
            raise AssertionError("Duplicate feature assignment")

        feature_matrix[row_indices] = batch_features
        written[row_indices] = True

        if processed_sessions % 200 == 0:
            print(
                f"Processed {processed_sessions:,} sessions | "
                f"{written.sum():,}/{total_windows:,} windows"
            )

    require(
        np.all(written),
        "Every labeled window received exactly one feature row",
    )

    require(
        np.all(np.isfinite(feature_matrix)),
        "Complete feature matrix contains finite values",
    )

    require(
        feature_matrix.shape
        == (total_windows, FEATURE_COUNT),
        "Complete feature matrix dimensions verified",
    )

    return {
        "X": feature_matrix,
        "y": targets,
        "session_ids": session_ids,
        "window_starts": window_starts,
        "window_ends": window_ends,
        "partition_codes": partition_codes,
        "reference_checks": reference_checks,
    }


def validate_partitions(data):
    """Verify partition isolation and feature/label accounting."""

    summary = {}
    session_sets = {}

    for partition in PARTITIONS:

        mask = (
            data["partition_codes"]
            == PARTITION_CODES[partition]
        )

        count = int(mask.sum())

        session_set = set(
            data["session_ids"][mask]
        )

        session_sets[partition] = session_set

        require(
            count == EXPECTED_COUNTS[partition],
            f"{partition}: expected window count",
        )

        require(
            len(session_set)
            == EXPECTED_SESSION_COUNTS[partition],
            f"{partition}: expected session count",
        )

        partition_targets = data["y"][mask]

        target_summary = {}

        for index, target in enumerate(PREDICTION_TARGETS):

            values = partition_targets[:, index]

            positive = int(np.sum(values == 1))
            negative = int(np.sum(values == 0))
            excluded = int(np.sum(values == -1))

            require(
                positive + negative + excluded == count,
                f"{partition}/{target}: label accounting",
            )

            require(
                positive > 0 and negative > 0,
                f"{partition}/{target}: both classes available",
            )

            target_summary[target] = {
                "positive": positive,
                "negative": negative,
                "excluded": excluded,
            }

        summary[partition] = {
            "sessions": len(session_set),
            "windows": count,
            "features": FEATURE_COUNT,
            "targets": target_summary,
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
        "No cross-partition session overlap",
    )

    return summary


def export_features(data):
    """Save features, labels and metadata as separate arrays."""

    temporary_path = FEATURE_PATH.with_suffix(".tmp.npz")

    np.savez(
        temporary_path,
        X=data["X"],
        y=data["y"],
        session_ids=data["session_ids"],
        window_starts=data["window_starts"],
        window_ends=data["window_ends"],
        partition_codes=data["partition_codes"],
        feature_names=np.asarray(FEATURE_NAMES, dtype=str),
        target_names=np.asarray(
            PREDICTION_TARGETS,
            dtype=str,
        ),
        partition_names=np.asarray(
            PARTITIONS,
            dtype=str,
        ),
        feature_version=np.asarray(FEATURE_VERSION),
        dataset_version=np.asarray(DATASET_VERSION),
    )

    # Validate the saved artifact before replacing the output.
    with np.load(
        temporary_path,
        allow_pickle=False,
    ) as saved:

        for key in (
            "X",
            "y",
            "session_ids",
            "window_starts",
            "window_ends",
            "partition_codes",
        ):
            require(
                np.array_equal(saved[key], data[key]),
                f"Saved array verified: {key}",
            )

        require(
            tuple(saved["feature_names"]) == FEATURE_NAMES,
            "Saved feature ordering verified",
        )

        require(
            tuple(saved["target_names"])
            == PREDICTION_TARGETS,
            "Saved target ordering verified",
        )

    temporary_path.replace(FEATURE_PATH)


def main():

    started = time.perf_counter()

    print("=" * 65)
    print("DRIVESENSE FULL DATASET FEATURE EXTRACTION")
    print("=" * 65)

    fingerprints, label_hash, split_hash = verify_inputs()

    print()
    print("BATCH EXTRACTION UNIT TESTS")
    print("-" * 65)

    run_batch_tests()

    print()
    print("LOADING VALIDATED DATA")
    print("-" * 65)

    telemetry, labels, splits = load_inputs()

    print(f"Telemetry rows: {len(telemetry):,}")
    print(f"Prediction windows: {len(labels):,}")

    print()
    print("EXTRACTING TEMPORAL FEATURES")
    print("-" * 65)

    data = build_feature_matrix(
        telemetry,
        labels,
        splits,
    )

    print()
    print("PARTITION VALIDATION")
    print("-" * 65)

    summary = validate_partitions(data)

    require(
        np.array_equal(
            data["y"],
            labels[list(PREDICTION_TARGETS)].to_numpy(),
        ),
        "Original prediction label alignment preserved",
    )

    # Recheck upstream files before publishing results.
    require(
        verify_dataset_fingerprints() == fingerprints
        and calculate_sha256(LABEL_PATH) == label_hash
        and calculate_sha256(SPLIT_PATH) == split_hash,
        "Source files unchanged during extraction",
    )

    print()
    print("EXPORTING FEATURE DATASET")
    print("-" * 65)

    export_features(data)

    elapsed = time.perf_counter() - started

    report = {
        "dataset_version": DATASET_VERSION,
        "feature_version": FEATURE_VERSION,
        "validation_stage": "19.4.2B",
        "feature_validation": "passed",
        "dataset_fingerprints": fingerprints,
        "label_fingerprint": label_hash,
        "split_fingerprint": split_hash,
        "observation_seconds": OBSERVATION_WINDOW_SECONDS,
        "sensor_channels": len(SENSOR_FEATURES),
        "features_per_sensor": len(FEATURE_STATISTICS),
        "feature_count": FEATURE_COUNT,
        "feature_names": list(FEATURE_NAMES),
        "prediction_targets": list(PREDICTION_TARGETS),
        "total_windows": len(labels),
        "feature_dtype": str(data["X"].dtype),
        "feature_shape": list(data["X"].shape),
        "reference_parity_checks": data["reference_checks"],
        "partitions": summary,
        "normalization_applied": False,
        "feature_file": {
            "filename": FEATURE_PATH.name,
            "bytes": FEATURE_PATH.stat().st_size,
            "sha256": calculate_sha256(FEATURE_PATH),
        },
        "execution_time_seconds": round(elapsed, 3),
        "limitations": [
            "Synthetic telemetry only",
            "Observation windows overlap within sessions",
            "Features are not normalized",
            "ESP32 numerical parity not yet validated",
            "Live sensor sampling behavior not yet validated",
            "Model training and evaluation not started",
        ],
    }

    temporary_report = REPORT_PATH.with_suffix(".tmp")

    with temporary_report.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(report, file, indent=4)

    temporary_report.replace(REPORT_PATH)

    print()
    print("=" * 65)
    print("TEMPORAL FEATURE DATASET SUMMARY")
    print("=" * 65)

    for partition, stats in summary.items():
        print(
            f"{partition:12} | "
            f"{stats['sessions']:,} sessions | "
            f"{stats['windows']:,} windows"
        )

    print()
    print(f"Feature matrix: {data['X'].shape}")
    print(f"Target matrix:  {data['y'].shape}")
    print(f"Feature values: {data['X'].size:,}")

    print(
        f"Reference parity checks: "
        f"{data['reference_checks']:,}"
    )

    print(
        f"Feature matrix memory: "
        f"{data['X'].nbytes / 1024**2:.2f} MiB"
    )

    print(
        f"Saved dataset size: "
        f"{FEATURE_PATH.stat().st_size / 1024**2:.2f} MiB"
    )

    print(f"Execution time: {elapsed:.2f}s")

    print()
    print(f"Feature dataset: {FEATURE_PATH}")
    print(f"Validation report: {REPORT_PATH}")

    print()
    print("Normalization: NOT APPLIED")
    print("Model training: NOT STARTED")
    print("Original dataset modifications: NONE")
    print("Production database writes: NONE")

    print()
    print("=" * 65)
    print("ALL TEMPORAL FEATURE DATASET TESTS PASSED")
    print("=" * 65)


if __name__ == "__main__":
    main()
