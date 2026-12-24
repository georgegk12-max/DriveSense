
"""
DriveSense V1
Stage 19.4.3 - Training-Only Feature Normalization

Fit normalization parameters exclusively on training data.
Preserve validation and test partition independence.
Export reusable normalization parameters for inference.
"""

import json
import time

import numpy as np

from ai.config import (
    DATASET_DIR,
    REPORT_DIR,
    DATASET_VERSION,
    PREDICTION_TARGETS,
    RANDOM_SEED,
)

from ai.temporal_features import (
    FEATURE_VERSION,
    FEATURE_NAMES,
    FEATURE_COUNT,
)

from ai.build_features import (
    FEATURE_PATH,
    REPORT_PATH as FEATURE_REPORT_PATH,
    PARTITIONS,
    PARTITION_CODES,
    EXPECTED_COUNTS,
    EXPECTED_SESSION_COUNTS,
    verify_inputs,
)

from ai.validate_dataset import (
    require,
    calculate_sha256,
)


NORMALIZATION_VERSION = "1.0.0"

NORMALIZED_PATH = (
    DATASET_DIR / "normalized_features.npz"
)

PARAMETER_PATH = (
    DATASET_DIR / "normalization_parameters.json"
)

REPORT_PATH = (
    REPORT_DIR / "normalization_validation.json"
)

MINIMUM_SCALE = 1e-8


def verify_feature_dataset():
    """Verify feature artifact and upstream fingerprints."""

    fingerprints, label_hash, split_hash = verify_inputs()

    require(
        FEATURE_REPORT_PATH.exists(),
        "Feature validation report exists",
    )

    require(
        FEATURE_PATH.exists(),
        "Temporal feature dataset exists",
    )

    with FEATURE_REPORT_PATH.open(
        "r", encoding="utf-8"
    ) as file:
        report = json.load(file)

    require(
        report["feature_validation"] == "passed",
        "Previous feature validation passed",
    )

    require(
        report["dataset_version"] == DATASET_VERSION,
        "Feature dataset version matches",
    )

    require(
        report["feature_version"] == FEATURE_VERSION,
        "Feature extraction version matches",
    )

    require(
        report["dataset_fingerprints"] == fingerprints,
        "Original dataset fingerprints match",
    )

    require(
        report["label_fingerprint"] == label_hash,
        "Prediction label fingerprint matches",
    )

    require(
        report["split_fingerprint"] == split_hash,
        "Partition fingerprint matches",
    )

    require(
        report["normalization_applied"] is False,
        "Source features have not been normalized",
    )

    feature_hash = calculate_sha256(FEATURE_PATH)

    require(
        feature_hash == report["feature_file"]["sha256"],
        "Temporal feature fingerprint verified",
    )

    return report, feature_hash


def load_feature_dataset():
    """Load feature arrays and verify their structure."""

    with np.load(
        FEATURE_PATH,
        allow_pickle=False,
    ) as archive:

        data = {
            key: archive[key]
            for key in archive.files
        }

    X = data["X"]
    y = data["y"]

    expected_rows = sum(EXPECTED_COUNTS.values())

    require(
        X.shape == (expected_rows, FEATURE_COUNT),
        "Feature matrix dimensions verified",
    )

    require(
        y.shape == (
            expected_rows,
            len(PREDICTION_TARGETS),
        ),
        "Target matrix dimensions verified",
    )

    require(
        X.dtype == np.float32,
        "Source features use float32",
    )

    require(
        np.all(np.isfinite(X)),
        "Source features contain finite values",
    )

    require(
        np.isin(y, [-1, 0, 1]).all(),
        "Target values are valid",
    )

    require(
        tuple(data["feature_names"]) == FEATURE_NAMES,
        "Feature ordering verified",
    )

    require(
        tuple(data["target_names"]) == PREDICTION_TARGETS,
        "Prediction target ordering verified",
    )

    require(
        tuple(data["partition_names"]) == PARTITIONS,
        "Partition ordering verified",
    )

    require(
        data["feature_version"].item() == FEATURE_VERSION,
        "Stored feature version verified",
    )

    require(
        data["dataset_version"].item() == DATASET_VERSION,
        "Stored dataset version verified",
    )

    for key in (
        "session_ids",
        "window_starts",
        "window_ends",
        "partition_codes",
    ):
        require(
            data[key].shape == (expected_rows,),
            f"Metadata dimensions verified: {key}",
        )

    require(
        np.isin(
            data["partition_codes"],
            list(PARTITION_CODES.values()),
        ).all(),
        "Partition codes are valid",
    )

    session_sets = {}

    for partition in PARTITIONS:

        mask = (
            data["partition_codes"]
            == PARTITION_CODES[partition]
        )

        require(
            int(mask.sum()) == EXPECTED_COUNTS[partition],
            f"{partition}: window count verified",
        )

        session_sets[partition] = set(
            data["session_ids"][mask]
        )

        require(
            len(session_sets[partition])
            == EXPECTED_SESSION_COUNTS[partition],
            f"{partition}: session count verified",
        )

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
        "Session partitions remain isolated",
    )

    return data


def fit_normalizer(X_train):
    """
    Calculate feature statistics from training data only.

    Constant or near-constant features receive a scale of 1.
    """

    X_train = np.asarray(
        X_train,
        dtype=np.float64,
    )

    if X_train.ndim != 2:
        raise ValueError("Expected a two-dimensional matrix")

    if X_train.shape[0] == 0:
        raise ValueError("Training matrix is empty")

    if not np.all(np.isfinite(X_train)):
        raise ValueError("Training matrix contains invalid values")

    means = np.mean(
        X_train,
        axis=0,
        dtype=np.float64,
    )

    standard_deviations = np.std(
        X_train,
        axis=0,
        ddof=0,
        dtype=np.float64,
    )

    constant_mask = (
        standard_deviations < MINIMUM_SCALE
    )

    scales = np.where(
        constant_mask,
        1.0,
        standard_deviations,
    )

    return means, scales, constant_mask


def apply_normalizer(X, means, scales):
    """Apply previously fitted normalization parameters."""

    X = np.asarray(X, dtype=np.float64)
    means = np.asarray(means, dtype=np.float64)
    scales = np.asarray(scales, dtype=np.float64)

    if X.ndim != 2:
        raise ValueError("Expected a two-dimensional matrix")

    if (
        means.shape != (X.shape[1],)
        or scales.shape != (X.shape[1],)
    ):
        raise ValueError("Normalization parameter shape mismatch")

    if not np.all(np.isfinite(means)):
        raise ValueError("Invalid normalization means")

    if not np.all(np.isfinite(scales)):
        raise ValueError("Invalid normalization scales")

    if np.any(scales <= 0):
        raise ValueError("Normalization scales must be positive")

    if not np.all(np.isfinite(X)):
        raise ValueError("Input features contain invalid values")

    normalized = (
        (X - means) / scales
    ).astype(np.float32)

    if not np.all(np.isfinite(normalized)):
        raise ValueError("Normalization produced invalid values")

    return normalized


def run_unit_tests():
    """Verify normalization mathematics and partition isolation."""

    training = np.array(
        [
            [10.0, 100.0, 7.0],
            [20.0, 200.0, 7.0],
            [30.0, 300.0, 7.0],
        ],
        dtype=np.float32,
    )

    means, scales, constant_mask = fit_normalizer(
        training
    )

    require(
        np.allclose(means, [20.0, 200.0, 7.0]),
        "Training means calculated correctly",
    )

    require(
        np.array_equal(
            constant_mask,
            [False, False, True],
        ),
        "Constant features detected",
    )

    require(
        scales[2] == 1.0,
        "Constant feature receives safe scale",
    )

    normalized = apply_normalizer(
        training,
        means,
        scales,
    )

    require(
        np.allclose(
            normalized.mean(axis=0),
            0.0,
            atol=1e-6,
        ),
        "Normalized training means approach zero",
    )

    require(
        np.allclose(
            normalized[:, :2].std(axis=0),
            1.0,
            atol=1e-6,
        ),
        "Nonconstant training features have unit variance",
    )

    require(
        np.all(normalized[:, 2] == 0),
        "Constant training feature becomes zero",
    )

    validation = np.array(
        [[1000.0, 10000.0, 9.0]],
        dtype=np.float32,
    )

    test = np.array(
        [[-1000.0, -10000.0, 5.0]],
        dtype=np.float32,
    )

    original_means = means.copy()
    original_scales = scales.copy()

    validation_normalized = apply_normalizer(
        validation,
        means,
        scales,
    )

    test_normalized = apply_normalizer(
        test,
        means,
        scales,
    )

    require(
        np.array_equal(means, original_means)
        and np.array_equal(scales, original_scales),
        "Applying normalization cannot modify fitted parameters",
    )

    require(
        validation_normalized[0, 0] > 0
        and test_normalized[0, 0] < 0,
        "Held-out data uses training parameters",
    )

    require(
        validation_normalized[0, 2] == 2.0
        and test_normalized[0, 2] == -2.0,
        "Previously constant feature changes are preserved",
    )

    restored = (
        normalized.astype(np.float64) * scales
        + means
    )

    require(
        np.allclose(
            restored,
            training,
            rtol=1e-6,
            atol=1e-6,
        ),
        "Normalization round-trip reconstruction",
    )

    try:
        apply_normalizer(
            training,
            means,
            np.zeros_like(scales),
        )
    except ValueError:
        rejected = True
    else:
        rejected = False

    require(
        rejected,
        "Invalid zero scales rejected",
    )

    try:
        fit_normalizer(
            np.array([[1.0, np.nan]])
        )
    except ValueError:
        rejected = True
    else:
        rejected = False

    require(
        rejected,
        "Non-finite training values rejected",
    )

    require(
        normalized.dtype == np.float32,
        "Normalized output uses float32",
    )


def normalize_dataset(data):
    """Fit exclusively on training rows and transform all rows."""

    X = data["X"]

    train_mask = (
        data["partition_codes"]
        == PARTITION_CODES["train"]
    )

    training_indices = np.flatnonzero(train_mask)

    require(
        len(training_indices)
        == EXPECTED_COUNTS["train"],
        "Only expected training windows selected for fitting",
    )

    X_train = X[training_indices]

    means, scales, constant_mask = fit_normalizer(
        X_train
    )

    require(
        means.shape == (FEATURE_COUNT,)
        and scales.shape == (FEATURE_COUNT,),
        "Exactly 108 normalization means and scales",
    )

    require(
        np.all(np.isfinite(means))
        and np.all(np.isfinite(scales)),
        "All normalization parameters are finite",
    )

    require(
        np.all(scales > 0),
        "All normalization scales are positive",
    )

    # Independently recompute statistics using only
    # the original training rows.
    independent_means = np.mean(
        X[train_mask],
        axis=0,
        dtype=np.float64,
    )

    independent_std = np.std(
        X[train_mask],
        axis=0,
        dtype=np.float64,
        ddof=0,
    )

    independent_scales = np.where(
        independent_std < MINIMUM_SCALE,
        1.0,
        independent_std,
    )

    require(
        np.allclose(
            means,
            independent_means,
            rtol=1e-10,
            atol=1e-10,
        )
        and np.allclose(
            scales,
            independent_scales,
            rtol=1e-10,
            atol=1e-10,
        ),
        "Normalization parameters match training-only statistics",
    )

    del X_train

    normalized = np.empty_like(
        X,
        dtype=np.float32,
    )

    written = np.zeros(
        len(X),
        dtype=bool,
    )

    for partition in PARTITIONS:

        mask = (
            data["partition_codes"]
            == PARTITION_CODES[partition]
        )

        require(
            not np.any(written[mask]),
            f"{partition}: no duplicate transformation",
        )

        normalized[mask] = apply_normalizer(
            X[mask],
            means,
            scales,
        )

        written[mask] = True

        print(
            f"Normalized {partition}: "
            f"{int(mask.sum()):,} windows"
        )

    require(
        np.all(written),
        "Every feature row normalized exactly once",
    )

    require(
        normalized.shape == X.shape,
        "Original feature dimensions preserved",
    )

    require(
        np.all(np.isfinite(normalized)),
        "All normalized features are finite",
    )

    return normalized, means, scales, constant_mask


def validate_normalized_features(
    data,
    normalized,
    means,
    scales,
    constant_mask,
):
    """Validate training statistics and transformation accuracy."""

    train_mask = (
        data["partition_codes"]
        == PARTITION_CODES["train"]
    )

    training = normalized[train_mask]

    training_means = np.mean(
        training,
        axis=0,
        dtype=np.float64,
    )

    training_std = np.std(
        training,
        axis=0,
        dtype=np.float64,
        ddof=0,
    )

    nonconstant = ~constant_mask

    require(
        np.any(nonconstant),
        "Nonconstant model features available",
    )

    require(
        np.all(
            np.abs(training_means) < 1e-5
        ),
        "Normalized training feature means approach zero",
    )

    require(
        np.allclose(
            training_std[nonconstant],
            1.0,
            atol=1e-5,
            rtol=0,
        ),
        "Nonconstant training features have unit variance",
    )

    require(
        np.all(
            training_std[constant_mask]
            < MINIMUM_SCALE * 1.01
        ),
        "Constant training features remain stable",
    )

    # Validate transformation and reconstruction on
    # randomly selected training rows only.
    rng = np.random.default_rng(RANDOM_SEED)

    training_indices = np.flatnonzero(train_mask)

    sample_indices = rng.choice(
        training_indices,
        size=min(4096, len(training_indices)),
        replace=False,
    )

    original_sample = data["X"][sample_indices]

    normalized_sample = normalized[sample_indices]

    reconstructed = (
        normalized_sample.astype(np.float64)
        * scales
        + means
    )

    require(
        np.allclose(
            reconstructed,
            original_sample,
            rtol=1e-5,
            atol=1e-4,
        ),
        "Sampled training features reconstruct correctly",
    )

    # Verify the exact same transformation is used
    # on each partition without fitting new parameters.
    for partition in PARTITIONS:

        indices = np.flatnonzero(
            data["partition_codes"]
            == PARTITION_CODES[partition]
        )

        selected = indices[
            np.linspace(
                0,
                len(indices) - 1,
                num=min(128, len(indices)),
                dtype=np.int64,
            )
        ]

        expected = apply_normalizer(
            data["X"][selected],
            means,
            scales,
        )

        require(
            np.array_equal(
                expected,
                normalized[selected],
            ),
            f"{partition}: shared transformation verified",
        )

    return {
        "maximum_absolute_training_mean": float(
            np.max(np.abs(training_means))
        ),
        "maximum_training_std_error": float(
            np.max(
                np.abs(
                    training_std[nonconstant] - 1.0
                )
            )
        ),
        "reconstruction_checks": len(sample_indices),
        "constant_feature_count": int(
            constant_mask.sum()
        ),
        "nonconstant_feature_count": int(
            nonconstant.sum()
        ),
    }


def export_parameters(
    means,
    scales,
    constant_mask,
    feature_hash,
):
    """Save reusable normalization parameters as JSON."""

    parameters = {
        "normalization_version": NORMALIZATION_VERSION,
        "dataset_version": DATASET_VERSION,
        "feature_version": FEATURE_VERSION,
        "method": "z_score_standardization",
        "fitted_partition": "train",
        "training_windows": EXPECTED_COUNTS["train"],
        "training_sessions": EXPECTED_SESSION_COUNTS["train"],
        "feature_count": FEATURE_COUNT,
        "feature_names": list(FEATURE_NAMES),
        "means": means.tolist(),
        "scales": scales.tolist(),
        "minimum_scale": MINIMUM_SCALE,
        "constant_features": [
            name
            for name, constant in zip(
                FEATURE_NAMES,
                constant_mask,
            )
            if constant
        ],
        "source_feature_fingerprint": feature_hash,
        "clipping_applied": False,
    }

    temporary_path = PARAMETER_PATH.with_suffix(".tmp")

    with temporary_path.open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(
            parameters,
            file,
            indent=4,
            allow_nan=False,
        )

    with temporary_path.open(
        "r", encoding="utf-8"
    ) as file:
        saved = json.load(file)

    require(
        np.array_equal(
            np.asarray(saved["means"]),
            means,
        )
        and np.array_equal(
            np.asarray(saved["scales"]),
            scales,
        ),
        "Saved normalization parameters preserve precision",
    )

    require(
        tuple(saved["feature_names"]) == FEATURE_NAMES,
        "Saved normalization feature ordering verified",
    )

    temporary_path.replace(PARAMETER_PATH)


def export_normalized_dataset(
    data,
    normalized,
    means,
    scales,
    constant_mask,
):
    """Export normalized features without modifying raw features."""

    output = {
        key: value
        for key, value in data.items()
        if key != "X"
    }

    output["X"] = normalized

    output["normalization_means"] = means
    output["normalization_scales"] = scales
    output["constant_feature_mask"] = constant_mask

    output["normalization_version"] = np.asarray(
        NORMALIZATION_VERSION
    )

    temporary_path = NORMALIZED_PATH.with_suffix(
        ".tmp.npz"
    )

    np.savez(
        temporary_path,
        **output,
    )

    with np.load(
        temporary_path,
        allow_pickle=False,
    ) as saved:

        require(
            set(saved.files) == set(output),
            "Normalized artifact contains expected arrays",
        )

        for key, expected in output.items():

            require(
                np.array_equal(saved[key], expected),
                f"Saved normalized array verified: {key}",
            )

    temporary_path.replace(NORMALIZED_PATH)


def main():

    started = time.perf_counter()

    print("=" * 65)
    print("DRIVESENSE TRAINING-ONLY FEATURE NORMALIZATION")
    print("=" * 65)

    source_report, feature_hash = verify_feature_dataset()

    print()
    print("NORMALIZATION UNIT TESTS")
    print("-" * 65)

    run_unit_tests()

    print()
    print("LOADING FEATURE DATASET")
    print("-" * 65)

    data = load_feature_dataset()

    print()
    print("FITTING TRAINING-ONLY NORMALIZER")
    print("-" * 65)

    normalized, means, scales, constant_mask = (
        normalize_dataset(data)
    )

    print()
    print("NORMALIZATION VALIDATION")
    print("-" * 65)

    validation = validate_normalized_features(
        data,
        normalized,
        means,
        scales,
        constant_mask,
    )

    require(
        calculate_sha256(FEATURE_PATH) == feature_hash,
        "Original feature dataset remains unchanged",
    )

    fingerprints, label_hash, split_hash = verify_inputs()

    require(
        fingerprints
        == source_report["dataset_fingerprints"]
        and label_hash
        == source_report["label_fingerprint"]
        and split_hash
        == source_report["split_fingerprint"],
        "Original telemetry, labels and splits remain unchanged",
    )

    print()
    print("EXPORTING NORMALIZATION ARTIFACTS")
    print("-" * 65)

    export_parameters(
        means,
        scales,
        constant_mask,
        feature_hash,
    )

    export_normalized_dataset(
        data,
        normalized,
        means,
        scales,
        constant_mask,
    )

    elapsed = time.perf_counter() - started

    report = {
        "dataset_version": DATASET_VERSION,
        "feature_version": FEATURE_VERSION,
        "normalization_version": NORMALIZATION_VERSION,
        "validation_stage": "19.4.3",
        "normalization_validation": "passed",
        "method": "z_score_standardization",
        "fitted_partition": "train",
        "training_windows": EXPECTED_COUNTS["train"],
        "training_sessions": EXPECTED_SESSION_COUNTS["train"],
        "total_windows": len(normalized),
        "feature_count": FEATURE_COUNT,
        "feature_shape": list(normalized.shape),
        "feature_dtype": str(normalized.dtype),
        "dataset_fingerprints": fingerprints,
        "label_fingerprint": label_hash,
        "split_fingerprint": split_hash,
        "source_feature_fingerprint": feature_hash,
        "validation_statistics": validation,
        "constant_features": [
            name
            for name, constant in zip(
                FEATURE_NAMES,
                constant_mask,
            )
            if constant
        ],
        "partitions": {
            name: {
                "windows": EXPECTED_COUNTS[name],
                "sessions": EXPECTED_SESSION_COUNTS[name],
            }
            for name in PARTITIONS
        },
        "normalized_file": {
            "filename": NORMALIZED_PATH.name,
            "bytes": NORMALIZED_PATH.stat().st_size,
            "sha256": calculate_sha256(NORMALIZED_PATH),
        },
        "parameter_file": {
            "filename": PARAMETER_PATH.name,
            "bytes": PARAMETER_PATH.stat().st_size,
            "sha256": calculate_sha256(PARAMETER_PATH),
        },
        "execution_time_seconds": round(elapsed, 3),
        "limitations": [
            "Normalization fitted on synthetic training data",
            "No clipping of normalized feature values",
            "Held-out partition distributions not used for fitting",
            "Real vehicle distribution shift not evaluated",
            "ESP32 float32 parameter parity not yet validated",
            "Model training and evaluation not started",
        ],
    }

    temporary_report = REPORT_PATH.with_suffix(".tmp")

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
    print("NORMALIZATION SUMMARY")
    print("=" * 65)

    print("Fitted partition: TRAIN ONLY")

    print(
        f"Training sessions: "
        f"{EXPECTED_SESSION_COUNTS['train']:,}"
    )

    print(
        f"Training windows: "
        f"{EXPECTED_COUNTS['train']:,}"
    )

    print(f"Normalization means: {len(means)}")
    print(f"Normalization scales: {len(scales)}")

    print(
        f"Constant features: "
        f"{validation['constant_feature_count']}"
    )

    print(
        f"Nonconstant features: "
        f"{validation['nonconstant_feature_count']}"
    )

    print()
    print("TRAINING NORMALIZATION QUALITY")

    print(
        "Maximum absolute mean: "
        f"{validation['maximum_absolute_training_mean']:.10f}"
    )

    print(
        "Maximum standard deviation error: "
        f"{validation['maximum_training_std_error']:.10f}"
    )

    print(
        "Reconstruction checks: "
        f"{validation['reconstruction_checks']:,}"
    )

    print()
    print(f"Normalized matrix: {normalized.shape}")
    print(f"Data type: {normalized.dtype}")

    print(
        f"Saved dataset size: "
        f"{NORMALIZED_PATH.stat().st_size / 1024**2:.2f} MiB"
    )

    print(f"Execution time: {elapsed:.2f}s")

    print()
    print(f"Normalized dataset: {NORMALIZED_PATH}")
    print(f"Normalization parameters: {PARAMETER_PATH}")
    print(f"Validation report: {REPORT_PATH}")

    print()
    print("Validation data used for fitting: NO")
    print("Test data used for fitting: NO")
    print("Feature clipping: NONE")
    print("Original dataset modifications: NONE")
    print("Production database writes: NONE")
    print("Model training: NOT STARTED")

    print()
    print("=" * 65)
    print("ALL FEATURE NORMALIZATION TESTS PASSED")
    print("=" * 65)


if __name__ == "__main__":
    main()
