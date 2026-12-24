
"""
DriveSense V1
Stage 19.4.2 - Temporal Feature Extraction

Extract causal statistical features from telemetry windows.
"""

import numpy as np

from ai.config import (
    SENSOR_FEATURES,
    OBSERVATION_WINDOW_SECONDS,
    MIN_VALID_SENSOR_RATIO,
)


FEATURE_VERSION = "1.0.0"

FEATURE_STATISTICS = (
    "latest",
    "mean",
    "minimum",
    "maximum",
    "std",
    "change",
    "slope",
    "availability",
    "reading_age",
)

FEATURE_NAMES = tuple(
    f"{sensor}__{statistic}"
    for sensor in SENSOR_FEATURES
    for statistic in FEATURE_STATISTICS
)

FEATURE_COUNT = len(FEATURE_NAMES)


def extract_sensor_features(
    values: np.ndarray,
    timestamps: np.ndarray,
) -> np.ndarray:
    """Extract nine features from one sensor window."""

    values = np.asarray(values, dtype=np.float64)
    timestamps = np.asarray(timestamps, dtype=np.float64)

    if values.ndim != 1 or timestamps.ndim != 1:
        raise ValueError("Inputs must be one-dimensional")

    if len(values) != len(timestamps):
        raise ValueError("Input lengths do not match")

    if len(values) != OBSERVATION_WINDOW_SECONDS:
        raise ValueError("Incorrect observation window length")

    if not np.all(np.isfinite(timestamps)):
        raise ValueError("Invalid timestamps")

    if not np.all(np.diff(timestamps) == 1):
        raise ValueError("Expected consecutive one-second timestamps")

    valid_mask = np.isfinite(values)

    valid_count = int(np.sum(valid_mask))
    availability = valid_count / len(values)

    if availability < MIN_VALID_SENSOR_RATIO:
        raise ValueError("Insufficient valid sensor readings")

    valid_values = values[valid_mask]
    valid_times = timestamps[valid_mask]

    latest = valid_values[-1]
    mean = np.mean(valid_values)
    minimum = np.min(valid_values)
    maximum = np.max(valid_values)
    std = np.std(valid_values, ddof=0)

    change = valid_values[-1] - valid_values[0]

    centered_times = valid_times - np.mean(valid_times)
    centered_values = valid_values - mean

    denominator = np.sum(centered_times ** 2)

    if denominator > 0:
        slope = (
            np.sum(centered_times * centered_values)
            / denominator
        )
    else:
        slope = 0.0

    reading_age = timestamps[-1] - valid_times[-1]

    return np.array(
        [
            latest,
            mean,
            minimum,
            maximum,
            std,
            change,
            slope,
            availability,
            reading_age,
        ],
        dtype=np.float32,
    )


def extract_window_features(
    window: np.ndarray,
    timestamps: np.ndarray,
) -> np.ndarray:
    """Extract features from all configured sensor channels."""

    window = np.asarray(window, dtype=np.float64)

    expected_shape = (
        OBSERVATION_WINDOW_SECONDS,
        len(SENSOR_FEATURES),
    )

    if window.shape != expected_shape:
        raise ValueError(
            f"Expected shape {expected_shape}, "
            f"received {window.shape}"
        )

    features = [
        extract_sensor_features(
            window[:, sensor_index],
            timestamps,
        )
        for sensor_index in range(len(SENSOR_FEATURES))
    ]

    result = np.concatenate(features)

    if result.shape != (FEATURE_COUNT,):
        raise AssertionError("Incorrect feature count")

    if not np.all(np.isfinite(result)):
        raise AssertionError("Non-finite extracted features")

    return result


def check(condition: bool, description: str) -> None:
    if not condition:
        raise AssertionError(f"[FAIL] {description}")

    print(f"[PASS] {description}")


def run_unit_tests() -> None:
    """Validate the feature extraction mathematics."""

    print("=" * 65)
    print("DRIVESENSE TEMPORAL FEATURE EXTRACTION TESTS")
    print("=" * 65)

    timestamps = np.arange(
        OBSERVATION_WINDOW_SECONDS,
        dtype=np.float64,
    )

    # Test 1: Constant sensor readings.
    constant = np.full(len(timestamps), 210.0)

    features = extract_sensor_features(
        constant,
        timestamps,
    )

    expected = [
        210.0, 210.0, 210.0, 210.0,
        0.0, 0.0, 0.0, 1.0, 0.0,
    ]

    check(
        np.allclose(features, expected),
        "Constant sensor feature calculations",
    )

    # Test 2: Increasing temperature.
    rising = 180.0 + timestamps

    features = extract_sensor_features(
        rising,
        timestamps,
    )

    check(
        np.isclose(features[6], 1.0),
        "Increasing sensor slope",
    )

    check(
        np.isclose(features[5], 29.0),
        "Increasing sensor total change",
    )

    check(
        np.isclose(features[0], 209.0),
        "Latest sensor reading",
    )

    # Test 3: Decreasing voltage.
    falling = 14.5 - timestamps * 0.05

    features = extract_sensor_features(
        falling,
        timestamps,
    )

    check(
        np.isclose(features[6], -0.05),
        "Decreasing sensor slope",
    )

    # Test 4: Missing readings.
    missing = rising.copy()
    missing[[3, 8, 14, 21, 28, 29]] = np.nan

    features = extract_sensor_features(
        missing,
        timestamps,
    )

    check(
        np.isclose(features[7], 0.8),
        "Minimum accepted sensor availability",
    )

    check(
        np.isclose(features[8], 2.0),
        "Latest valid reading age",
    )

    check(
        np.isclose(features[6], 1.0),
        "Slope remains correct with missing readings",
    )

    check(
        np.isclose(features[0], 207.0),
        "Missing final readings handled correctly",
    )

    # Test 5: Reject insufficient sensor availability.
    insufficient = rising.copy()
    insufficient[:7] = np.nan

    try:
        extract_sensor_features(
            insufficient,
            timestamps,
        )
    except ValueError:
        rejected = True
    else:
        rejected = False

    check(
        rejected,
        "Insufficient sensor availability rejected",
    )

    # Test 6: Reject invalid timestamps.
    invalid_times = timestamps.copy()
    invalid_times[10] = invalid_times[9]

    try:
        extract_sensor_features(
            rising,
            invalid_times,
        )
    except ValueError:
        rejected = True
    else:
        rejected = False

    check(
        rejected,
        "Duplicate timestamps rejected",
    )

    # Test 7: Complete multi-sensor window.
    window = np.column_stack(
        [
            timestamps + sensor_index * 10.0
            for sensor_index in range(len(SENSOR_FEATURES))
        ]
    )

    result = extract_window_features(
        window,
        timestamps,
    )

    check(
        result.shape == (108,),
        "Complete 108-feature output",
    )

    check(
        result.dtype == np.float32,
        "Float32 model-compatible output",
    )

    check(
        np.all(np.isfinite(result)),
        "All extracted features are finite",
    )

    check(
        len(set(FEATURE_NAMES)) == FEATURE_COUNT,
        "Feature names are unique",
    )

    check(
        np.isclose(result[0], 29.0)
        and np.isclose(result[9], 39.0),
        "Sensor feature ordering preserved",
    )

    # Test 8: Absolute timestamp independence.
    shifted_result = extract_window_features(
        window,
        timestamps + 10000,
    )

    check(
        np.allclose(result, shifted_result),
        "Features independent of absolute timestamps",
    )

    # Test 9: Deterministic extraction.
    repeated_result = extract_window_features(
        window,
        timestamps,
    )

    check(
        np.array_equal(result, repeated_result),
        "Deterministic feature extraction",
    )

    print()
    print("=" * 65)
    print("FEATURE EXTRACTION SUMMARY")
    print("=" * 65)
    print(f"Feature version:     {FEATURE_VERSION}")
    print(f"Sensor channels:     {len(SENSOR_FEATURES)}")
    print(f"Features per sensor: {len(FEATURE_STATISTICS)}")
    print(f"Observation seconds: {OBSERVATION_WINDOW_SECONDS}")
    print(f"Total model inputs:  {FEATURE_COUNT}")
    print(f"Output data type:    {result.dtype}")

    print()
    print("Original dataset modifications: NONE")
    print("Production database writes: NONE")
    print("Model training: NOT STARTED")

    print()
    print("=" * 65)
    print("ALL TEMPORAL FEATURE UNIT TESTS PASSED")
    print("=" * 65)


if __name__ == "__main__":
    run_unit_tests()
