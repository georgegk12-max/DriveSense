
"""
DriveSense V1
Synthetic Sensor Quality Model

Introduces measurement noise, sensor bias,
missing readings and communication interruptions.

Clean telemetry remains unchanged.
"""

import numpy as np

from ai.config import (
    RANDOM_SEED,
    SENSOR_FEATURES,
    SENSOR_NOISE_ENABLED,
    MISSING_READINGS_ENABLED,
    MISSING_READING_PROBABILITY,
)

from ai.vehicle_physics import (
    generate_vehicle_telemetry,
)


# ==========================================================
# SENSOR MEASUREMENT SETTINGS
# ==========================================================

# noise_std: random measurement noise
# bias_std: persistent session-level offset
# minimum / maximum: synthetic measurement bounds

SENSOR_SETTINGS = {
    "speed_mph": {
        "noise_std": 0.35,
        "bias_std": 0.15,
        "minimum": 0.0,
        "maximum": 120.0,
    },

    "engine_rpm": {
        "noise_std": 15.0,
        "bias_std": 8.0,
        "minimum": 0.0,
        "maximum": 8000.0,
    },

    "engine_load_pct": {
        "noise_std": 0.8,
        "bias_std": 0.5,
        "minimum": 0.0,
        "maximum": 100.0,
    },

    "throttle_position_pct": {
        "noise_std": 0.5,
        "bias_std": 0.3,
        "minimum": 0.0,
        "maximum": 100.0,
    },

    "engine_runtime_sec": {
        "noise_std": 0.0,
        "bias_std": 0.0,
        "minimum": 0.0,
        "maximum": 65535.0,
    },

    "coolant_temp_f": {
        "noise_std": 0.5,
        "bias_std": 0.8,
        "minimum": -40.0,
        "maximum": 350.0,
    },

    "intake_air_temp_f": {
        "noise_std": 0.6,
        "bias_std": 0.8,
        "minimum": -40.0,
        "maximum": 250.0,
    },

    "ambient_temp_f": {
        "noise_std": 0.3,
        "bias_std": 0.5,
        "minimum": -40.0,
        "maximum": 150.0,
    },

    "adapter_voltage": {
        "noise_std": 0.035,
        "bias_std": 0.05,
        "minimum": 0.0,
        "maximum": 20.0,
    },

    "control_module_voltage": {
        "noise_std": 0.035,
        "bias_std": 0.05,
        "minimum": 0.0,
        "maximum": 20.0,
    },

    "manifold_pressure_kpa": {
        "noise_std": 0.5,
        "bias_std": 0.4,
        "minimum": 0.0,
        "maximum": 255.0,
    },

    "mass_airflow_gps": {
        "noise_std": 0.25,
        "bias_std": 0.15,
        "minimum": 0.0,
        "maximum": 500.0,
    },
}


# ==========================================================
# COMMUNICATION SETTINGS
# ==========================================================

OUTAGE_SESSION_PROBABILITY = 0.30

MIN_OUTAGES = 1
MAX_OUTAGES = 3

MIN_OUTAGE_SECONDS = 2
MAX_OUTAGE_SECONDS = 12


# ==========================================================
# INPUT VALIDATION
# ==========================================================

def validate_clean_telemetry(telemetry):

    if set(telemetry) != set(SENSOR_FEATURES):
        raise ValueError(
            "Unexpected telemetry sensor fields"
        )

    lengths = set()

    for feature in SENSOR_FEATURES:

        values = np.asarray(
            telemetry[feature]
        )

        if values.ndim != 1:
            raise ValueError(
                f"{feature} must be one-dimensional"
            )

        if not np.isfinite(values).all():
            raise ValueError(
                f"{feature} contains invalid clean values"
            )

        lengths.add(len(values))

    if len(lengths) != 1:
        raise ValueError(
            "Sensor lengths do not match"
        )

    duration = lengths.pop()

    if duration <= 0:
        raise ValueError(
            "Telemetry cannot be empty"
        )

    return duration


# ==========================================================
# MEASUREMENT NOISE AND BIAS
# ==========================================================

def apply_sensor_noise(
    telemetry,
    rng,
):

    biases = {}

    for feature in SENSOR_FEATURES:

        settings = SENSOR_SETTINGS[
            feature
        ]

        values = telemetry[feature]

        bias = float(
            rng.normal(
                0.0,
                settings["bias_std"],
            )
        )

        noise = rng.normal(
            0.0,
            settings["noise_std"],
            size=len(values),
        )

        modified = (
            values + bias + noise
        )

        telemetry[feature] = np.clip(
            modified,
            settings["minimum"],
            settings["maximum"],
        ).astype(np.float32)

        biases[feature] = bias

    return biases


# ==========================================================
# RANDOM MISSING READINGS
# ==========================================================

def apply_random_missing_readings(
    telemetry,
    rng,
    probability,
):

    if not 0.0 <= probability <= 1.0:
        raise ValueError(
            "Missing probability must be between 0 and 1"
        )

    missing_counts = {}

    for feature in SENSOR_FEATURES:

        values = telemetry[feature]

        missing_mask = (
            rng.random(len(values))
            < probability
        )

        values[missing_mask] = np.nan

        missing_counts[feature] = int(
            missing_mask.sum()
        )

    return missing_counts


# ==========================================================
# COMMUNICATION INTERRUPTIONS
# ==========================================================

def apply_communication_outages(
    telemetry,
    rng,
):

    duration = len(
        telemetry["speed_mph"]
    )

    outages = []

    if rng.random() >= (
        OUTAGE_SESSION_PROBABILITY
    ):
        return outages

    outage_count = int(
        rng.integers(
            MIN_OUTAGES,
            MAX_OUTAGES + 1,
        )
    )

    for _ in range(outage_count):

        start = int(
            rng.integers(
                0,
                duration,
            )
        )

        requested_length = int(
            rng.integers(
                MIN_OUTAGE_SECONDS,
                MAX_OUTAGE_SECONDS + 1,
            )
        )

        end = min(
            start + requested_length,
            duration,
        )

        # A communication interruption affects
        # every selected telemetry sensor.

        for feature in SENSOR_FEATURES:

            telemetry[feature][
                start:end
            ] = np.nan

        outages.append({
            "start_second": start,
            "end_second_exclusive": end,
            "duration_seconds": end - start,
        })

    return outages


# ==========================================================
# SENSOR QUALITY SUMMARY
# ==========================================================

def calculate_sensor_quality(
    telemetry,
):

    quality = {}

    for feature in SENSOR_FEATURES:

        values = telemetry[feature]

        valid_count = int(
            np.isfinite(values).sum()
        )

        total_count = len(values)

        missing_count = (
            total_count - valid_count
        )

        quality[feature] = {
            "total_samples": total_count,
            "valid_samples": valid_count,
            "missing_samples": missing_count,
            "availability_pct": (
                valid_count
                / total_count
                * 100.0
            ),
        }

    return quality


# ==========================================================
# COMPLETE SENSOR QUALITY PIPELINE
# ==========================================================

def apply_sensor_quality(
    clean_telemetry,
    rng,
    noise_enabled=SENSOR_NOISE_ENABLED,
    missing_enabled=MISSING_READINGS_ENABLED,
    missing_probability=MISSING_READING_PROBABILITY,
):

    duration = validate_clean_telemetry(
        clean_telemetry
    )

    # Never modify the original clean signal.

    observed = {
        feature: np.array(
            clean_telemetry[feature],
            dtype=np.float32,
            copy=True,
        )
        for feature in SENSOR_FEATURES
    }

    biases = {
        feature: 0.0
        for feature in SENSOR_FEATURES
    }

    random_missing_counts = {
        feature: 0
        for feature in SENSOR_FEATURES
    }

    outages = []

    if noise_enabled:

        biases = apply_sensor_noise(
            observed,
            rng,
        )

    if missing_enabled:

        random_missing_counts = (
            apply_random_missing_readings(
                observed,
                rng,
                missing_probability,
            )
        )

        outages = apply_communication_outages(
            observed,
            rng,
        )

    quality = calculate_sensor_quality(
        observed
    )

    total_measurements = (
        duration * len(SENSOR_FEATURES)
    )

    missing_measurements = sum(
        item["missing_samples"]
        for item in quality.values()
    )

    metadata = {
        "noise_enabled": noise_enabled,
        "missing_enabled": missing_enabled,
        "sensor_biases": biases,
        "random_missing_counts": (
            random_missing_counts
        ),
        "communication_outages": outages,
        "sensor_quality": quality,
        "total_measurements": (
            total_measurements
        ),
        "missing_measurements": (
            missing_measurements
        ),
        "overall_availability_pct": (
            100.0
            * (
                total_measurements
                - missing_measurements
            )
            / total_measurements
        ),
    }

    return observed, metadata


# ==========================================================
# STANDALONE VERIFICATION
# ==========================================================

def main():

    print("=" * 65)
    print("DRIVESENSE V1 - SENSOR QUALITY MODEL")
    print("=" * 65)

    assert set(SENSOR_SETTINGS) == set(
        SENSOR_FEATURES
    )

    duration = 900

    total_sessions = 30

    total_measurements = 0
    total_missing = 0
    total_outages = 0

    for trial in range(total_sessions):

        rng = np.random.default_rng(
            RANDOM_SEED + trial
        )

        clean = generate_vehicle_telemetry(
            duration,
            "mixed",
            rng,
        )

        snapshot = {
            key: values.copy()
            for key, values in clean.items()
        }

        observed, metadata = (
            apply_sensor_quality(
                clean,
                rng,
            )
        )

        assert tuple(
            observed.keys()
        ) == SENSOR_FEATURES

        for feature in SENSOR_FEATURES:

            original = clean[feature]
            modified = observed[feature]

            assert len(modified) == duration

            # Clean telemetry preservation.

            assert np.array_equal(
                original,
                snapshot[feature],
            )

            assert not np.isinf(
                modified
            ).any()

            valid = modified[
                np.isfinite(modified)
            ]

            settings = SENSOR_SETTINGS[
                feature
            ]

            assert np.all(
                valid >= settings["minimum"]
            )

            assert np.all(
                valid <= settings["maximum"]
            )

        # Verify every communication outage.

        for outage in metadata[
            "communication_outages"
        ]:

            start = outage[
                "start_second"
            ]

            end = outage[
                "end_second_exclusive"
            ]

            for feature in SENSOR_FEATURES:

                assert np.isnan(
                    observed[feature][start:end]
                ).all()

        actual_missing = sum(
            int(np.isnan(values).sum())
            for values in observed.values()
        )

        assert actual_missing == metadata[
            "missing_measurements"
        ]

        total_measurements += metadata[
            "total_measurements"
        ]

        total_missing += actual_missing

        total_outages += len(
            metadata["communication_outages"]
        )

    assert total_missing > 0
    assert total_outages > 0

    print("\n[PASS] Sensor bounds")
    print("[PASS] Missing reading generation")
    print("[PASS] Communication interruptions")
    print("[PASS] Clean telemetry preservation")
    print("[PASS] Quality statistics")

    # Verify disabled imperfections.

    rng = np.random.default_rng(123)

    clean = generate_vehicle_telemetry(
        duration,
        "mixed",
        rng,
    )

    unchanged, metadata = apply_sensor_quality(
        clean,
        rng,
        noise_enabled=False,
        missing_enabled=False,
    )

    assert all(
        np.array_equal(
            clean[key],
            unchanged[key],
        )
        for key in SENSOR_FEATURES
    )

    assert metadata[
        "missing_measurements"
    ] == 0

    print("[PASS] Disabled quality modifications")

    # Verify deterministic behavior.

    first, first_metadata = (
        apply_sensor_quality(
            clean,
            np.random.default_rng(456),
        )
    )

    second, second_metadata = (
        apply_sensor_quality(
            clean,
            np.random.default_rng(456),
        )
    )

    assert all(
        np.array_equal(
            first[key],
            second[key],
            equal_nan=True,
        )
        for key in SENSOR_FEATURES
    )

    assert first_metadata == second_metadata

    print("[PASS] Reproducibility verification")

    availability = (
        100.0
        * (total_measurements - total_missing)
        / total_measurements
    )

    print("\nTEST SUMMARY")

    print(
        f"Sessions tested:       {total_sessions}"
    )

    print(
        f"Measurements tested:   "
        f"{total_measurements:,}"
    )

    print(
        f"Missing measurements: "
        f"{total_missing:,}"
    )

    print(
        f"Communication outages: {total_outages}"
    )

    print(
        f"Overall availability:  "
        f"{availability:.2f}%"
    )

    print("\n" + "=" * 65)
    print("ALL SENSOR QUALITY TESTS PASSED")
    print("=" * 65)


if __name__ == "__main__":
    main()
