
"""
DriveSense V1
Progressive Fault Injection

Introduces gradually developing synthetic faults
for predictive intelligence training.

Fault parameters are experimental and do not
represent validated vehicle failure models.
"""

import numpy as np

from ai.config import (
    RANDOM_SEED,
    FAULT_TYPES,
    SENSOR_FEATURES,
    COOLANT_WARNING_F,
    LOW_CHARGING_VOLTAGE,
    HIGH_CHARGING_VOLTAGE,
)

from ai.vehicle_physics import (
    generate_vehicle_telemetry,
)


# ==========================================================
# FAULT PARAMETERS
# ==========================================================

FAULT_SETTINGS = {
    "engine_overheating": {
        "magnitude_range": (15.0, 110.0),
        "progression_range": (40, 240),
    },

    "low_charging_voltage": {
        "magnitude_range": (0.5, 4.0),
        "progression_range": (20, 180),
    },

    "high_charging_voltage": {
        "magnitude_range": (0.3, 3.5),
        "progression_range": (20, 180),
    },
}


# ==========================================================
# FAULT PARAMETER GENERATION
# ==========================================================

def generate_fault_parameters(
    duration_seconds,
    fault_type,
    rng,
):

    if fault_type not in FAULT_TYPES:
        raise ValueError(
            f"Unknown fault type: {fault_type}"
        )

    if duration_seconds < 180:
        raise ValueError(
            "Fault generation requires at least "
            "180 seconds of telemetry"
        )

    if fault_type == "normal":

        return {
            "fault_type": "normal",
            "onset_second": None,
            "progression_seconds": None,
            "magnitude": 0.0,
            "curve_exponent": None,
        }

    settings = FAULT_SETTINGS[fault_type]

    onset = int(
        rng.integers(
            60,
            duration_seconds - 60,
        )
    )

    progression = int(
        rng.integers(
            settings["progression_range"][0],
            settings["progression_range"][1] + 1,
        )
    )

    magnitude = float(
        rng.uniform(
            *settings["magnitude_range"]
        )
    )

    exponent = float(
        rng.uniform(0.8, 2.2)
    )

    return {
        "fault_type": fault_type,
        "onset_second": onset,
        "progression_seconds": progression,
        "magnitude": magnitude,
        "curve_exponent": exponent,
    }


# ==========================================================
# PROGRESSIVE FAULT CURVE
# ==========================================================

def generate_fault_curve(
    duration_seconds,
    parameters,
):

    if parameters["fault_type"] == "normal":

        return np.zeros(
            duration_seconds,
            dtype=np.float32,
        )

    elapsed = np.arange(
        duration_seconds,
        dtype=np.float32,
    )

    onset = parameters["onset_second"]

    progression = parameters[
        "progression_seconds"
    ]

    exponent = parameters[
        "curve_exponent"
    ]

    magnitude = parameters[
        "magnitude"
    ]

    progress = np.clip(
        (elapsed - onset) / progression,
        0.0,
        1.0,
    )

    curve = (
        progress ** exponent
    ) * magnitude

    return curve.astype(
        np.float32
    )


# ==========================================================
# ENGINE OVERHEATING
# ==========================================================

def apply_overheating(
    telemetry,
    curve,
):

    original_coolant = telemetry[
        "coolant_temp_f"
    ].copy()

    telemetry["coolant_temp_f"] = np.clip(
        original_coolant + curve,
        0.0,
        320.0,
    ).astype(np.float32)

    actual_increase = (
        telemetry["coolant_temp_f"]
        - original_coolant
    )

    # Approximate additional engine-bay heat.

    telemetry["intake_air_temp_f"] = (
        telemetry["intake_air_temp_f"]
        + actual_increase * 0.12
    ).astype(np.float32)

    # Approximate airflow-density response
    # to the higher intake temperature.

    new_kelvin = (
        (
            telemetry["intake_air_temp_f"]
            - 32.0
        ) * 5.0 / 9.0
        + 273.15
    )

    original_kelvin = (
        new_kelvin
        - actual_increase
        * 0.12
        * 5.0 / 9.0
    )

    telemetry["mass_airflow_gps"] = (
        telemetry["mass_airflow_gps"]
        * original_kelvin
        / new_kelvin
    ).astype(np.float32)


# ==========================================================
# CHARGING SYSTEM FAULTS
# ==========================================================

def apply_voltage_fault(
    telemetry,
    curve,
    direction,
):

    adapter = telemetry[
        "adapter_voltage"
    ].copy()

    ecu = telemetry[
        "control_module_voltage"
    ].copy()

    wiring_drop = np.maximum(
        adapter - ecu,
        0.0,
    )

    modified_voltage = np.clip(
        adapter + direction * curve,
        8.0,
        18.0,
    )

    telemetry["adapter_voltage"] = (
        modified_voltage.astype(
            np.float32
        )
    )

    telemetry["control_module_voltage"] = (
        modified_voltage - wiring_drop
    ).astype(np.float32)


# ==========================================================
# APPLY FAULT TO TELEMETRY
# ==========================================================

def inject_fault(
    telemetry,
    fault_type,
    rng,
):

    if fault_type not in FAULT_TYPES:
        raise ValueError(
            f"Unsupported fault: {fault_type}"
        )

    duration = len(
        telemetry["speed_mph"]
    )

    # Preserve original telemetry.

    modified = {
        key: np.array(
            telemetry[key],
            dtype=np.float32,
            copy=True,
        )
        for key in SENSOR_FEATURES
    }

    parameters = generate_fault_parameters(
        duration,
        fault_type,
        rng,
    )

    curve = generate_fault_curve(
        duration,
        parameters,
    )

    if fault_type == "engine_overheating":

        apply_overheating(
            modified,
            curve,
        )

    elif fault_type == "low_charging_voltage":

        apply_voltage_fault(
            modified,
            curve,
            direction=-1.0,
        )

    elif fault_type == "high_charging_voltage":

        apply_voltage_fault(
            modified,
            curve,
            direction=1.0,
        )

    return modified, parameters


# ==========================================================
# THRESHOLD CROSSING ANALYSIS
# ==========================================================

def first_crossing(mask):

    indices = np.flatnonzero(
        mask
    )

    if len(indices) == 0:
        return None

    return int(indices[0])


def analyze_threshold_crossings(
    telemetry,
):

    coolant = telemetry[
        "coolant_temp_f"
    ]

    voltage = telemetry[
        "adapter_voltage"
    ]

    return {
        "overheating_crossing_second": (
            first_crossing(
                coolant >= COOLANT_WARNING_F
            )
        ),

        "low_voltage_crossing_second": (
            first_crossing(
                voltage < LOW_CHARGING_VOLTAGE
            )
        ),

        "high_voltage_crossing_second": (
            first_crossing(
                voltage > HIGH_CHARGING_VOLTAGE
            )
        ),
    }


# ==========================================================
# STANDALONE VERIFICATION
# ==========================================================

def main():

    duration = 900

    print("=" * 65)
    print("DRIVESENSE V1 - PROGRESSIVE FAULT INJECTION")
    print("=" * 65)

    crossing_counts = {
        fault: 0
        for fault in FAULT_TYPES
    }

    non_crossing_counts = {
        fault: 0
        for fault in FAULT_TYPES
    }

    crossing_keys = {
        "engine_overheating": (
            "overheating_crossing_second"
        ),

        "low_charging_voltage": (
            "low_voltage_crossing_second"
        ),

        "high_charging_voltage": (
            "high_voltage_crossing_second"
        ),
    }

    for fault_index, fault_type in enumerate(
        FAULT_TYPES
    ):

        print(
            f"\nFAULT TYPE: {fault_type.upper()}"
        )

        for trial in range(20):

            seed = (
                RANDOM_SEED
                + fault_index * 1000
                + trial
            )

            rng = np.random.default_rng(
                seed
            )

            original = generate_vehicle_telemetry(
                duration,
                "mixed",
                rng,
            )

            original_snapshot = {
                key: values.copy()
                for key, values
                in original.items()
            }

            modified, parameters = inject_fault(
                original,
                fault_type,
                rng,
            )

            crossings = analyze_threshold_crossings(
                modified
            )

            assert tuple(
                modified.keys()
            ) == SENSOR_FEATURES

            assert all(
                len(values) == duration
                for values in modified.values()
            )

            assert all(
                np.isfinite(values).all()
                for values in modified.values()
            )

            # Original input must remain unchanged.

            assert all(
                np.array_equal(
                    original[key],
                    original_snapshot[key],
                )
                for key in original
            )

            if fault_type == "normal":

                assert all(
                    np.array_equal(
                        original[key],
                        modified[key],
                    )
                    for key in original
                )

                assert all(
                    crossing is None
                    for crossing
                    in crossings.values()
                )

                non_crossing_counts[
                    fault_type
                ] += 1

                continue

            onset = parameters[
                "onset_second"
            ]

            # No fault influence before onset.

            for key in SENSOR_FEATURES:

                assert np.allclose(
                    original[key][:onset],
                    modified[key][:onset],
                    atol=1e-5,
                    rtol=1e-6,
                )

            curve = generate_fault_curve(
                duration,
                parameters,
            )

            assert np.all(
                curve[:onset] == 0
            )

            assert np.all(
                np.diff(curve) >= -1e-6
            )

            assert np.max(curve) <= (
                parameters["magnitude"]
                + 1e-4
            )

            # Check expected fault direction.

            if fault_type == "engine_overheating":

                assert np.all(
                    modified["coolant_temp_f"]
                    >= original["coolant_temp_f"]
                )

            elif fault_type == "low_charging_voltage":

                assert np.all(
                    modified["adapter_voltage"]
                    <= original["adapter_voltage"]
                )

            elif fault_type == "high_charging_voltage":

                assert np.all(
                    modified["adapter_voltage"]
                    >= original["adapter_voltage"]
                )

            crossing = crossings[
                crossing_keys[fault_type]
            ]

            if crossing is None:

                non_crossing_counts[
                    fault_type
                ] += 1

            else:

                assert crossing >= onset

                crossing_counts[
                    fault_type
                ] += 1

            # Unrelated fault thresholds must
            # remain unaffected.

            for key, value in crossings.items():

                if key != crossing_keys[fault_type]:
                    assert value is None

        print("Sessions tested: 20")

        print(
            "Threshold-crossing sessions: "
            f"{crossing_counts[fault_type]}"
        )

        print(
            "Non-crossing sessions: "
            f"{non_crossing_counts[fault_type]}"
        )

        print("[PASS] Fault behavior validation")

    for fault_type in crossing_keys:

        assert crossing_counts[
            fault_type
        ] > 0

    # Reproducibility verification.

    first_rng = np.random.default_rng(123)
    second_rng = np.random.default_rng(123)

    first_original = generate_vehicle_telemetry(
        duration,
        "mixed",
        first_rng,
    )

    second_original = generate_vehicle_telemetry(
        duration,
        "mixed",
        second_rng,
    )

    first, first_parameters = inject_fault(
        first_original,
        "engine_overheating",
        first_rng,
    )

    second, second_parameters = inject_fault(
        second_original,
        "engine_overheating",
        second_rng,
    )

    assert first_parameters == second_parameters

    assert all(
        np.array_equal(
            first[key],
            second[key],
        )
        for key in first
    )

    print("\n[PASS] Reproducibility verification")
    print("[PASS] Original telemetry preservation")

    print("\n" + "=" * 65)
    print("ALL PROGRESSIVE FAULT TESTS PASSED")
    print("=" * 65)


if __name__ == "__main__":
    main()
