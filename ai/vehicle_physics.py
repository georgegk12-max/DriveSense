
"""
DriveSense V1
Synthetic Vehicle Physics

Generates simplified thermal, electrical and
airflow behavior for machine learning development.

Not a validated automotive physics simulation.
"""

import numpy as np

from ai.config import (
    RANDOM_SEED,
    DRIVING_PROFILES,
    SENSOR_FEATURES,
)

from ai.driving_behavior import (
    generate_driving_behavior,
    generate_vehicle_parameters,
)


# ==========================================================
# PHYSICAL CHARACTERISTICS
# ==========================================================

def generate_physics_parameters(rng):

    return {
        "thermostat_temp_f": float(
            rng.uniform(185.0, 205.0)
        ),

        "thermal_time_constant": float(
            rng.uniform(100.0, 240.0)
        ),

        "cooling_efficiency": float(
            rng.uniform(0.80, 1.20)
        ),

        "charging_voltage": float(
            rng.uniform(13.5, 14.8)
        ),

        "engine_displacement_l": float(
            rng.uniform(1.2, 3.5)
        ),

        "volumetric_efficiency": float(
            rng.uniform(0.70, 0.95)
        ),

        "electrical_load_factor": float(
            rng.uniform(0.75, 1.25)
        ),

        "hot_start": bool(
            rng.random() < 0.30
        ),
    }


# ==========================================================
# ENGINE THERMAL BEHAVIOR
# ==========================================================

def generate_thermal_behavior(
    driving,
    physics,
    rng,
):

    speed = driving["speed_mph"]
    load = driving["engine_load_pct"]
    rpm = driving["engine_rpm"]
    ambient = driving["ambient_temp_f"]

    duration = len(speed)

    coolant = np.zeros(
        duration,
        dtype=np.float32,
    )

    intake = np.zeros_like(coolant)

    thermostat = physics[
        "thermostat_temp_f"
    ]

    time_constant = physics[
        "thermal_time_constant"
    ]

    cooling_efficiency = physics[
        "cooling_efficiency"
    ]

    if physics["hot_start"]:

        current_temp = float(
            rng.uniform(
                max(float(ambient[0]), 140.0),
                thermostat,
            )
        )

    else:

        current_temp = float(
            ambient[0] + rng.uniform(0.0, 8.0)
        )

    for second in range(duration):

        engine_load = float(load[second])
        engine_speed = float(rpm[second])
        vehicle_speed = float(speed[second])
        outside_temp = float(ambient[second])

        load_heat = (
            engine_load / 100.0
        ) * 20.0

        rpm_heat = (
            engine_speed / 5500.0
        ) * 8.0

        ambient_effect = (
            outside_temp - 70.0
        ) * 0.08

        airflow_cooling = (
            vehicle_speed / 90.0
        ) * 12.0 * cooling_efficiency

        equilibrium_temp = (
            thermostat
            + load_heat
            + rpm_heat
            + ambient_effect
            - airflow_cooling
        )

        # Simplified thermostat regulation.

        equilibrium_temp = float(
            np.clip(
                equilibrium_temp,
                thermostat - 5.0,
                224.0,
            )
        )

        # First-order thermal response.
        # Temperature changes gradually.

        temperature_change = (
            equilibrium_temp - current_temp
        ) / time_constant

        current_temp += temperature_change

        coolant[second] = current_temp

        # Intake air is affected by ambient
        # temperature and engine-bay heat.

        heat_soak = max(
            0.0,
            current_temp - outside_temp,
        ) * 0.15

        ventilation = (
            vehicle_speed / 90.0
        ) * 12.0

        intake_temp = (
            outside_temp
            + heat_soak
            - ventilation
        )

        intake[second] = max(
            outside_temp,
            intake_temp,
        )

    return {
        "coolant_temp_f": coolant,
        "intake_air_temp_f": intake,
    }


# ==========================================================
# ELECTRICAL BEHAVIOR
# ==========================================================

def generate_electrical_behavior(
    driving,
    physics,
    rng,
):

    rpm = driving["engine_rpm"]
    load = driving["engine_load_pct"]

    duration = len(rpm)

    adapter_voltage = np.zeros(
        duration,
        dtype=np.float32,
    )

    ecu_voltage = np.zeros_like(
        adapter_voltage
    )

    nominal_voltage = physics[
        "charging_voltage"
    ]

    electrical_factor = physics[
        "electrical_load_factor"
    ]

    current_voltage = nominal_voltage

    accessory_load = 0.0

    next_accessory_change = 0

    wiring_drop = float(
        rng.uniform(0.02, 0.20)
    )

    for second in range(duration):

        if second >= next_accessory_change:

            accessory_load = float(
                rng.uniform(0.0, 0.35)
            )

            next_accessory_change = (
                second
                + int(rng.integers(15, 90))
            )

        idle_penalty = max(
            0.0,
            1000.0 - float(rpm[second]),
        ) / 1000.0 * 0.45

        engine_load_penalty = (
            float(load[second]) / 100.0
        ) * 0.08

        target_voltage = (
            nominal_voltage
            - idle_penalty
            - engine_load_penalty
            - accessory_load
            * electrical_factor
        )

        # Voltage responds more rapidly
        # than engine temperature.

        current_voltage += (
            target_voltage - current_voltage
        ) * 0.30

        adapter_voltage[second] = (
            current_voltage
        )

        ecu_voltage[second] = (
            current_voltage - wiring_drop
        )

    return {
        "adapter_voltage": adapter_voltage,
        "control_module_voltage": ecu_voltage,
    }


# ==========================================================
# AIRFLOW AND MANIFOLD PRESSURE
# ==========================================================

def generate_airflow_behavior(
    driving,
    thermal,
    physics,
):

    rpm = driving["engine_rpm"]
    load = driving["engine_load_pct"]
    throttle = driving[
        "throttle_position_pct"
    ]

    intake_temp = thermal[
        "intake_air_temp_f"
    ]

    displacement = physics[
        "engine_displacement_l"
    ]

    efficiency = physics[
        "volumetric_efficiency"
    ]

    # Simplified naturally aspirated
    # gasoline engine manifold pressure.

    manifold_pressure = (
        22.0
        + load * 0.50
        + throttle * 0.25
    )

    manifold_pressure = np.clip(
        manifold_pressure,
        20.0,
        101.0,
    )

    # Convert Fahrenheit to Kelvin.

    intake_kelvin = (
        (intake_temp - 32.0)
        * 5.0 / 9.0
        + 273.15
    )

    # Ideal gas approximation:
    #
    # density = pressure / (R * temperature)

    air_density = (
        manifold_pressure * 1000.0
    ) / (
        287.05 * intake_kelvin
    )

    displacement_m3 = (
        displacement / 1000.0
    )

    # Four-stroke engine:
    # one intake cycle per two revolutions.

    volume_flow_m3_per_sec = (
        displacement_m3
        * rpm
        / 120.0
        * efficiency
    )

    mass_airflow = (
        air_density
        * volume_flow_m3_per_sec
        * 1000.0
    )

    return {
        "manifold_pressure_kpa": (
            manifold_pressure.astype(
                np.float32
            )
        ),

        "mass_airflow_gps": (
            mass_airflow.astype(
                np.float32
            )
        ),
    }


# ==========================================================
# COMPLETE VEHICLE TELEMETRY
# ==========================================================

def generate_vehicle_telemetry(
    duration_seconds,
    profile,
    rng,
    vehicle=None,
    physics=None,
):

    if vehicle is None:

        vehicle = generate_vehicle_parameters(
            rng
        )

    if physics is None:

        physics = generate_physics_parameters(
            rng
        )

    driving = generate_driving_behavior(
        duration_seconds,
        profile,
        rng,
        vehicle,
    )

    thermal = generate_thermal_behavior(
        driving,
        physics,
        rng,
    )

    electrical = generate_electrical_behavior(
        driving,
        physics,
        rng,
    )

    airflow = generate_airflow_behavior(
        driving,
        thermal,
        physics,
    )

    combined = {
        **driving,
        **thermal,
        **electrical,
        **airflow,
    }

    telemetry = {
        feature: combined[feature]
        for feature in SENSOR_FEATURES
    }

    return telemetry


# ==========================================================
# STANDALONE VERIFICATION
# ==========================================================

def main():

    rng = np.random.default_rng(
        RANDOM_SEED
    )

    duration = 900

    print("=" * 65)
    print("DRIVESENSE V1 - VEHICLE PHYSICS")
    print("=" * 65)

    for profile in DRIVING_PROFILES:

        vehicle = generate_vehicle_parameters(
            rng
        )

        physics = generate_physics_parameters(
            rng
        )

        telemetry = generate_vehicle_telemetry(
            duration,
            profile,
            rng,
            vehicle,
            physics,
        )

        assert tuple(
            telemetry.keys()
        ) == SENSOR_FEATURES

        assert all(
            len(values) == duration
            for values in telemetry.values()
        )

        assert all(
            np.isfinite(values).all()
            for values in telemetry.values()
        )

        coolant = telemetry[
            "coolant_temp_f"
        ]

        intake = telemetry[
            "intake_air_temp_f"
        ]

        ambient = telemetry[
            "ambient_temp_f"
        ]

        voltage = telemetry[
            "adapter_voltage"
        ]

        ecu_voltage = telemetry[
            "control_module_voltage"
        ]

        manifold = telemetry[
            "manifold_pressure_kpa"
        ]

        airflow = telemetry[
            "mass_airflow_gps"
        ]

        assert np.all(
            coolant >= ambient
        )

        assert np.all(
            coolant < 230.0
        )

        assert np.all(
            intake >= ambient
        )

        assert np.all(
            voltage > 12.0
        )

        assert np.all(
            voltage < 15.2
        )

        assert np.all(
            ecu_voltage <= voltage
        )

        assert np.all(
            manifold >= 20.0
        )

        assert np.all(
            manifold <= 101.0
        )

        assert np.all(
            airflow > 0.0
        )

        assert np.max(
            np.abs(np.diff(coolant))
        ) < 3.0

        print(f"\nPROFILE: {profile.upper()}")

        print(
            f"Samples:          {duration}"
        )

        print(
            f"Sensor fields:    {len(telemetry)}"
        )

        print(
            f"Hot start:        "
            f"{physics['hot_start']}"
        )

        print(
            f"Ambient:          "
            f"{ambient[0]:.2f} F"
        )

        print(
            f"Initial coolant:  "
            f"{coolant[0]:.2f} F"
        )

        print(
            f"Final coolant:    "
            f"{coolant[-1]:.2f} F"
        )

        print(
            f"Peak coolant:     "
            f"{np.max(coolant):.2f} F"
        )

        print(
            f"Voltage range:    "
            f"{np.min(voltage):.2f} - "
            f"{np.max(voltage):.2f} V"
        )

        print(
            f"Average airflow:  "
            f"{np.mean(airflow):.2f} g/s"
        )

        print("[PASS] Physics validation")

    # Verify deterministic generation.

    first = generate_vehicle_telemetry(
        600,
        "mixed",
        np.random.default_rng(123),
    )

    second = generate_vehicle_telemetry(
        600,
        "mixed",
        np.random.default_rng(123),
    )

    assert all(
        np.array_equal(
            first[key],
            second[key],
        )
        for key in first
    )

    print("\n[PASS] Reproducibility verification")

    print("\n" + "=" * 65)
    print("ALL VEHICLE PHYSICS TESTS PASSED")
    print("=" * 65)


if __name__ == "__main__":
    main()
