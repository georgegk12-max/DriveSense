
"""
DriveSense V1
Synthetic Driving Behavior Generator

Generates reproducible driving profiles for
predictive intelligence dataset development.

All generated measurements are synthetic.
"""

import numpy as np

from ai.config import (
    DRIVING_PROFILES,
    RANDOM_SEED,
)


# ==========================================================
# PROFILE PARAMETERS
# ==========================================================

PROFILE_SETTINGS = {
    "city": {
        "speed_range": (20.0, 45.0),
        "stop_probability": 0.35,
        "segment_range": (8, 40),
        "load_bias": 0.0,
    },
    "highway": {
        "speed_range": (55.0, 80.0),
        "stop_probability": 0.01,
        "segment_range": (30, 120),
        "load_bias": 5.0,
    },
    "mixed": {
        "speed_range": (15.0, 75.0),
        "stop_probability": 0.20,
        "segment_range": (10, 70),
        "load_bias": 3.0,
    },
    "stop_and_go": {
        "speed_range": (5.0, 25.0),
        "stop_probability": 0.50,
        "segment_range": (4, 20),
        "load_bias": 0.0,
    },
    "extended_idle": {
        "speed_range": (0.0, 0.0),
        "stop_probability": 1.0,
        "segment_range": (30, 120),
        "load_bias": 0.0,
    },
    "high_load": {
        "speed_range": (30.0, 75.0),
        "stop_probability": 0.05,
        "segment_range": (15, 60),
        "load_bias": 25.0,
    },
}


# ==========================================================
# VEHICLE CHARACTERISTICS
# ==========================================================

def generate_vehicle_parameters(rng):

    return {
        "idle_rpm": float(
            rng.uniform(650.0, 850.0)
        ),

        "rpm_per_mph": float(
            rng.uniform(17.0, 27.0)
        ),

        "maximum_acceleration": float(
            rng.uniform(2.0, 5.0)
        ),

        "maximum_deceleration": float(
            rng.uniform(3.0, 7.0)
        ),

        "base_engine_load": float(
            rng.uniform(12.0, 24.0)
        ),

        "ambient_temp_f": float(
            rng.uniform(15.0, 110.0)
        ),

        "driving_aggressiveness": float(
            rng.uniform(0.65, 1.35)
        ),
    }


# ==========================================================
# TARGET SPEED GENERATION
# ==========================================================

def generate_target_speeds(
    duration_seconds,
    profile,
    rng,
):

    if profile not in PROFILE_SETTINGS:
        raise ValueError(
            f"Unknown driving profile: {profile}"
        )

    settings = PROFILE_SETTINGS[profile]

    targets = np.zeros(
        duration_seconds,
        dtype=np.float32,
    )

    position = 0

    while position < duration_seconds:

        minimum, maximum = (
            settings["segment_range"]
        )

        segment_length = int(
            rng.integers(
                minimum,
                maximum + 1,
            )
        )

        if (
            rng.random()
            < settings["stop_probability"]
        ):
            target = 0.0

        else:
            target = float(
                rng.uniform(
                    *settings["speed_range"]
                )
            )

        end = min(
            position + segment_length,
            duration_seconds,
        )

        targets[position:end] = target

        position = end

    return targets


# ==========================================================
# DRIVING BEHAVIOR
# ==========================================================

def generate_driving_behavior(
    duration_seconds,
    profile,
    rng,
    vehicle=None,
):

    if duration_seconds <= 0:
        raise ValueError(
            "Duration must be positive"
        )

    if profile not in DRIVING_PROFILES:
        raise ValueError(
            f"Unsupported profile: {profile}"
        )

    if vehicle is None:
        vehicle = generate_vehicle_parameters(
            rng
        )

    settings = PROFILE_SETTINGS[profile]

    targets = generate_target_speeds(
        duration_seconds,
        profile,
        rng,
    )

    speed = np.zeros(
        duration_seconds,
        dtype=np.float32,
    )

    acceleration = np.zeros_like(speed)
    rpm = np.zeros_like(speed)
    load = np.zeros_like(speed)
    throttle = np.zeros_like(speed)

    aggressiveness = (
        vehicle["driving_aggressiveness"]
    )

    current_speed = 0.0

    for second in range(duration_seconds):

        target = float(targets[second])

        speed_error = (
            target - current_speed
        )

        desired_acceleration = (
            speed_error
            * 0.25
            * aggressiveness
        )

        change = float(
            np.clip(
                desired_acceleration,
                -vehicle["maximum_deceleration"],
                vehicle["maximum_acceleration"],
            )
        )

        next_speed = float(
            np.clip(
                current_speed + change,
                0.0,
                90.0,
            )
        )

        if target == 0.0 and next_speed < 0.5:
            next_speed = 0.0

        actual_acceleration = (
            next_speed - current_speed
        )

        current_speed = next_speed

        speed[second] = current_speed

        acceleration[second] = (
            actual_acceleration
        )

        positive_acceleration = max(
            0.0,
            actual_acceleration,
        )

        # Approximate engine speed.
        # This is not a transmission simulation.

        engine_rpm = (
            vehicle["idle_rpm"]
            + current_speed
            * vehicle["rpm_per_mph"]
            + positive_acceleration * 220.0
            + rng.normal(0.0, 35.0)
        )

        rpm[second] = np.clip(
            engine_rpm,
            550.0,
            5500.0,
        )

        # Approximate engine load.

        load_bias = (
            settings["load_bias"]
            if current_speed > 1.0
            else 0.0
        )

        engine_load = (
            vehicle["base_engine_load"]
            + current_speed * 0.40
            + positive_acceleration * 9.0
            + load_bias
            + rng.normal(0.0, 2.0)
        )

        load[second] = np.clip(
            engine_load,
            5.0,
            100.0,
        )

        # Approximate throttle position.

        throttle_position = (
            4.0
            + current_speed * 0.35
            + positive_acceleration * 12.0
            + load_bias * 0.5
            + rng.normal(0.0, 1.5)
        )

        throttle[second] = np.clip(
            throttle_position,
            0.0,
            100.0,
        )

    return {
        "speed_mph": speed,
        "acceleration_mph_per_sec": acceleration,
        "engine_rpm": rpm,
        "engine_load_pct": load,
        "throttle_position_pct": throttle,

        "engine_runtime_sec": np.arange(
            1,
            duration_seconds + 1,
            dtype=np.float32,
        ),

        "ambient_temp_f": np.full(
            duration_seconds,
            vehicle["ambient_temp_f"],
            dtype=np.float32,
        ),
    }


# ==========================================================
# STANDALONE VERIFICATION
# ==========================================================

def main():

    rng = np.random.default_rng(
        RANDOM_SEED
    )

    duration = 600

    print("=" * 65)
    print("DRIVESENSE V1 - DRIVING BEHAVIOR GENERATOR")
    print("=" * 65)

    for profile in DRIVING_PROFILES:

        vehicle = generate_vehicle_parameters(
            rng
        )

        data = generate_driving_behavior(
            duration,
            profile,
            rng,
            vehicle,
        )

        speed = data["speed_mph"]
        rpm = data["engine_rpm"]
        load = data["engine_load_pct"]

        assert all(
            len(values) == duration
            for values in data.values()
        )

        assert all(
            np.isfinite(values).all()
            for values in data.values()
        )

        assert np.all(speed >= 0)
        assert np.all(speed <= 90)

        assert np.all(rpm >= 550)
        assert np.all(rpm <= 5500)

        assert np.all(load >= 5)
        assert np.all(load <= 100)

        assert np.all(
            data["throttle_position_pct"] >= 0
        )

        assert np.all(
            data["throttle_position_pct"] <= 100
        )

        assert np.all(
            data["acceleration_mph_per_sec"]
            <= vehicle["maximum_acceleration"] + 0.001
        )

        assert np.all(
            data["acceleration_mph_per_sec"]
            >= -vehicle["maximum_deceleration"] - 0.001
        )

        if profile == "extended_idle":
            assert np.all(speed == 0)

        print(f"\nPROFILE: {profile.upper()}")

        print(
            f"Samples:       {len(speed)}"
        )

        print(
            f"Average speed: {np.mean(speed):.2f} MPH"
        )

        print(
            f"Maximum speed: {np.max(speed):.2f} MPH"
        )

        print(
            f"Average RPM:   {np.mean(rpm):.2f}"
        )

        print(
            f"Average load:  {np.mean(load):.2f}%"
        )

        print(
            f"Idle time:     "
            f"{np.sum(speed < 1.0)} seconds"
        )

        print("[PASS] Profile validation")

    # Verify reproducibility.

    first = generate_driving_behavior(
        600,
        "mixed",
        np.random.default_rng(123),
    )

    second = generate_driving_behavior(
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
    print("ALL DRIVING BEHAVIOR TESTS PASSED")
    print("=" * 65)


if __name__ == "__main__":
    main()
