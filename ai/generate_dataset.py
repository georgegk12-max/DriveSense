
"""
DriveSense V1
Synthetic Training Dataset Generator

Combines driving behavior, vehicle physics,
progressive faults and sensor imperfections.

Produces:
    synthetic_telemetry.csv
    session_manifest.csv

All generated data is synthetic.
"""

import argparse
import csv
import json
import time

from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from ai.config import (
    DATASET_PATH,
    MANIFEST_PATH,
    DATASET_VERSION,
    RANDOM_SEED,
    TOTAL_SESSIONS,
    MIN_SESSION_SECONDS,
    MAX_SESSION_SECONDS,
    NORMAL_SESSION_RATIO,
    DRIVING_PROFILES,
    FAULT_TYPES,
    SENSOR_FEATURES,
    SAMPLE_INTERVAL_SECONDS,
    validate_config,
)

from ai.driving_behavior import (
    generate_vehicle_parameters,
)

from ai.vehicle_physics import (
    generate_physics_parameters,
    generate_vehicle_telemetry,
)

from ai.fault_injection import (
    inject_fault,
    analyze_threshold_crossings,
)

from ai.sensor_quality import (
    apply_sensor_quality,
)


# ==========================================================
# DATASET SCHEMA
# ==========================================================

GROUND_TRUTH_FIELDS = (
    "coolant_temp_f",
    "adapter_voltage",
)

TELEMETRY_COLUMNS = (
    "session_id",
    "elapsed_sec",
    *SENSOR_FEATURES,
    *(
        f"truth_{feature}"
        for feature in GROUND_TRUTH_FIELDS
    ),
)

MANIFEST_COLUMNS = (
    "dataset_version",
    "session_id",
    "session_seed",
    "source",
    "duration_seconds",
    "sample_count",
    "driving_profile",
    "fault_type",
    "fault_onset_second",
    "fault_progression_seconds",
    "fault_magnitude",
    "fault_curve_exponent",
    "overheating_crossing_second",
    "low_voltage_crossing_second",
    "high_voltage_crossing_second",
    "hot_start",
    "ambient_temp_f",
    "thermostat_temp_f",
    "thermal_time_constant",
    "nominal_charging_voltage",
    "engine_displacement_l",
    "total_measurements",
    "missing_measurements",
    "availability_pct",
    "communication_outage_count",
    "communication_outages",
    "vehicle_parameters",
    "physics_parameters",
    "sensor_biases",
)


# ==========================================================
# BALANCED SESSION PLANNING
# ==========================================================

def create_session_plan(
    total_sessions,
    rng,
):

    if total_sessions <= 0:
        raise ValueError(
            "Session count must be positive"
        )

    normal_count = int(
        round(
            total_sessions
            * NORMAL_SESSION_RATIO
        )
    )

    fault_count = (
        total_sessions - normal_count
    )

    fault_types = [
        fault
        for fault in FAULT_TYPES
        if fault != "normal"
    ]

    assignments = [
        "normal"
    ] * normal_count

    for index in range(fault_count):

        assignments.append(
            fault_types[
                index % len(fault_types)
            ]
        )

    rng.shuffle(assignments)

    profiles = [
        DRIVING_PROFILES[
            index % len(DRIVING_PROFILES)
        ]
        for index in range(total_sessions)
    ]

    rng.shuffle(profiles)

    plan = []

    for index in range(total_sessions):

        session_seed = int(
            rng.integers(
                0,
                2**63 - 1,
            )
        )

        duration = int(
            rng.integers(
                MIN_SESSION_SECONDS,
                MAX_SESSION_SECONDS + 1,
            )
        )

        plan.append({
            "session_id": (
                f"SYN_{index + 1:06d}"
            ),
            "session_seed": session_seed,
            "duration_seconds": duration,
            "driving_profile": profiles[index],
            "fault_type": assignments[index],
        })

    return plan


# ==========================================================
# SINGLE SESSION GENERATION
# ==========================================================

def generate_session(session):

    seed = session["session_seed"]

    rng = np.random.default_rng(seed)

    duration = session[
        "duration_seconds"
    ]

    profile = session[
        "driving_profile"
    ]

    fault_type = session[
        "fault_type"
    ]

    # Generate vehicle-specific parameters.

    vehicle = generate_vehicle_parameters(
        rng
    )

    physics = generate_physics_parameters(
        rng
    )

    # Generate normal vehicle behavior.

    baseline = generate_vehicle_telemetry(
        duration,
        profile,
        rng,
        vehicle,
        physics,
    )

    # Introduce progressive deterioration.

    clean, fault_parameters = inject_fault(
        baseline,
        fault_type,
        rng,
    )

    # Analyze clean threshold crossings.

    crossings = analyze_threshold_crossings(
        clean
    )

    # Introduce measurement imperfections.

    observed, quality = apply_sensor_quality(
        clean,
        rng,
    )

    # Assemble observed telemetry.

    frame_data = {
        "session_id": session["session_id"],

        "elapsed_sec": np.arange(
            duration,
            dtype=np.int32,
        ),
    }

    for feature in SENSOR_FEATURES:

        frame_data[feature] = (
            observed[feature]
        )

    # Ground truth is retained exclusively
    # for future label generation.

    for feature in GROUND_TRUTH_FIELDS:

        frame_data[
            f"truth_{feature}"
        ] = clean[feature]

    frame = pd.DataFrame(
        frame_data,
        columns=TELEMETRY_COLUMNS,
    )

    # Assemble session metadata.

    manifest = {
        "dataset_version": DATASET_VERSION,

        "session_id": session["session_id"],

        "session_seed": seed,

        "source": "Synthetic",

        "duration_seconds": duration,

        "sample_count": len(frame),

        "driving_profile": profile,

        "fault_type": fault_type,

        "fault_onset_second": (
            fault_parameters["onset_second"]
        ),

        "fault_progression_seconds": (
            fault_parameters[
                "progression_seconds"
            ]
        ),

        "fault_magnitude": (
            fault_parameters["magnitude"]
        ),

        "fault_curve_exponent": (
            fault_parameters["curve_exponent"]
        ),

        **crossings,

        "hot_start": physics["hot_start"],

        "ambient_temp_f": (
            vehicle["ambient_temp_f"]
        ),

        "thermostat_temp_f": (
            physics["thermostat_temp_f"]
        ),

        "thermal_time_constant": (
            physics["thermal_time_constant"]
        ),

        "nominal_charging_voltage": (
            physics["charging_voltage"]
        ),

        "engine_displacement_l": (
            physics["engine_displacement_l"]
        ),

        "total_measurements": (
            quality["total_measurements"]
        ),

        "missing_measurements": (
            quality["missing_measurements"]
        ),

        "availability_pct": (
            quality["overall_availability_pct"]
        ),

        "communication_outage_count": len(
            quality["communication_outages"]
        ),

        "communication_outages": json.dumps(
            quality["communication_outages"]
        ),

        "vehicle_parameters": json.dumps(
            vehicle,
            sort_keys=True,
        ),

        "physics_parameters": json.dumps(
            physics,
            sort_keys=True,
        ),

        "sensor_biases": json.dumps(
            quality["sensor_biases"],
            sort_keys=True,
        ),
    }

    validate_session(
        frame,
        manifest,
    )

    return frame, manifest


# ==========================================================
# SESSION VALIDATION
# ==========================================================

def validate_session(
    frame,
    manifest,
):

    if tuple(frame.columns) != TELEMETRY_COLUMNS:

        raise ValueError(
            "Unexpected telemetry columns"
        )

    if len(frame) != manifest["sample_count"]:

        raise ValueError(
            "Session sample count mismatch"
        )

    if frame["session_id"].nunique() != 1:

        raise ValueError(
            "Multiple session IDs detected"
        )

    if frame["session_id"].iloc[0] != (
        manifest["session_id"]
    ):

        raise ValueError(
            "Session ID mismatch"
        )

    elapsed = frame[
        "elapsed_sec"
    ].to_numpy()

    expected = np.arange(
        len(frame)
    )

    if not np.array_equal(
        elapsed,
        expected,
    ):

        raise ValueError(
            "Invalid elapsed time sequence"
        )

    observed = frame[
        list(SENSOR_FEATURES)
    ].to_numpy()

    if np.isinf(observed).any():

        raise ValueError(
            "Infinite observed measurements"
        )

    for feature in GROUND_TRUTH_FIELDS:

        truth = frame[
            f"truth_{feature}"
        ].to_numpy()

        if not np.isfinite(truth).all():

            raise ValueError(
                f"Invalid ground truth: {feature}"
            )

    missing_count = int(
        np.isnan(observed).sum()
    )

    if missing_count != (
        manifest["missing_measurements"]
    ):

        raise ValueError(
            "Missing measurement count mismatch"
        )

    if observed.size != (
        manifest["total_measurements"]
    ):

        raise ValueError(
            "Measurement count mismatch"
        )

    return True


# ==========================================================
# DATASET GENERATION
# ==========================================================

def generate_dataset(
    total_sessions,
    dataset_path,
    manifest_path,
):

    validate_config()

    if SAMPLE_INTERVAL_SECONDS != 1:

        raise ValueError(
            "Current generator requires "
            "one-second sampling"
        )

    dataset_path = Path(dataset_path)

    manifest_path = Path(manifest_path)

    if dataset_path.resolve() == (
        manifest_path.resolve()
    ):

        raise ValueError(
            "Output paths must be different"
        )

    dataset_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    manifest_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    dataset_temp = dataset_path.with_suffix(
        ".csv.tmp"
    )

    manifest_temp = manifest_path.with_suffix(
        ".csv.tmp"
    )

    for path in (
        dataset_path,
        manifest_path,
        dataset_temp,
        manifest_temp,
    ):

        if path.exists():

            raise FileExistsError(
                f"Output already exists: {path}"
            )

    rng = np.random.default_rng(
        RANDOM_SEED
    )

    plan = create_session_plan(
        total_sessions,
        rng,
    )

    fault_counts = Counter()

    profile_counts = Counter()

    crossing_counts = Counter()

    total_rows = 0

    total_measurements = 0

    total_missing = 0

    total_outages = 0

    started = time.perf_counter()

    print("=" * 65)
    print("DRIVESENSE V1 - DATASET GENERATOR")
    print("=" * 65)

    print(
        f"Dataset version: {DATASET_VERSION}"
    )

    print(
        f"Random seed: {RANDOM_SEED}"
    )

    print(
        f"Planned sessions: {total_sessions:,}"
    )

    print(
        f"Telemetry output: {dataset_path}"
    )

    print(
        f"Manifest output: {manifest_path}"
    )

    print("\nGenerating dataset...\n")

    try:

        with (
            dataset_temp.open(
                "x",
                encoding="utf-8",
                newline="",
            ) as dataset_file,

            manifest_temp.open(
                "x",
                encoding="utf-8",
                newline="",
            ) as manifest_file,
        ):

            manifest_writer = csv.DictWriter(
                manifest_file,
                fieldnames=MANIFEST_COLUMNS,
            )

            manifest_writer.writeheader()

            for index, session in enumerate(
                plan,
                start=1,
            ):

                frame, manifest = (
                    generate_session(session)
                )

                frame.to_csv(
                    dataset_file,
                    index=False,
                    header=(index == 1),
                    na_rep="",
                    float_format="%.6f",
                )

                manifest_writer.writerow(
                    manifest
                )

                total_rows += len(frame)

                total_measurements += manifest[
                    "total_measurements"
                ]

                total_missing += manifest[
                    "missing_measurements"
                ]

                total_outages += manifest[
                    "communication_outage_count"
                ]

                fault_counts[
                    manifest["fault_type"]
                ] += 1

                profile_counts[
                    manifest["driving_profile"]
                ] += 1

                for key in (
                    "overheating_crossing_second",
                    "low_voltage_crossing_second",
                    "high_voltage_crossing_second",
                ):

                    if manifest[key] is not None:

                        crossing_counts[key] += 1

                if (
                    index == 1
                    or index % 100 == 0
                    or index == total_sessions
                ):

                    elapsed = (
                        time.perf_counter()
                        - started
                    )

                    rate = index / max(
                        elapsed,
                        0.001,
                    )

                    remaining = (
                        total_sessions - index
                    ) / rate

                    progress = (
                        index
                        / total_sessions
                        * 100.0
                    )

                    print(
                        f"[{progress:6.2f}%] "
                        f"{index:,}/{total_sessions:,} "
                        f"sessions | "
                        f"{total_rows:,} rows | "
                        f"ETA {remaining:.1f}s",
                        flush=True,
                    )

        # Publish completed temporary files.

        dataset_temp.rename(dataset_path)

        manifest_temp.rename(manifest_path)

    except BaseException:

        for path in (
            dataset_temp,
            manifest_temp,
        ):

            if path.exists():
                path.unlink()

        raise

    elapsed = (
        time.perf_counter()
        - started
    )

    availability = (
        100.0
        * (
            total_measurements
            - total_missing
        )
        / total_measurements
    )

    dataset_size = (
        dataset_path.stat().st_size
        / 1024**2
    )

    manifest_size = (
        manifest_path.stat().st_size
        / 1024**2
    )

    print("\n" + "=" * 65)
    print("DATASET GENERATION SUMMARY")
    print("=" * 65)

    print(
        f"Sessions:             {total_sessions:,}"
    )

    print(
        f"Telemetry rows:       {total_rows:,}"
    )

    print(
        f"Sensor measurements:  "
        f"{total_measurements:,}"
    )

    print(
        f"Missing measurements: {total_missing:,}"
    )

    print(
        f"Sensor availability:  {availability:.2f}%"
    )

    print(
        f"Communication outages: {total_outages:,}"
    )

    print(
        f"Generation time:      {elapsed:.2f}s"
    )

    print("\nFAULT DISTRIBUTION")

    for fault in FAULT_TYPES:

        print(
            f"{fault:25s} "
            f"{fault_counts[fault]:,}"
        )

    print("\nDRIVING PROFILE DISTRIBUTION")

    for profile in DRIVING_PROFILES:

        print(
            f"{profile:25s} "
            f"{profile_counts[profile]:,}"
        )

    print("\nTHRESHOLD-CROSSING SESSIONS")

    for key in (
        "overheating_crossing_second",
        "low_voltage_crossing_second",
        "high_voltage_crossing_second",
    ):

        print(
            f"{key:35s} "
            f"{crossing_counts[key]:,}"
        )

    print("\nOUTPUT FILES")

    print(
        f"Telemetry: {dataset_size:.2f} MB"
    )

    print(
        f"Manifest:  {manifest_size:.2f} MB"
    )

    print(
        f"Total:     "
        f"{dataset_size + manifest_size:.2f} MB"
    )

    print("\n" + "=" * 65)
    print("DATASET GENERATION COMPLETED")
    print("=" * 65)


# ==========================================================
# COMMAND LINE INTERFACE
# ==========================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "DriveSense synthetic training "
            "dataset generator"
        )
    )

    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help=(
            "Generate a small 12-session "
            "verification dataset"
        ),
    )

    args = parser.parse_args()

    if args.smoke_test:

        dataset_path = DATASET_PATH.with_name(
            "smoke_telemetry.csv"
        )

        manifest_path = MANIFEST_PATH.with_name(
            "smoke_manifest.csv"
        )

        total_sessions = 12

    else:

        dataset_path = DATASET_PATH

        manifest_path = MANIFEST_PATH

        total_sessions = TOTAL_SESSIONS

    generate_dataset(
        total_sessions,
        dataset_path,
        manifest_path,
    )


if __name__ == "__main__":
    main()
