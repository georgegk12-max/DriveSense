
"""
DriveSense V1
Prediction Label Generation

Generates future fault prediction labels using
clean synthetic ground truth.

Observed measurements determine window quality.
Ground truth determines prediction targets.

No neural network training is performed.
"""

import json
import time

import numpy as np
import pandas as pd

from ai.config import (
    DATASET_PATH,
    MANIFEST_PATH,
    DATASET_DIR,
    REPORT_DIR,
    DATASET_VERSION,
    SENSOR_FEATURES,
    PREDICTION_TARGETS,
    OBSERVATION_WINDOW_SECONDS,
    PREDICTION_HORIZON_SECONDS,
    WINDOW_STRIDE_SECONDS,
    MIN_VALID_SENSOR_RATIO,
    WARNING_PERSISTENCE_SECONDS,
    COOLANT_WARNING_F,
    LOW_CHARGING_VOLTAGE,
    HIGH_CHARGING_VOLTAGE,
)

from ai.analyze_dataset import (
    verify_dataset_fingerprints,
)

from ai.validate_dataset import (
    require,
    calculate_sha256,
)


# ==========================================================
# OUTPUT CONFIGURATION
# ==========================================================

LABEL_PATH = (
    DATASET_DIR / "prediction_labels.csv"
)

REPORT_PATH = (
    REPORT_DIR / "prediction_label_validation.json"
)

LABEL_VERSION = "1.0.0"

LABEL_COLUMNS = (
    "session_id",
    "window_start_second",
    "window_end_second",
    "prediction_end_second",
    "minimum_sensor_availability",
    *PREDICTION_TARGETS,
)


# ==========================================================
# PERSISTENT THRESHOLD DETECTION
# ==========================================================

def find_first_persistent_crossing(
    condition,
    persistence=WARNING_PERSISTENCE_SECONDS,
):

    condition = np.asarray(
        condition,
        dtype=bool,
    )

    if persistence <= 0:
        raise ValueError(
            "Persistence must be positive"
        )

    if len(condition) < persistence:
        return None

    consecutive = np.convolve(
        condition.astype(np.int32),
        np.ones(
            persistence,
            dtype=np.int32,
        ),
        mode="valid",
    )

    crossings = np.flatnonzero(
        consecutive == persistence
    )

    if len(crossings) == 0:
        return None

    # Return the beginning of the first
    # persistent threshold violation.

    return int(crossings[0])


def calculate_persistent_events(session):

    coolant = session[
        "truth_coolant_temp_f"
    ].to_numpy()

    voltage = session[
        "truth_adapter_voltage"
    ].to_numpy()

    return {
        "overheating_risk": (
            find_first_persistent_crossing(
                coolant >= COOLANT_WARNING_F
            )
        ),

        "low_voltage_risk": (
            find_first_persistent_crossing(
                voltage <= LOW_CHARGING_VOLTAGE
            )
        ),

        "high_voltage_risk": (
            find_first_persistent_crossing(
                voltage >= HIGH_CHARGING_VOLTAGE
            )
        ),
    }


# ==========================================================
# INDIVIDUAL TARGET LABEL
# ==========================================================

def calculate_target_label(
    event_second,
    observation_end,
    prediction_end,
):

    # No persistent warning event.
    if event_second is None:
        return 0

    # The event has already started.
    # Exclude this target from early-warning
    # training and evaluation.
    if event_second <= observation_end:
        return -1

    # A persistent event begins within
    # the future prediction horizon.
    if event_second <= prediction_end:
        return 1

    # Event occurs beyond the horizon.
    return 0


# ==========================================================
# GENERATE LABELS FOR ONE SESSION
# ==========================================================

def generate_session_labels(session):

    session_id = str(
        session["session_id"].iloc[0]
    )

    duration = len(session)

    events = calculate_persistent_events(
        session
    )

    observed = session[
        list(SENSOR_FEATURES)
    ].to_numpy(
        dtype=np.float64
    )

    valid = np.isfinite(
        observed
    ).astype(np.int32)

    # Cumulative valid sample counts allow
    # efficient window availability checks.

    cumulative_valid = np.vstack([
        np.zeros(
            (1, len(SENSOR_FEATURES)),
            dtype=np.int32,
        ),
        np.cumsum(
            valid,
            axis=0,
            dtype=np.int32,
        ),
    ])

    rows = []

    statistics = {
        "candidate_windows": 0,
        "quality_rejected_windows": 0,
        "all_targets_excluded_windows": 0,
        "accepted_windows": 0,
    }

    # Reserve additional future samples so
    # persistence can be confirmed even when
    # an event begins at the horizon boundary.

    required_future = (
        PREDICTION_HORIZON_SECONDS
        + WARNING_PERSISTENCE_SECONDS
        - 1
    )

    for start in range(
        0,
        duration
        - OBSERVATION_WINDOW_SECONDS
        - required_future
        + 1,
        WINDOW_STRIDE_SECONDS,
    ):

        statistics[
            "candidate_windows"
        ] += 1

        end = (
            start
            + OBSERVATION_WINDOW_SECONDS
            - 1
        )

        prediction_end = (
            end
            + PREDICTION_HORIZON_SECONDS
        )

        valid_counts = (
            cumulative_valid[end + 1]
            - cumulative_valid[start]
        )

        availability = (
            valid_counts
            / OBSERVATION_WINDOW_SECONDS
        )

        minimum_availability = float(
            availability.min()
        )

        if minimum_availability < (
            MIN_VALID_SENSOR_RATIO
        ):

            statistics[
                "quality_rejected_windows"
            ] += 1

            continue

        labels = {
            target: calculate_target_label(
                events[target],
                end,
                prediction_end,
            )
            for target in PREDICTION_TARGETS
        }

        if all(
            label == -1
            for label in labels.values()
        ):

            statistics[
                "all_targets_excluded_windows"
            ] += 1

            continue

        rows.append({
            "session_id": session_id,

            "window_start_second": start,

            "window_end_second": end,

            "prediction_end_second": (
                prediction_end
            ),

            "minimum_sensor_availability": (
                minimum_availability
            ),

            **labels,
        })

        statistics[
            "accepted_windows"
        ] += 1

    return rows, events, statistics


# ==========================================================
# INDEPENDENT LABEL VALIDATION
# ==========================================================

def validate_session_labels(
    session,
    rows,
):

    coolant = session[
        "truth_coolant_temp_f"
    ].to_numpy()

    voltage = session[
        "truth_adapter_voltage"
    ].to_numpy()

    conditions = {
        "overheating_risk": (
            coolant >= COOLANT_WARNING_F
        ),

        "low_voltage_risk": (
            voltage <= LOW_CHARGING_VOLTAGE
        ),

        "high_voltage_risk": (
            voltage >= HIGH_CHARGING_VOLTAGE
        ),
    }

    # Independently detect persistent events
    # using a consecutive-sample counter.

    reference_events = {}

    for target, condition in conditions.items():

        consecutive = 0
        event = None

        for index, violation in enumerate(
            condition
        ):

            if violation:
                consecutive += 1
            else:
                consecutive = 0

            if consecutive == (
                WARNING_PERSISTENCE_SECONDS
            ):

                event = (
                    index
                    - WARNING_PERSISTENCE_SECONDS
                    + 1
                )

                break

        reference_events[target] = event

    observed = session[
        list(SENSOR_FEATURES)
    ].to_numpy()

    previous_start = -1

    for row in rows:

        start = row[
            "window_start_second"
        ]

        end = row[
            "window_end_second"
        ]

        future_end = row[
            "prediction_end_second"
        ]

        assert start > previous_start

        assert start % WINDOW_STRIDE_SECONDS == 0

        assert (
            end - start + 1
            == OBSERVATION_WINDOW_SECONDS
        )

        assert (
            future_end - end
            == PREDICTION_HORIZON_SECONDS
        )

        assert (
            future_end
            + WARNING_PERSISTENCE_SECONDS
            <= len(session)
        )

        assert row["session_id"] == str(
            session["session_id"].iloc[0]
        )

        availability = np.isfinite(
            observed[start:end + 1]
        ).mean(axis=0)

        assert np.all(
            availability >= MIN_VALID_SENSOR_RATIO
        )

        assert np.isclose(
            availability.min(),
            row["minimum_sensor_availability"],
        )

        for target in PREDICTION_TARGETS:

            event = reference_events[target]

            actual = row[target]

            assert actual in (-1, 0, 1)

            if event is None:

                assert actual == 0

            elif event <= end:

                assert actual == -1

            elif end < event <= future_end:

                assert actual == 1

            else:

                assert actual == 0

        previous_start = start

    return reference_events


# ==========================================================
# BOUNDARY CONDITION TESTS
# ==========================================================

def run_unit_tests():

    print("\nPREDICTION LABEL UNIT TESTS")

    require(
        find_first_persistent_crossing(
            [False, True, True, False],
            persistence=3,
        ) is None,
        "Transient crossing rejected",
    )

    require(
        find_first_persistent_crossing(
            [False, True, True, True],
            persistence=3,
        ) == 1,
        "Persistent crossing detected",
    )

    require(
        find_first_persistent_crossing(
            [True, True, True],
            persistence=3,
        ) == 0,
        "Event at session start detected",
    )

    require(
        find_first_persistent_crossing(
            [False, False, False],
            persistence=3,
        ) is None,
        "Normal signal produces no event",
    )

    require(
        calculate_target_label(
            None, 29, 89
        ) == 0,
        "No future event produces negative label",
    )

    require(
        calculate_target_label(
            30, 29, 89
        ) == 1,
        "Event immediately after observation detected",
    )

    require(
        calculate_target_label(
            89, 29, 89
        ) == 1,
        "Prediction horizon boundary included",
    )

    require(
        calculate_target_label(
            90, 29, 89
        ) == 0,
        "Event beyond prediction horizon excluded",
    )

    require(
        calculate_target_label(
            29, 29, 89
        ) == -1,
        "Existing event excluded from prediction",
    )

    require(
        calculate_target_label(
            10, 29, 89
        ) == -1,
        "Previously crossed event excluded",
    )


# ==========================================================
# DATASET LABEL GENERATION
# ==========================================================

def main():

    started = time.perf_counter()

    print("=" * 65)
    print("DRIVESENSE V1 - PREDICTION LABEL GENERATION")
    print("=" * 65)

    fingerprints = (
        verify_dataset_fingerprints()
    )

    run_unit_tests()

    print("\nLoading validated telemetry...")

    telemetry = pd.read_csv(
        DATASET_PATH,
        dtype={
            "session_id": "string",
            "elapsed_sec": np.int32,
        },
    )

    manifest = pd.read_csv(
        MANIFEST_PATH,
        dtype={
            "session_id": "string",
        },
    )

    manifest_lookup = (
        manifest.set_index("session_id")
    )

    all_rows = []

    totals = {
        "candidate_windows": 0,
        "quality_rejected_windows": 0,
        "all_targets_excluded_windows": 0,
        "accepted_windows": 0,
    }

    event_counts = {
        target: 0
        for target in PREDICTION_TARGETS
    }

    positive_session_counts = {
        target: 0
        for target in PREDICTION_TARGETS
    }

    lead_times = {
        target: []
        for target in PREDICTION_TARGETS
    }

    normal_positive_labels = 0

    groups = telemetry.groupby(
        "session_id",
        sort=False,
    )

    print("\nGenerating and verifying labels...")

    for index, (session_id, session) in enumerate(
        groups,
        start=1,
    ):

        rows, events, statistics = (
            generate_session_labels(session)
        )

        reference_events = (
            validate_session_labels(
                session,
                rows,
            )
        )

        assert events == reference_events

        fault_type = manifest_lookup.loc[
            session_id,
            "fault_type",
        ]

        for key, value in statistics.items():

            totals[key] += value

        for target in PREDICTION_TARGETS:

            event = events[target]

            if event is not None:

                event_counts[target] += 1

            positive_rows = [
                row
                for row in rows
                if row[target] == 1
            ]

            if positive_rows:

                positive_session_counts[
                    target
                ] += 1

                lead_times[target].extend([
                    event - row["window_end_second"]
                    for row in positive_rows
                ])

                if fault_type == "normal":

                    normal_positive_labels += len(
                        positive_rows
                    )

        all_rows.extend(rows)

        if (
            index == 1
            or index % 200 == 0
            or index == len(manifest)
        ):

            print(
                f"[{index:4d}/{len(manifest)}] "
                f"Accepted windows: "
                f"{len(all_rows):,}",
                flush=True,
            )

    labels = pd.DataFrame(
        all_rows,
        columns=LABEL_COLUMNS,
    )

    # ======================================================
    # GLOBAL VALIDATION
    # ======================================================

    print("\nGLOBAL LABEL VALIDATION")

    require(
        len(labels) > 0,
        "Prediction windows generated",
    )

    require(
        len(labels) == totals["accepted_windows"],
        "Accepted window count matches",
    )

    require(
        totals["candidate_windows"]
        ==
        totals["accepted_windows"]
        + totals["quality_rejected_windows"]
        + totals["all_targets_excluded_windows"],
        "Window accounting is consistent",
    )

    require(
        not labels.duplicated(
            subset=[
                "session_id",
                "window_start_second",
            ]
        ).any(),
        "No duplicate prediction windows",
    )

    require(
        set(labels["session_id"]).issubset(
            set(manifest["session_id"])
        ),
        "All windows reference valid sessions",
    )

    require(
        normal_positive_labels == 0,
        "Normal sessions contain no positive labels",
    )

    require(
        labels[
            "minimum_sensor_availability"
        ].ge(
            MIN_VALID_SENSOR_RATIO
        ).all(),
        "Every accepted window meets sensor quality requirements",
    )

    require(
        not any(
            column.startswith("truth_")
            for column in labels.columns
        ),
        "Ground truth measurements excluded from label export",
    )

    target_summary = {}

    print("\nTARGET DISTRIBUTION")

    for target in PREDICTION_TARGETS:

        positive = int(
            labels[target].eq(1).sum()
        )

        negative = int(
            labels[target].eq(0).sum()
        )

        excluded = int(
            labels[target].eq(-1).sum()
        )

        require(
            positive + negative + excluded
            == len(labels),
            f"{target}: complete label accounting",
        )

        require(
            positive > 0 and negative > 0,
            f"{target}: both prediction classes available",
        )

        leads = np.asarray(
            lead_times[target]
        )

        require(
            np.all(leads >= 1)
            and np.all(
                leads <= PREDICTION_HORIZON_SECONDS
            ),
            f"{target}: valid future lead times",
        )

        prevalence = (
            100.0
            * positive
            / (positive + negative)
        )

        target_summary[target] = {
            "positive_windows": positive,
            "negative_windows": negative,
            "excluded_windows": excluded,
            "positive_rate_pct": prevalence,
            "persistent_event_sessions": (
                event_counts[target]
            ),
            "positive_sessions": (
                positive_session_counts[target]
            ),
            "minimum_label_lead_seconds": (
                int(leads.min())
            ),
            "maximum_label_lead_seconds": (
                int(leads.max())
            ),
            "mean_label_lead_seconds": (
                float(leads.mean())
            ),
        }

        print(f"\n{target}")

        print(
            f"  Positive windows: {positive:,}"
        )

        print(
            f"  Negative windows: {negative:,}"
        )

        print(
            f"  Excluded windows: {excluded:,}"
        )

        print(
            f"  Positive rate:    {prevalence:.2f}%"
        )

        print(
            f"  Persistent event sessions: "
            f"{event_counts[target]:,}"
        )

        print(
            f"  Sessions with positive windows: "
            f"{positive_session_counts[target]:,}"
        )

        print(
            f"  Mean label lead time: "
            f"{leads.mean():.2f}s"
        )

    # ======================================================
    # EXPORT VALIDATED LABELS
    # ======================================================

    DATASET_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_path = LABEL_PATH.with_suffix(
        ".csv.tmp"
    )

    labels.to_csv(
        temporary_path,
        index=False,
        float_format="%.8f",
    )

    temporary_path.replace(
        LABEL_PATH
    )

    elapsed = (
        time.perf_counter()
        - started
    )

    report = {
        "dataset_version": DATASET_VERSION,

        "label_version": LABEL_VERSION,

        "validation_stage": "19.3.3",

        "label_validation": "passed",

        "source": "Synthetic",

        "dataset_fingerprints": fingerprints,

        "observation_seconds": (
            OBSERVATION_WINDOW_SECONDS
        ),

        "prediction_horizon_seconds": (
            PREDICTION_HORIZON_SECONDS
        ),

        "window_stride_seconds": (
            WINDOW_STRIDE_SECONDS
        ),

        "warning_persistence_samples": (
            WARNING_PERSISTENCE_SECONDS
        ),

        "minimum_sensor_availability": (
            MIN_VALID_SENSOR_RATIO
        ),

        "window_statistics": totals,

        "target_statistics": target_summary,

        "labels_file": {
            "filename": LABEL_PATH.name,
            "bytes": LABEL_PATH.stat().st_size,
            "sha256": calculate_sha256(
                LABEL_PATH
            ),
        },

        "generation_time_seconds": elapsed,

        "limitations": [
            "Synthetic ground truth only",
            "First persistent event per target",
            "No repeated-event prediction",
            "Overlapping observation windows",
            "No simultaneous injected faults",
            "Label lead time is not model performance",
        ],
    }

    REPORT_PATH.write_text(
        json.dumps(
            report,
            indent=4,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    print("\n" + "=" * 65)
    print("PREDICTION LABEL GENERATION SUMMARY")
    print("=" * 65)

    print(
        f"Candidate windows: "
        f"{totals['candidate_windows']:,}"
    )

    print(
        f"Quality rejected:  "
        f"{totals['quality_rejected_windows']:,}"
    )

    print(
        f"Fully excluded:    "
        f"{totals['all_targets_excluded_windows']:,}"
    )

    print(
        f"Accepted windows:  "
        f"{len(labels):,}"
    )

    print(
        f"Generation time:   {elapsed:.2f}s"
    )

    print(f"\nLabels: {LABEL_PATH}")

    print(f"Report: {REPORT_PATH}")

    print("\nOriginal dataset modifications: NONE")
    print("Production database writes: NONE")

    print("\n" + "=" * 65)
    print("ALL PREDICTION LABEL TESTS PASSED")
    print("=" * 65)


if __name__ == "__main__":
    main()
