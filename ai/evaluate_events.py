
"""
DriveSense V1
Stage 19.7.4 - Event-Level Evaluation

Compares:
    - Conventional linear projection
    - Optimized neural network
    - Hybrid OR prediction
    - Hybrid AND prediction

Evaluates:
    - Fault event detection
    - Missed fault events
    - False warning episodes
    - Advance warning time
    - Warning persistence

Validation partition only.
"""

import csv
import json
import time

import numpy as np

from ai.config import (
    MANIFEST_PATH,
    REPORT_DIR,
    PREDICTION_TARGETS,
    PREDICTION_HORIZON_SECONDS,
    WINDOW_STRIDE_SECONDS,
    WARNING_PERSISTENCE_SECONDS,
)

from ai.optimize_thresholds import (
    REPORT_PATH as OPTIMIZATION_REPORT_PATH,
    BASELINE_PATH,
    CANDIDATE_PATH,
    load_predictions,
)

from ai.validate_dataset import calculate_sha256


EVENT_EVALUATION_VERSION = "1.0.0"

REPORT_PATH = (
    REPORT_DIR / "event_level_evaluation.json"
)

CROSSING_COLUMNS = (
    "overheating_crossing_second",
    "low_voltage_crossing_second",
    "high_voltage_crossing_second",
)

PERSISTENCE_OPTIONS = (1, 2, 3, 4)

THRESHOLD_OBJECTIVES = (
    "maximum_f1",
    "maximum_f2",
    "fpr_at_most_0.005",
    "recall_at_least_0.70",
)


def require(condition, message):

    if not condition:
        raise AssertionError(message)


def read_json(path):

    with path.open("r", encoding="utf-8") as file:

        return json.load(file)


def write_json(path, payload):

    temporary = path.with_suffix(".tmp")

    with temporary.open(
        "w", encoding="utf-8"
    ) as file:

        json.dump(
            payload,
            file,
            indent=4,
            allow_nan=False,
        )

    temporary.replace(path)


def load_inputs():

    predictions, dataset_hash = load_predictions()

    report = read_json(
        OPTIMIZATION_REPORT_PATH
    )

    candidates = read_json(
        CANDIDATE_PATH
    )

    require(
        report["optimization_status"] == "passed",
        "Threshold optimization must pass first",
    )

    require(
        report["normalized_dataset_fingerprint"]
        == dataset_hash,
        "Optimization dataset mismatch",
    )

    require(
        candidates["dataset_fingerprint"]
        == dataset_hash,
        "Candidate dataset mismatch",
    )

    require(
        candidates["checkpoint_fingerprint"]
        == predictions["checkpoint_fingerprint"].item(),
        "Candidate checkpoint mismatch",
    )

    require(
        calculate_sha256(BASELINE_PATH)
        == report["baseline_artifact"]["sha256"],
        "Baseline artifact fingerprint mismatch",
    )

    require(
        candidates["partition"] == "validation",
        "Only validation candidates permitted",
    )

    with np.load(
        BASELINE_PATH,
        allow_pickle=False,
    ) as archive:

        baseline = {
            name: archive[name]
            for name in archive.files
        }

    require(
        baseline["partition"].item() == "validation",
        "Only validation baseline permitted",
    )

    require(
        baseline["dataset_fingerprint"].item()
        == dataset_hash,
        "Baseline dataset mismatch",
    )

    for name in (
        "targets",
        "row_indices",
        "session_ids",
        "window_starts",
        "window_ends",
        "prediction_targets",
    ):

        require(
            np.array_equal(
                predictions[name],
                baseline[name],
            ),
            f"Baseline alignment mismatch: {name}",
        )

    require(
        baseline["projected_margins"].shape
        == predictions["scores"].shape,
        "Baseline dimensions mismatch",
    )

    require(
        np.isfinite(
            baseline["projected_margins"]
        ).all(),
        "Invalid baseline margins",
    )

    return (
        predictions,
        baseline,
        candidates["candidates"],
        dataset_hash,
    )


def load_manifest(session_ids):

    requested = set(session_ids.tolist())

    sessions = {}

    with MANIFEST_PATH.open(
        "r",
        encoding="utf-8",
        newline="",
    ) as file:

        for row in csv.DictReader(file):

            session_id = row["session_id"]

            if session_id not in requested:
                continue

            sessions[session_id] = {
                "duration_seconds": int(
                    row["duration_seconds"]
                ),
                "fault_type": row["fault_type"],
                "driving_profile": row[
                    "driving_profile"
                ],
            }

    require(
        set(sessions) == requested,
        "Validation manifest coverage mismatch",
    )

    return sessions


def infer_event_time(times, labels):

    """
    Recover the persistent event onset from the
    existing prediction labels.

    Positive labels indicate an event within
    the prediction horizon.

    Excluded labels indicate an event has
    already occurred.

    Because observation windows use a five-second
    stride, the onset may be an interval rather
    than an exact timestamp.
    """

    positive = times[labels == 1]

    negative = times[labels == 0]

    excluded = times[labels == -1]

    if positive.size == 0 and excluded.size == 0:

        return None

    lower_bounds = []
    upper_bounds = []

    if positive.size:

        lower_bounds.append(
            int(positive.max()) + 1
        )

        upper_bounds.append(
            int(positive.min())
            + PREDICTION_HORIZON_SECONDS
        )

    if negative.size:

        lower_bounds.append(
            int(negative.max())
            + PREDICTION_HORIZON_SECONDS
            + 1
        )

    if excluded.size:

        upper_bounds.append(
            int(excluded.min())
        )

    if not lower_bounds or not upper_bounds:

        return None

    lower = max(lower_bounds)
    upper = min(upper_bounds)

    require(
        lower <= upper,
        "Inconsistent event onset interval",
    )

    return {
        "earliest": lower,
        "latest": upper,
    }


def prepare_sessions(predictions, manifest):

    prepared = []

    session_ids = predictions["session_ids"]

    for session_id in sorted(manifest):

        rows = np.flatnonzero(
            session_ids == session_id
        )

        order = np.argsort(
            predictions["window_ends"][rows]
        )

        rows = rows[order]

        times = predictions["window_ends"][rows]

        require(
            np.all(np.diff(times) > 0),
            "Session timestamps must increase",
        )

        labels = predictions["targets"][rows]

        events = [
            infer_event_time(
                times,
                labels[:, index],
            )
            for index in range(
                len(PREDICTION_TARGETS)
            )
        ]

        prepared.append({
            "session_id": session_id,
            "rows": rows,
            "times": times,
            "labels": labels,
            "events": events,
            **manifest[session_id],
        })

    return prepared


def extract_warning_episodes(
    times,
    decisions,
    persistence,
):

    """
    An episode activates after N consecutive
    positive predictions.

    A negative prediction or missing observation
    resets persistence and closes the episode.
    """

    episodes = []

    streak = 0
    active = False
    previous_time = None

    for timestamp, positive in zip(
        times,
        decisions,
    ):

        timestamp = int(timestamp)

        gap = (
            previous_time is not None
            and timestamp - previous_time
            != WINDOW_STRIDE_SECONDS
        )

        if gap:

            streak = 0
            active = False

        if positive:

            streak += 1

            if (
                streak >= persistence
                and not active
            ):

                episodes.append({
                    "activation_second": timestamp,
                    "last_positive_second": timestamp,
                })

                active = True

            elif active:

                episodes[-1][
                    "last_positive_second"
                ] = timestamp

        else:

            streak = 0
            active = False

        previous_time = timestamp

    return episodes


def evaluate_configuration(
    sessions,
    decisions,
    target_index,
    persistence,
):

    eligible_events = 0
    detected_events = 0
    missed_events = 0

    unobservable_events = 0

    false_episodes = 0
    true_episodes = 0
    repeated_true_episodes = 0

    warning_episodes = 0

    monitored_seconds = 0.0

    lead_lower = []
    lead_upper = []

    sessions_with_false_warning = set()

    for session in sessions:

        rows = session["rows"]

        times = session["times"]

        labels = session["labels"][:, target_index]

        event = session["events"][target_index]

        valid = labels != -1

        # Excluded windows cannot contribute to
        # predictive warning evaluation.
        session_decisions = (
            decisions[rows] & valid
        )

        episodes = extract_warning_episodes(
            times,
            session_decisions,
            persistence,
        )

        warning_episodes += len(episodes)

        # Exposure represented by valid prediction
        # windows, not full vehicle operating time.
        monitored_seconds += (
            int(valid.sum())
            * WINDOW_STRIDE_SECONDS
        )

        observable_event = bool(
            np.any(labels == 1)
        )

        if observable_event:

            require(
                event is not None,
                "Observable event onset unavailable",
            )

            eligible_events += 1

        elif np.any(labels == -1):

            unobservable_events += 1

        label_by_time = {
            int(timestamp): int(label)
            for timestamp, label in zip(
                times,
                labels,
            )
        }

        detected = False

        for episode in episodes:

            activation = episode[
                "activation_second"
            ]

            activation_label = label_by_time[
                activation
            ]

            if activation_label == 1:

                true_episodes += 1

                if not detected:

                    detected = True

                    lead_lower.append(
                        event["earliest"] - activation
                    )

                    lead_upper.append(
                        event["latest"] - activation
                    )

                else:

                    repeated_true_episodes += 1

            elif activation_label == 0:

                false_episodes += 1

                sessions_with_false_warning.add(
                    session["session_id"]
                )

            else:

                raise AssertionError(
                    "Warning activated on excluded window"
                )

        if observable_event:

            if detected:

                detected_events += 1

            else:

                missed_events += 1

    hours = monitored_seconds / 3600.0

    precision = (
        true_episodes / warning_episodes
        if warning_episodes
        else 0.0
    )

    recall = (
        detected_events / eligible_events
        if eligible_events
        else 0.0
    )

    return {
        "persistence_windows": persistence,
        "confirmation_delay_seconds": (
            (persistence - 1)
            * WINDOW_STRIDE_SECONDS
        ),
        "eligible_fault_events": eligible_events,
        "detected_fault_events": detected_events,
        "missed_fault_events": missed_events,
        "unobservable_events": unobservable_events,
        "warning_episodes": warning_episodes,
        "true_warning_episodes": true_episodes,
        "false_warning_episodes": false_episodes,
        "repeated_true_episodes": (
            repeated_true_episodes
        ),
        "event_recall": recall,
        "warning_precision": precision,
        "monitored_hours": hours,
        "false_alarms_per_monitored_hour": (
            false_episodes / hours
            if hours > 0
            else None
        ),
        "sessions_with_false_warning": len(
            sessions_with_false_warning
        ),
        "median_lead_time_lower_seconds": (
            float(np.median(lead_lower))
            if lead_lower
            else None
        ),
        "median_lead_time_upper_seconds": (
            float(np.median(lead_upper))
            if lead_upper
            else None
        ),
        "minimum_lead_time_lower_seconds": (
            int(min(lead_lower))
            if lead_lower
            else None
        ),
    }


def run_unit_tests():

    times = np.array([
        29, 34, 39, 44, 49, 54, 59,
    ])

    decisions = np.array([
        False, True, True, True,
        False, True, True,
    ])

    episodes = extract_warning_episodes(
        times,
        decisions,
        2,
    )

    require(
        len(episodes) == 2
        and episodes[0]["activation_second"] == 39
        and episodes[1]["activation_second"] == 59,
        "Warning persistence test failed",
    )

    gap = extract_warning_episodes(
        np.array([29, 34, 44]),
        np.array([True, True, True]),
        3,
    )

    require(
        len(gap) == 0,
        "Missing observation reset test failed",
    )

    event = infer_event_time(
        np.array([29, 34, 39, 94, 99]),
        np.array([0, 1, 1, 1, -1]),
    )

    require(
        event == {
            "earliest": 95,
            "latest": 94 + 0,
        } if False else event == {
            "earliest": 95,
            "latest": 94,
        },
        "Event interval test failed",
    )


def verify_unit_tests():

    times = np.array([
        29, 34, 39, 44, 49, 54, 59,
    ])

    decisions = np.array([
        False, True, True, True,
        False, True, True,
    ])

    episodes = extract_warning_episodes(
        times, decisions, 2
    )

    require(
        len(episodes) == 2
        and episodes[0]["activation_second"] == 39
        and episodes[1]["activation_second"] == 59,
        "Persistence test failed",
    )

    require(
        not extract_warning_episodes(
            np.array([29, 34, 44]),
            np.array([True, True, True]),
            3,
        ),
        "Gap reset test failed",
    )

    event = infer_event_time(
        np.array([29, 34, 39, 89, 94]),
        np.array([0, 1, 1, 1, -1]),
    )

    require(
        event == {
            "earliest": 90,
            "latest": 94,
        },
        "Event interval test failed",
    )

    print("[PASS] Event evaluation unit tests")


def build_configurations(
    scores,
    margins,
    candidates,
):

    configurations = []

    configurations.append({
        "method": "linear_projection",
        "objective": None,
        "threshold": None,
        "decisions": margins >= 0,
    })

    for objective in THRESHOLD_OBJECTIVES:

        if objective not in candidates:
            continue

        threshold = candidates[objective]

        ai = scores >= threshold

        linear = margins >= 0

        for method, decisions in (
            ("neural_network", ai),
            ("hybrid_or", ai | linear),
            ("hybrid_and", ai & linear),
        ):

            configurations.append({
                "method": method,
                "objective": objective,
                "threshold": threshold,
                "decisions": decisions,
            })

    return configurations


def pareto_frontier(results):

    frontier = []

    for candidate in results:

        dominated = False

        for other in results:

            better_recall = (
                other["event_recall"]
                >= candidate["event_recall"]
            )

            fewer_alarms = (
                other["false_warning_episodes"]
                <= candidate["false_warning_episodes"]
            )

            strictly_better = (
                other["event_recall"]
                > candidate["event_recall"]
                or other["false_warning_episodes"]
                < candidate["false_warning_episodes"]
            )

            if (
                better_recall
                and fewer_alarms
                and strictly_better
            ):

                dominated = True
                break

        if not dominated:

            frontier.append(candidate)

    return sorted(
        frontier,
        key=lambda row: (
            -row["event_recall"],
            row["false_warning_episodes"],
            row["persistence_windows"],
        ),
    )


def print_results(results):

    print(
        f"{'Method':<19}"
        f"{'Objective':<23}"
        f"{'N':>3}"
        f"{'Detected':>11}"
        f"{'Recall':>9}"
        f"{'False':>8}"
        f"{'FA/hour':>10}"
        f"{'Lead(s)':>12}"
    )

    print("-" * 95)

    for row in results:

        lower = row[
            "median_lead_time_lower_seconds"
        ]

        upper = row[
            "median_lead_time_upper_seconds"
        ]

        lead = (
            f"{lower:.0f}-{upper:.0f}"
            if lower is not None
            else "N/A"
        )

        detected = (
            f"{row['detected_fault_events']}/"
            f"{row['eligible_fault_events']}"
        )

        objective = row["objective"] or "-"

        rate = row[
            "false_alarms_per_monitored_hour"
        ]

        print(
            f"{row['method']:<19}"
            f"{objective:<23}"
            f"{row['persistence_windows']:>3}"
            f"{detected:>11}"
            f"{row['event_recall']:>9.2%}"
            f"{row['false_warning_episodes']:>8}"
            f"{rate:>10.3f}"
            f"{lead:>12}"
        )


def main():

    started = time.perf_counter()

    print("=" * 95)
    print("DRIVESENSE EVENT-LEVEL EVALUATION")
    print("=" * 95)

    verify_unit_tests()

    (
        predictions,
        baseline,
        candidates,
        dataset_hash,
    ) = load_inputs()

    manifest = load_manifest(
        predictions["session_ids"]
    )

    sessions = prepare_sessions(
        predictions,
        manifest,
    )

    print(
        f"Validation sessions: {len(sessions)}"
    )

    print(
        f"Validation windows: "
        f"{len(predictions['scores']):,}"
    )

    print(
        "Persistence options: "
        "1, 2, 3, 4 consecutive windows"
    )

    analysis = {}

    total_configurations = 0

    for index, target in enumerate(
        PREDICTION_TARGETS
    ):

        configurations = build_configurations(
            predictions["scores"][:, index],
            baseline["projected_margins"][:, index],
            candidates[target],
        )

        results = []

        for configuration in configurations:

            for persistence in PERSISTENCE_OPTIONS:

                result = evaluate_configuration(
                    sessions,
                    configuration["decisions"],
                    index,
                    persistence,
                )

                result.update({
                    "method": configuration["method"],
                    "objective": configuration[
                        "objective"
                    ],
                    "threshold": configuration[
                        "threshold"
                    ],
                })

                results.append(result)

        frontier = pareto_frontier(results)

        total_configurations += len(results)

        analysis[target] = {
            "configurations_evaluated": len(results),
            "all_results": results,
            "pareto_frontier": frontier,
        }

        print()
        print("=" * 95)
        print(target.upper())
        print("=" * 95)

        print("LINEAR PROJECTION RESULTS")

        print_results([
            row for row in results
            if row["method"] == "linear_projection"
        ])

        print()
        print("BEST RECALL / FALSE ALARM TRADE-OFFS")

        print_results(frontier)

    elapsed = time.perf_counter() - started

    report = {
        "validation_stage": "19.7.4",
        "event_evaluation_status": "passed",
        "event_evaluation_version": (
            EVENT_EVALUATION_VERSION
        ),
        "evaluation_partition": "validation",
        "normalized_dataset_fingerprint": dataset_hash,
        "checkpoint_fingerprint": predictions[
            "checkpoint_fingerprint"
        ].item(),
        "validation_sessions": len(sessions),
        "validation_windows": len(
            predictions["scores"]
        ),
        "configurations_evaluated": (
            total_configurations
        ),
        "persistence_options": list(
            PERSISTENCE_OPTIONS
        ),
        "prediction_stride_seconds": (
            WINDOW_STRIDE_SECONDS
        ),
        "target_analysis": analysis,
        "operational_configuration_frozen": False,
        "test_model_evaluation_performed": False,
        "model_retrained": False,
        "ready_for_configuration_freeze": True,
        "execution_time_seconds": round(elapsed, 3),
        "limitations": [
            "Synthetic validation sessions only",
            "Event onset inferred from label intervals",
            "Lead times are interval estimates",
            "Only observable fault events enter recall",
            "False alarm exposure uses valid prediction windows",
            "Exposure is not total driving time",
            "Warnings classified at activation time",
            "A premature warning remaining active into the prediction horizon receives no detection credit",
            "Excluded labels suppress warnings during retrospective evaluation",
            "Deployment cannot use ground-truth exclusion labels",
            "No cooldown or warning hysteresis evaluated",
            "Pareto frontier considers recall and false alarm counts",
            "No real vehicle safety or reliability established",
        ],
    }

    write_json(
        REPORT_PATH,
        report,
    )

    print()
    print("=" * 95)
    print("EVENT EVALUATION SUMMARY")
    print("=" * 95)

    print(
        f"Configurations evaluated: "
        f"{total_configurations:,}"
    )

    print(
        f"Execution time: {elapsed:.2f}s"
    )

    print(f"Report: {REPORT_PATH}")

    print()
    print("Model retrained: NO")
    print("Test predictions evaluated: NO")
    print("Operational configuration frozen: NO")

    print()
    print("STAGE 19.7.4 COMPLETE")
    print("READY FOR CONFIGURATION FREEZE")


if __name__ == "__main__":
    main()
