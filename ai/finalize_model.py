
"""
DriveSense V1
Stages 19.7.5 and 19.7.6

Experimental configuration freeze and independent
synthetic test partition evaluation.

No model retraining or checkpoint modifications.
"""

import json
import time

import numpy as np
import torch

from ai.config import (
    REPORT_DIR,
    PREDICTION_TARGETS,
    PREDICTION_HORIZON_SECONDS,
    WINDOW_STRIDE_SECONDS,
    COOLANT_WARNING_F,
    LOW_CHARGING_VOLTAGE,
    HIGH_CHARGING_VOLTAGE,
)

from ai.temporal_features import FEATURE_NAMES

from ai.normalize_features import NORMALIZED_PATH

from ai.data_loader import (
    DriveSenseDataset,
    create_data_loader,
    load_normalized_arrays,
)

from ai.checkpoint import (
    BEST_CHECKPOINT_PATH,
    load_checkpoint,
    restore_model,
)

from ai.optimize_thresholds import (
    CANDIDATE_PATH,
)

from ai.evaluate_events import (
    REPORT_PATH as EVENT_REPORT_PATH,
    load_inputs,
    load_manifest,
    prepare_sessions,
    extract_warning_episodes,
)

from ai.validate_dataset import calculate_sha256


FINALIZATION_VERSION = "1.0.0"

CONFIG_PATH = (
    REPORT_DIR / "frozen_prediction_configuration.json"
)

REPORT_PATH = (
    REPORT_DIR / "independent_test_evaluation.json"
)

TEST_PREDICTION_PATH = (
    REPORT_DIR / "test_predictions.npz"
)

SELECTED_OBJECTIVES = (
    "recall_at_least_0.70",
    "maximum_f2",
    "maximum_f1",
)

SELECTED_PERSISTENCE = (3, 1, 1)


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


def build_physical_margins(features):

    indices = {
        name: index
        for index, name in enumerate(FEATURE_NAMES)
    }

    def get(name):

        return features[:, indices[name]]

    coolant = get("coolant_temp_f__latest")
    coolant_slope = get("coolant_temp_f__slope")
    coolant_age = get("coolant_temp_f__reading_age")

    voltage = get("adapter_voltage__latest")
    voltage_slope = get("adapter_voltage__slope")
    voltage_age = get("adapter_voltage__reading_age")

    horizon = PREDICTION_HORIZON_SECONDS

    projected_coolant = (
        coolant
        + coolant_slope * (horizon + coolant_age)
    )

    projected_voltage = (
        voltage
        + voltage_slope * (horizon + voltage_age)
    )

    current = np.column_stack((
        coolant - COOLANT_WARNING_F,
        LOW_CHARGING_VOLTAGE - voltage,
        voltage - HIGH_CHARGING_VOLTAGE,
    ))

    projected = np.column_stack((
        np.maximum(
            coolant, projected_coolant
        ) - COOLANT_WARNING_F,

        LOW_CHARGING_VOLTAGE - np.minimum(
            voltage, projected_voltage
        ),

        np.maximum(
            voltage, projected_voltage
        ) - HIGH_CHARGING_VOLTAGE,
    ))

    require(
        np.isfinite(current).all()
        and np.isfinite(projected).all(),
        "Invalid physical margins",
    )

    return current, projected


def recover_physical_features(rows):

    with np.load(
        NORMALIZED_PATH,
        allow_pickle=False,
    ) as archive:

        normalized = archive["X"][rows].astype(
            np.float64
        )

        means = archive["normalization_means"]
        scales = archive["normalization_scales"]

        return normalized * scales + means


def evaluate_events(
    sessions,
    decisions,
    target_index,
    persistence,
):

    eligible = 0
    detected = 0
    false_episodes = 0
    true_episodes = 0
    post_event_episodes = 0
    repeated_true_episodes = 0
    unobservable = 0
    monitored_seconds = 0

    lead_lower = []
    lead_upper = []

    for session in sessions:

        rows = session["rows"]
        times = session["times"]

        labels = session["labels"][:, target_index]

        event = session["events"][target_index]

        # Decisions are generated independently of labels.
        # Labels are used only for retrospective scoring.

        episodes = extract_warning_episodes(
            times,
            decisions[rows],
            persistence,
        )

        monitored_seconds += (
            len(times) * WINDOW_STRIDE_SECONDS
        )

        observable = bool(
            np.any(labels == 1)
        )

        if observable:

            eligible += 1

            require(
                event is not None,
                "Missing observable event interval",
            )

        elif np.any(labels == -1):

            unobservable += 1

        label_by_time = {
            int(timestamp): int(label)
            for timestamp, label in zip(
                times, labels
            )
        }

        event_detected = False

        for episode in episodes:

            activation = episode[
                "activation_second"
            ]

            label = label_by_time[activation]

            if label == -1:

                post_event_episodes += 1
                continue

            if label == 0:

                false_episodes += 1
                continue

            true_episodes += 1

            if event_detected:

                repeated_true_episodes += 1
                continue

            event_detected = True

            lead_lower.append(
                event["earliest"] - activation
            )

            lead_upper.append(
                event["latest"] - activation
            )

        if observable and event_detected:

            detected += 1

    hours = monitored_seconds / 3600.0

    predictive_episodes = (
        true_episodes + false_episodes
    )

    return {
        "eligible_events": eligible,
        "detected_events": detected,
        "missed_events": eligible - detected,
        "unobservable_events": unobservable,
        "event_recall": (
            detected / eligible
            if eligible else 0.0
        ),
        "true_warning_episodes": true_episodes,
        "false_warning_episodes": false_episodes,
        "post_event_warning_episodes": (
            post_event_episodes
        ),
        "repeated_true_warning_episodes": (
            repeated_true_episodes
        ),
        "warning_precision": (
            true_episodes / predictive_episodes
            if predictive_episodes else 0.0
        ),
        "monitored_hours": hours,
        "false_alarms_per_monitored_hour": (
            false_episodes / hours
            if hours else None
        ),
        "median_lead_lower_seconds": (
            float(np.median(lead_lower))
            if lead_lower else None
        ),
        "median_lead_upper_seconds": (
            float(np.median(lead_upper))
            if lead_upper else None
        ),
    }


def evaluate_partition(
    predictions,
    current,
    projected,
    configuration,
):

    manifest = load_manifest(
        predictions["session_ids"]
    )

    sessions = prepare_sessions(
        predictions,
        manifest,
    )

    results = {}

    for index, target in enumerate(
        PREDICTION_TARGETS
    ):

        settings = configuration["targets"][target]

        threshold = settings["ai_threshold"]

        persistence = settings[
            "persistence_windows"
        ]

        # Suppression uses observed sensor values,
        # never future ground-truth labels.
        predictive_eligible = current[:, index] < 0

        ai = (
            predictions["scores"][:, index]
            >= threshold
        ) & predictive_eligible

        linear = (
            projected[:, index] >= 0
        ) & predictive_eligible

        methods = {
            "linear_projection": linear,
            "neural_network": ai,
            "hybrid_and": ai & linear,
        }

        results[target] = {}

        for method, decisions in methods.items():

            results[target][method] = (
                evaluate_events(
                    sessions,
                    decisions,
                    index,
                    persistence,
                )
            )

    return results


def print_results(results, partition):

    print()
    print("=" * 100)
    print(f"{partition.upper()} EVENT RESULTS")
    print("=" * 100)

    for target, methods in results.items():

        print()
        print(target.upper())

        print(
            f"{'Method':<21}"
            f"{'Detected':>12}"
            f"{'Recall':>10}"
            f"{'False':>8}"
            f"{'Post-fault':>12}"
            f"{'FA/hour':>10}"
            f"{'Lead(s)':>12}"
        )

        print("-" * 85)

        for method, row in methods.items():

            detected = (
                f"{row['detected_events']}/"
                f"{row['eligible_events']}"
            )

            lower = row[
                "median_lead_lower_seconds"
            ]

            upper = row[
                "median_lead_upper_seconds"
            ]

            lead = (
                f"{lower:.0f}-{upper:.0f}"
                if lower is not None
                else "N/A"
            )

            print(
                f"{method:<21}"
                f"{detected:>12}"
                f"{row['event_recall']:>10.2%}"
                f"{row['false_warning_episodes']:>8}"
                f"{row['post_event_warning_episodes']:>12}"
                f"{row['false_alarms_per_monitored_hour']:>10.3f}"
                f"{lead:>12}"
            )


def summarize(results):

    summary = {}

    for method in (
        "linear_projection",
        "neural_network",
        "hybrid_and",
    ):

        rows = [
            results[target][method]
            for target in PREDICTION_TARGETS
        ]

        eligible = sum(
            row["eligible_events"]
            for row in rows
        )

        detected = sum(
            row["detected_events"]
            for row in rows
        )

        summary[method] = {
            "eligible_events": eligible,
            "detected_events": detected,
            "missed_events": eligible - detected,
            "event_recall": (
                detected / eligible
                if eligible else 0.0
            ),
            "false_warning_episodes": sum(
                row["false_warning_episodes"]
                for row in rows
            ),
            "post_event_warning_episodes": sum(
                row["post_event_warning_episodes"]
                for row in rows
            ),
        }

    return summary


@torch.inference_mode()
def collect_test_predictions(
    model,
    dataset,
):

    require(
        dataset.partition == "test",
        "Expected independent test partition",
    )

    loader = create_data_loader(dataset)

    scores = []
    targets = []
    indices = []

    model.eval()

    for features, labels, rows in loader:

        batch_scores = torch.sigmoid(
            model(features)
        )

        require(
            torch.isfinite(batch_scores).all().item(),
            "Non-finite test predictions",
        )

        scores.append(
            batch_scores.cpu().numpy()
        )

        targets.append(
            labels.cpu().numpy()
        )

        indices.append(
            rows.cpu().numpy()
        )

    scores = np.concatenate(scores)
    targets = np.concatenate(targets)
    indices = np.concatenate(indices)

    require(
        np.array_equal(
            indices,
            dataset.row_indices.numpy(),
        ),
        "Test row alignment failed",
    )

    require(
        np.array_equal(
            targets,
            dataset.targets.numpy(),
        ),
        "Test target alignment failed",
    )

    return {
        "scores": scores,
        "targets": targets,
        "row_indices": indices,
        "session_ids": dataset.session_ids,
        "window_starts": dataset.window_starts,
        "window_ends": dataset.window_ends,
    }


def run_unit_tests():

    # A post-event warning must remain visible in
    # evaluation rather than being silently suppressed.

    session = {
        "rows": np.arange(4),
        "times": np.array([29, 34, 39, 44]),
        "labels": np.array([
            [0, 0, 0],
            [1, 0, 0],
            [-1, 0, 0],
            [-1, 0, 0],
        ]),
        "events": [
            {"earliest": 39, "latest": 39},
            None,
            None,
        ],
    }

    result = evaluate_events(
        [session],
        np.array([False, True, False, True]),
        0,
        1,
    )

    require(
        result["detected_events"] == 1,
        "Event detection test failed",
    )

    require(
        result["post_event_warning_episodes"] == 1,
        "Post-event accounting test failed",
    )

    require(
        result["median_lead_lower_seconds"] == 5,
        "Lead time test failed",
    )

    print("[PASS] Independent event scoring tests")


def main():

    started = time.perf_counter()

    print("=" * 100)
    print("DRIVESENSE CONFIGURATION FREEZE")
    print("=" * 100)

    require(
        not CONFIG_PATH.exists()
        and not REPORT_PATH.exists()
        and not TEST_PREDICTION_PATH.exists(),
        "Freeze or test artifacts already exist. "
        "Do not overwrite an independent evaluation.",
    )

    run_unit_tests()

    (
        validation_predictions,
        validation_baseline,
        candidates,
        dataset_hash,
    ) = load_inputs()

    event_report = read_json(EVENT_REPORT_PATH)

    require(
        event_report["event_evaluation_status"]
        == "passed",
        "Event evaluation must pass first",
    )

    require(
        event_report["normalized_dataset_fingerprint"]
        == dataset_hash,
        "Event evaluation dataset mismatch",
    )

    checkpoint_hash = calculate_sha256(
        BEST_CHECKPOINT_PATH
    )

    require(
        event_report["checkpoint_fingerprint"]
        == checkpoint_hash,
        "Event evaluation checkpoint mismatch",
    )

    configuration = {
        "finalization_version": FINALIZATION_VERSION,
        "configuration_status": "frozen_experimental",
        "dataset_fingerprint": dataset_hash,
        "checkpoint_fingerprint": checkpoint_hash,
        "prediction_horizon_seconds": (
            PREDICTION_HORIZON_SECONDS
        ),
        "prediction_stride_seconds": (
            WINDOW_STRIDE_SECONDS
        ),
        "current_fault_suppression": (
            "observed_sensor_threshold"
        ),
        "diagnostic_rules_independent": True,
        "real_vehicle_approved": False,
        "targets": {},
    }

    for index, target in enumerate(
        PREDICTION_TARGETS
    ):

        objective = SELECTED_OBJECTIVES[index]

        configuration["targets"][target] = {
            "method": "hybrid_and",
            "selection_objective": objective,
            "ai_threshold": float(
                candidates[target][objective]
            ),
            "persistence_windows": (
                SELECTED_PERSISTENCE[index]
            ),
            "physical_margin_threshold": 0.0,
        }

    validation_features = recover_physical_features(
        validation_predictions["row_indices"]
    )

    current, projected = build_physical_margins(
        validation_features
    )

    del validation_features

    require(
        np.allclose(
            projected,
            validation_baseline["projected_margins"],
            rtol=1e-10,
            atol=1e-10,
        ),
        "Validation baseline reproduction failed",
    )

    validation_results = evaluate_partition(
        validation_predictions,
        current,
        projected,
        configuration,
    )

    print_results(
        validation_results,
        "corrected validation",
    )

    configuration["validation_summary"] = (
        summarize(validation_results)
    )

    # Freeze before generating any test predictions.
    write_json(CONFIG_PATH, configuration)

    configuration_hash = calculate_sha256(
        CONFIG_PATH
    )

    print()
    print("[PASS] Experimental configuration frozen")

    for target, settings in (
        configuration["targets"].items()
    ):

        print(
            f"{target}: "
            f"threshold={settings['ai_threshold']:.9f}, "
            f"persistence={settings['persistence_windows']}"
        )

    print()
    print("=" * 100)
    print("INDEPENDENT TEST EVALUATION")
    print("=" * 100)

    checkpoint = load_checkpoint(
        BEST_CHECKPOINT_PATH,
        dataset_hash,
    )

    model, _ = restore_model(
        checkpoint,
        device="cpu",
        restore_optimizer=False,
    )

    data = load_normalized_arrays()

    test_dataset = DriveSenseDataset(
        data,
        "test",
    )

    del data

    require(
        len(test_dataset) == 38781,
        "Unexpected test window count",
    )

    test_sessions = set(
        test_dataset.session_ids.tolist()
    )

    validation_sessions = set(
        validation_predictions["session_ids"].tolist()
    )

    require(
        len(test_sessions) == 300,
        "Unexpected test session count",
    )

    require(
        test_sessions.isdisjoint(
            validation_sessions
        ),
        "Validation/test session overlap",
    )

    predictions = collect_test_predictions(
        model,
        test_dataset,
    )

    test_features = recover_physical_features(
        predictions["row_indices"]
    )

    current, projected = build_physical_margins(
        test_features
    )

    del test_features

    test_results = evaluate_partition(
        predictions,
        current,
        projected,
        configuration,
    )

    print_results(
        test_results,
        "independent test",
    )

    test_summary = summarize(test_results)

    temporary_predictions = (
        TEST_PREDICTION_PATH.with_suffix(".tmp.npz")
    )

    np.savez_compressed(
        temporary_predictions,
        **predictions,
        current_margins=current,
        projected_margins=projected,
        partition=np.asarray("test"),
        configuration_fingerprint=np.asarray(
            configuration_hash
        ),
        checkpoint_fingerprint=np.asarray(
            checkpoint_hash
        ),
        dataset_fingerprint=np.asarray(
            dataset_hash
        ),
    )

    temporary_predictions.replace(
        TEST_PREDICTION_PATH
    )

    require(
        calculate_sha256(CONFIG_PATH)
        == configuration_hash,
        "Frozen configuration modified",
    )

    require(
        calculate_sha256(BEST_CHECKPOINT_PATH)
        == checkpoint_hash,
        "Model checkpoint modified",
    )

    require(
        calculate_sha256(NORMALIZED_PATH)
        == dataset_hash,
        "Normalized dataset modified",
    )

    elapsed = time.perf_counter() - started

    report = {
        "validation_stage": "19.7.5-19.7.6",
        "finalization_version": FINALIZATION_VERSION,
        "evaluation_status": "completed",
        "configuration_fingerprint": configuration_hash,
        "checkpoint_fingerprint": checkpoint_hash,
        "normalized_dataset_fingerprint": dataset_hash,
        "configuration_frozen_before_test": True,
        "configuration_modified_after_test": False,
        "validation_results": validation_results,
        "validation_summary": summarize(
            validation_results
        ),
        "test_results": test_results,
        "test_summary": test_summary,
        "test_sessions": len(test_sessions),
        "test_windows": len(test_dataset),
        "test_predictions_fingerprint": (
            calculate_sha256(TEST_PREDICTION_PATH)
        ),
        "ground_truth_used_for_warning_decisions": False,
        "model_retrained": False,
        "test_model_evaluation_performed": True,
        "real_vehicle_validation_performed": False,
        "ready_for_experimental_integration": True,
        "execution_time_seconds": round(elapsed, 3),
        "limitations": [
            "Synthetic dataset only",
            "Test partition now consumed for evaluation",
            "Lead times inferred from label intervals",
            "Events without positive windows excluded from recall",
            "Events entirely outside retained windows may be absent",
            "Exposure measured in retained prediction windows",
            "Warning episodes scored at activation",
            "Premature warnings receive no later detection credit",
            "Post-event activations reported separately",
            "Current-fault suppression uses latest observed values",
            "No real vehicle reliability established",
            "No automotive safety certification",
        ],
    }

    write_json(REPORT_PATH, report)

    print()
    print("=" * 100)
    print("FINAL INDEPENDENT TEST SUMMARY")
    print("=" * 100)

    for method, row in test_summary.items():

        print()
        print(method.upper())

        print(
            f"Detected events: "
            f"{row['detected_events']}/"
            f"{row['eligible_events']}"
        )

        print(
            f"Event recall: "
            f"{row['event_recall']:.2%}"
        )

        print(
            f"False warning episodes: "
            f"{row['false_warning_episodes']}"
        )

        print(
            f"Post-event warning episodes: "
            f"{row['post_event_warning_episodes']}"
        )

    print()
    print(f"Test sessions: {len(test_sessions)}")
    print(f"Test windows: {len(test_dataset):,}")
    print(f"Execution time: {elapsed:.2f}s")

    print(f"Configuration: {CONFIG_PATH}")
    print(f"Report: {REPORT_PATH}")

    print()
    print("Configuration frozen before testing: YES")
    print("Ground-truth warning suppression: NO")
    print("Model retrained: NO")
    print("Independent test evaluated: YES")
    print("Real vehicle validated: NO")

    print()
    print("STAGE 19.7 EVALUATION COMPLETE")
    print("READY FOR EXPERIMENTAL INTEGRATION")


if __name__ == "__main__":
    main()
