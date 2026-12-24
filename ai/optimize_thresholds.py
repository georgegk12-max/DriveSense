
"""
DriveSense V1
Stages 19.7.2 and 19.7.3

Threshold optimization and conventional baseline comparison.

Validation partition only.
"""

import json
import time

import numpy as np

from sklearn.metrics import (
    precision_recall_curve,
    average_precision_score,
    roc_auc_score,
)

from ai.config import (
    REPORT_DIR,
    PREDICTION_TARGETS,
    PREDICTION_HORIZON_SECONDS,
    COOLANT_WARNING_F,
    LOW_CHARGING_VOLTAGE,
    HIGH_CHARGING_VOLTAGE,
)

from ai.temporal_features import FEATURE_NAMES
from ai.normalize_features import NORMALIZED_PATH

from ai.evaluate_model import (
    REPORT_PATH as ANALYSIS_REPORT_PATH,
    PREDICTION_PATH,
    classification_metrics,
    verify_evaluation_inputs,
)

from ai.validate_dataset import calculate_sha256


OPTIMIZATION_VERSION = "1.0.0"

REPORT_PATH = (
    REPORT_DIR / "threshold_optimization.json"
)

CANDIDATE_PATH = (
    REPORT_DIR / "threshold_candidates.json"
)

BASELINE_PATH = (
    REPORT_DIR / "validation_baseline_predictions.npz"
)


def require(condition, message):

    if not condition:
        raise AssertionError(message)


def write_json(path, data):

    temporary = path.with_suffix(".tmp")

    with temporary.open("w", encoding="utf-8") as file:

        json.dump(
            data,
            file,
            indent=4,
            allow_nan=False,
        )

    temporary.replace(path)


def load_predictions():

    dataset_hash, training_report = (
        verify_evaluation_inputs()
    )

    with ANALYSIS_REPORT_PATH.open(
        "r", encoding="utf-8"
    ) as file:

        report = json.load(file)

    require(
        report["prediction_score_analysis"] == "passed",
        "Prediction score analysis must pass first",
    )

    require(
        calculate_sha256(PREDICTION_PATH)
        == report["prediction_artifact"]["sha256"],
        "Prediction artifact fingerprint mismatch",
    )

    with np.load(
        PREDICTION_PATH,
        allow_pickle=False,
    ) as archive:

        predictions = {
            name: archive[name]
            for name in archive.files
        }

    require(
        predictions["partition"].item() == "validation",
        "Only validation predictions are permitted",
    )

    require(
        predictions["dataset_fingerprint"].item()
        == dataset_hash,
        "Dataset fingerprint mismatch",
    )

    require(
        predictions["checkpoint_fingerprint"].item()
        == training_report["checkpoints"]["best"]["sha256"],
        "Checkpoint fingerprint mismatch",
    )

    require(
        predictions["prediction_targets"].tolist()
        == list(PREDICTION_TARGETS),
        "Prediction target ordering mismatch",
    )

    scores = predictions["scores"]
    targets = predictions["targets"]

    require(
        scores.shape == targets.shape == (37732, 3),
        "Unexpected prediction dimensions",
    )

    require(
        np.isfinite(scores).all()
        and np.all((scores >= 0) & (scores <= 1)),
        "Invalid prediction scores",
    )

    require(
        np.isin(targets, [-1, 0, 1]).all(),
        "Invalid target labels",
    )

    return predictions, dataset_hash


def threshold_candidates(targets, scores):

    valid = targets != -1

    labels = targets[valid]
    values = scores[valid]

    precision, recall, thresholds = (
        precision_recall_curve(labels, values)
    )

    # The final precision-recall point has no threshold.
    precision = precision[:-1]
    recall = recall[:-1]

    positives = int(np.sum(labels == 1))
    negatives = int(np.sum(labels == 0))

    tp = np.rint(
        recall * positives
    ).astype(np.int64)

    predicted_positive = np.divide(
        tp,
        precision,
        out=np.zeros_like(precision),
        where=precision > 0,
    )

    fp = np.rint(
        predicted_positive - tp
    ).astype(np.int64)

    # Recover exact counts for all thresholds, including
    # thresholds whose precision is zero.
    sorted_negative = np.sort(
        values[labels == 0]
    )

    fp = negatives - np.searchsorted(
        sorted_negative,
        thresholds,
        side="left",
    )

    fpr = fp / negatives

    f1 = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros_like(precision),
        where=(precision + recall) > 0,
    )

    f2 = np.divide(
        5 * precision * recall,
        4 * precision + recall,
        out=np.zeros_like(precision),
        where=(4 * precision + recall) > 0,
    )

    candidates = {}

    def select(name, objective, allowed):

        indices = np.flatnonzero(allowed)

        if indices.size == 0:

            candidates[name] = None
            return

        # Primary objective, then fewer false positives,
        # then higher threshold as deterministic tie-breaks.
        order = np.lexsort((
            -thresholds[indices],
            fp[indices],
            -objective[indices],
        ))

        index = indices[order[0]]

        threshold = float(thresholds[index])

        result = classification_metrics(
            targets,
            scores,
            threshold,
        )

        require(
            result["true_positive"] == int(tp[index])
            and result["false_positive"] == int(fp[index]),
            "Threshold count verification failed",
        )

        p = result["precision"]
        r = result["recall"]

        result["f2"] = (
            5 * p * r / (4 * p + r)
            if 4 * p + r > 0
            else 0.0
        )

        candidates[name] = result

    all_allowed = np.ones(
        thresholds.size,
        dtype=bool,
    )

    select("maximum_f1", f1, all_allowed)
    select("maximum_f2", f2, all_allowed)

    for minimum_precision in (0.50, 0.70, 0.90):

        select(
            f"precision_at_least_{minimum_precision:.2f}",
            recall,
            (precision >= minimum_precision)
            & (tp > 0),
        )

    for maximum_fpr in (0.001, 0.005, 0.01):

        select(
            f"fpr_at_most_{maximum_fpr:.3f}",
            recall,
            (fpr <= maximum_fpr)
            & (tp > 0),
        )

    for minimum_recall in (0.50, 0.70, 0.80):

        select(
            f"recall_at_least_{minimum_recall:.2f}",
            precision,
            recall >= minimum_recall,
        )

    return {
        "unique_thresholds_evaluated": int(
            thresholds.size
        ),
        "candidates": candidates,
    }


def build_conventional_baselines(predictions):

    with np.load(
        NORMALIZED_PATH,
        allow_pickle=False,
    ) as archive:

        rows = predictions["row_indices"]

        require(
            np.all(archive["partition_codes"][rows] == 1),
            "Baseline rows must belong to validation",
        )

        require(
            np.array_equal(
                archive["y"][rows],
                predictions["targets"],
            ),
            "Baseline target alignment mismatch",
        )

        require(
            np.array_equal(
                archive["session_ids"][rows],
                predictions["session_ids"],
            ),
            "Baseline session alignment mismatch",
        )

        features = archive["X"][rows].astype(
            np.float64
        )

        means = archive["normalization_means"]
        scales = archive["normalization_scales"]

        features = features * scales + means

    feature_indices = {
        name: index
        for index, name in enumerate(FEATURE_NAMES)
    }

    def get(name):

        return features[:, feature_indices[name]]

    coolant = get("coolant_temp_f__latest")

    coolant_slope = get("coolant_temp_f__slope")

    voltage = get("adapter_voltage__latest")

    voltage_slope = get("adapter_voltage__slope")

    coolant_age = get("coolant_temp_f__reading_age")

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

    # Positive margins indicate a threshold crossing.
    # These are physical margins, not probabilities.

    current_margin = np.column_stack((
        coolant - COOLANT_WARNING_F,
        LOW_CHARGING_VOLTAGE - voltage,
        voltage - HIGH_CHARGING_VOLTAGE,
    ))

    projected_margin = np.column_stack((
        np.maximum(
            coolant,
            projected_coolant,
        ) - COOLANT_WARNING_F,

        LOW_CHARGING_VOLTAGE - np.minimum(
            voltage,
            projected_voltage,
        ),

        np.maximum(
            voltage,
            projected_voltage,
        ) - HIGH_CHARGING_VOLTAGE,
    ))

    require(
        np.isfinite(current_margin).all()
        and np.isfinite(projected_margin).all(),
        "Non-finite baseline predictions",
    )

    return current_margin, projected_margin


def evaluate_baseline(targets, margins):

    valid = targets != -1

    labels = targets[valid]
    scores = margins[valid]

    # Convert the physical crossing decision to binary
    # scores for the shared classification metric function.
    decisions = (margins >= 0).astype(np.float64)

    result = classification_metrics(
        targets,
        decisions,
        0.5,
    )

    result["average_precision"] = float(
        average_precision_score(labels, scores)
    )

    result["roc_auc"] = float(
        roc_auc_score(labels, scores)
    )

    result["physical_margin_threshold"] = 0.0

    return result


def print_candidates(candidates):

    print(
        f"{'Objective':<29}"
        f"{'Threshold':>12}"
        f"{'Precision':>12}"
        f"{'Recall':>10}"
        f"{'F1':>10}"
        f"{'FP':>8}"
    )

    print("-" * 81)

    for name, result in candidates.items():

        if result is None:

            print(f"{name:<29} NOT ACHIEVABLE")
            continue

        print(
            f"{name:<29}"
            f"{result['threshold']:>12.6f}"
            f"{result['precision']:>12.2%}"
            f"{result['recall']:>10.2%}"
            f"{result['f1']:>10.2%}"
            f"{result['false_positive']:>8,}"
        )


def print_comparison(results):

    print(
        f"{'Method':<25}"
        f"{'Precision':>11}"
        f"{'Recall':>10}"
        f"{'F1':>10}"
        f"{'AP':>10}"
        f"{'AUC':>10}"
    )

    print("-" * 76)

    for name, result in results.items():

        print(
            f"{name:<25}"
            f"{result['precision']:>11.2%}"
            f"{result['recall']:>10.2%}"
            f"{result['f1']:>10.2%}"
            f"{result['average_precision']:>10.2%}"
            f"{result['roc_auc']:>10.2%}"
        )


def run_unit_tests():

    labels = np.array(
        [1, 1, 0, 0, -1],
        dtype=np.int8,
    )

    scores = np.array(
        [0.9, 0.8, 0.3, 0.1, 0.99],
        dtype=np.float32,
    )

    result = threshold_candidates(
        labels,
        scores,
    )

    best = result["candidates"]["maximum_f1"]

    require(
        best["precision"] == 1.0
        and best["recall"] == 1.0,
        "Perfect separation test failed",
    )

    tied = threshold_candidates(
        np.array([1, 0, 1, 0]),
        np.array([0.8, 0.8, 0.2, 0.2]),
    )

    require(
        tied["candidates"][
            "precision_at_least_0.90"
        ] is None,
        "Infeasible constraint test failed",
    )

    baseline = evaluate_baseline(
        labels,
        np.array([2, 1, -1, -2, 10]),
    )

    require(
        baseline["f1"] == 1.0,
        "Physical baseline test failed",
    )

    print("[PASS] Optimization and baseline unit tests")


def main():

    started = time.perf_counter()

    print("=" * 81)
    print("DRIVESENSE THRESHOLD OPTIMIZATION AND BASELINE COMPARISON")
    print("=" * 81)

    run_unit_tests()

    predictions, dataset_hash = load_predictions()

    targets = predictions["targets"]
    scores = predictions["scores"]

    current, projected = (
        build_conventional_baselines(predictions)
    )

    analysis = {}
    candidate_configurations = {}

    total_thresholds = 0

    for index, target in enumerate(
        PREDICTION_TARGETS
    ):

        labels = targets[:, index]
        values = scores[:, index]

        optimized = threshold_candidates(
            labels,
            values,
        )

        candidates = optimized["candidates"]

        total_thresholds += optimized[
            "unique_thresholds_evaluated"
        ]

        valid = labels != -1

        ai_ap = float(
            average_precision_score(
                labels[valid],
                values[valid],
            )
        )

        ai_auc = float(
            roc_auc_score(
                labels[valid],
                values[valid],
            )
        )

        default_ai = classification_metrics(
            labels,
            values,
            0.5,
        )

        best_f1 = dict(
            candidates["maximum_f1"]
        )

        best_f2 = dict(
            candidates["maximum_f2"]
        )

        for result in (
            default_ai,
            best_f1,
            best_f2,
        ):

            result["average_precision"] = ai_ap
            result["roc_auc"] = ai_auc

        comparison = {
            "Current-value rule": evaluate_baseline(
                labels,
                current[:, index],
            ),
            "Linear projection": evaluate_baseline(
                labels,
                projected[:, index],
            ),
            "AI threshold 0.50": default_ai,
            "AI maximum F1": best_f1,
            "AI maximum F2": best_f2,
        }

        analysis[target] = {
            **optimized,
            "baseline_comparison": comparison,
        }

        candidate_configurations[target] = {
            name: result["threshold"]
            for name, result in candidates.items()
            if result is not None
        }

        print()
        print("=" * 81)
        print(target.upper())
        print("=" * 81)

        print_candidates(candidates)

        print()
        print("CONVENTIONAL BASELINE COMPARISON")
        print_comparison(comparison)

    macro_comparison = {}

    methods = (
        "Current-value rule",
        "Linear projection",
        "AI threshold 0.50",
        "AI maximum F1",
        "AI maximum F2",
    )

    for method in methods:

        macro_comparison[method] = {
            metric: float(np.mean([
                analysis[target][
                    "baseline_comparison"
                ][method][metric]
                for target in PREDICTION_TARGETS
            ]))
            for metric in (
                "precision",
                "recall",
                "f1",
                "average_precision",
                "roc_auc",
            )
        }

    print()
    print("=" * 81)
    print("OVERALL MACRO COMPARISON")
    print("=" * 81)

    print_comparison(macro_comparison)

    temporary_baseline = (
        BASELINE_PATH.with_suffix(".tmp.npz")
    )

    np.savez_compressed(
        temporary_baseline,
        current_margins=current,
        projected_margins=projected,
        targets=targets,
        row_indices=predictions["row_indices"],
        session_ids=predictions["session_ids"],
        window_starts=predictions["window_starts"],
        window_ends=predictions["window_ends"],
        prediction_targets=np.asarray(
            PREDICTION_TARGETS
        ),
        partition=np.asarray("validation"),
        dataset_fingerprint=np.asarray(dataset_hash),
    )

    temporary_baseline.replace(BASELINE_PATH)

    write_json(
        CANDIDATE_PATH,
        {
            "optimization_version": OPTIMIZATION_VERSION,
            "partition": "validation",
            "dataset_fingerprint": dataset_hash,
            "checkpoint_fingerprint": predictions[
                "checkpoint_fingerprint"
            ].item(),
            "operational_configuration": False,
            "candidates": candidate_configurations,
        },
    )

    elapsed = time.perf_counter() - started

    report = {
        "validation_stage": "19.7.2-19.7.3",
        "optimization_status": "passed",
        "optimization_version": OPTIMIZATION_VERSION,
        "evaluation_partition": "validation",
        "normalized_dataset_fingerprint": dataset_hash,
        "checkpoint_fingerprint": predictions[
            "checkpoint_fingerprint"
        ].item(),
        "validation_windows": len(targets),
        "unique_thresholds_evaluated": total_thresholds,
        "target_analysis": analysis,
        "macro_comparison": macro_comparison,
        "baseline_artifact": {
            "filename": BASELINE_PATH.name,
            "sha256": calculate_sha256(BASELINE_PATH),
        },
        "threshold_candidates": CANDIDATE_PATH.name,
        "prediction_artifact_fingerprint": (
            calculate_sha256(PREDICTION_PATH)
        ),
        "operational_thresholds_frozen": False,
        "model_retrained": False,
        "test_model_evaluation_performed": False,
        "ready_for_event_level_evaluation": True,
        "execution_time_seconds": round(elapsed, 3),
        "limitations": [
            "Synthetic validation data only",
            "Thresholds optimized on validation data",
            "Baseline physical margins are not probabilities",
            "Linear extrapolation assumes constant slope",
            "Baseline does not enforce future persistence",
            "Window metrics do not measure warning events",
            "No real vehicle validation",
        ],
    }

    write_json(REPORT_PATH, report)

    print()
    print("=" * 81)
    print("OPTIMIZATION SUMMARY")
    print("=" * 81)

    print(
        f"Unique thresholds evaluated: "
        f"{total_thresholds:,}"
    )

    print(f"Validation windows: {len(targets):,}")
    print(f"Execution time: {elapsed:.2f}s")

    print(f"Report: {REPORT_PATH}")
    print(f"Candidates: {CANDIDATE_PATH}")
    print(f"Baseline predictions: {BASELINE_PATH}")

    print()
    print("Model retrained: NO")
    print("Test predictions evaluated: NO")
    print("Operational thresholds frozen: NO")

    print()
    print("STAGES 19.7.2 AND 19.7.3 COMPLETE")
    print("READY FOR EVENT-LEVEL EVALUATION")


if __name__ == "__main__":
    main()
