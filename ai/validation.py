
"""
DriveSense V1
Stage 19.6.2 - Validation Metrics and Early Stopping

Implements:
    - Validation-only model evaluation
    - Masked binary classification metrics
    - Precision, recall and F1
    - Average precision and ROC-AUC
    - Confusion matrix accounting
    - Validation loss aggregation
    - Early stopping state management
    - Disposable multi-epoch integration experiment

The test partition is not evaluated.
No production model checkpoint is saved.
"""

import copy
import json
import math
import time

import numpy as np
import torch

from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
)

from ai.config import (
    DATASET_VERSION,
    MODEL_VERSION,
    RANDOM_SEED,
    BATCH_SIZE,
    EARLY_STOPPING_PATIENCE,
    PREDICTION_TARGETS,
    REPORT_DIR,
)

from ai.temporal_features import (
    FEATURE_VERSION,
)

from ai.normalize_features import (
    NORMALIZED_PATH,
    NORMALIZATION_VERSION,
)

from ai.model import (
    create_model,
    ARCHITECTURE_VERSION,
)

from ai.loss import (
    MaskedWeightedBCELoss,
    load_training_class_weights,
    LOSS_VERSION,
)

from ai.data_loader import (
    DriveSenseDataset,
    create_data_loader,
    load_normalized_arrays,
    move_batch_to_device,
    LOADER_VERSION,
)

from ai.train import (
    configure_reproducibility,
    verify_training_inputs,
    create_optimizer,
    train_one_epoch,
    TRAINING_ENGINE_VERSION,
    REPORT_PATH as TRAINING_REPORT_PATH,
)

from ai.validate_dataset import (
    require,
    calculate_sha256,
)


VALIDATION_ENGINE_VERSION = "1.0.0"

REPORT_PATH = (
    REPORT_DIR / "validation_engine_validation.json"
)

DEFAULT_THRESHOLD = 0.5

MINIMUM_IMPROVEMENT = 1e-4

EXPERIMENT_EPOCHS = 5


def verify_validation_inputs():

    dataset_hash, loader_report = (
        verify_training_inputs()
    )

    require(
        TRAINING_REPORT_PATH.exists(),
        "Training engine validation report exists",
    )

    with TRAINING_REPORT_PATH.open(
        "r",
        encoding="utf-8",
    ) as file:

        report = json.load(file)

    require(
        report["training_engine_validation"]
        == "passed",
        "Training engine validation passed",
    )

    expected_versions = {
        "training_engine_version": (
            TRAINING_ENGINE_VERSION
        ),
        "dataset_version": DATASET_VERSION,
        "feature_version": FEATURE_VERSION,
        "normalization_version": NORMALIZATION_VERSION,
        "model_version": MODEL_VERSION,
        "architecture_version": ARCHITECTURE_VERSION,
        "loss_version": LOSS_VERSION,
        "loader_version": LOADER_VERSION,
    }

    for name, expected in (
        expected_versions.items()
    ):

        require(
            report[name] == expected,
            f"Verified {name}",
        )

    require(
        report["normalized_dataset_fingerprint"]
        == dataset_hash,
        "Training engine dataset fingerprint matches",
    )

    require(
        report["production_optimizer_steps"] == 0,
        "Previous training experiments were disposable",
    )

    require(
        report["test_model_evaluation_performed"]
        is False,
        "Test predictions have not been evaluated",
    )

    recommended_device = report[
        "recommended_training_device"
    ]

    require(
        recommended_device in ("cpu", "cuda"),
        "Recommended training device is valid",
    )

    return (
        dataset_hash,
        loader_report,
        recommended_device,
    )


def safe_divide(numerator, denominator):

    if denominator == 0:

        return 0.0

    return float(
        numerator / denominator
    )


def calculate_binary_metrics(
    targets,
    scores,
    threshold=DEFAULT_THRESHOLD,
):
    """
    Calculate binary metrics for one prediction target.

    Labels:
        -1: excluded
         0: negative
         1: positive

    Excluded labels do not contribute to metrics.
    """

    targets = np.asarray(targets)

    scores = np.asarray(
        scores,
        dtype=np.float64,
    )

    if targets.ndim != 1:

        raise ValueError(
            "Targets must be one-dimensional"
        )

    if scores.ndim != 1:

        raise ValueError(
            "Scores must be one-dimensional"
        )

    if targets.shape != scores.shape:

        raise ValueError(
            "Target and score dimensions differ"
        )

    if len(targets) == 0:

        raise ValueError(
            "Cannot evaluate empty arrays"
        )

    if not np.isin(
        targets,
        [-1, 0, 1],
    ).all():

        raise ValueError(
            "Invalid target labels"
        )

    if not np.isfinite(scores).all():

        raise ValueError(
            "Scores contain non-finite values"
        )

    if np.any(
        (scores < 0.0)
        | (scores > 1.0)
    ):

        raise ValueError(
            "Scores must be between zero and one"
        )

    if (
        not math.isfinite(threshold)
        or not 0.0 <= threshold <= 1.0
    ):

        raise ValueError(
            "Invalid classification threshold"
        )

    valid_mask = targets != -1

    excluded_count = int(
        np.count_nonzero(~valid_mask)
    )

    valid_targets = targets[
        valid_mask
    ].astype(np.int8)

    valid_scores = scores[
        valid_mask
    ]

    valid_count = len(valid_targets)

    if valid_count == 0:

        raise ValueError(
            "No valid targets available"
        )

    predictions = (
        valid_scores >= threshold
    ).astype(np.int8)

    true_positive = int(
        np.count_nonzero(
            (predictions == 1)
            & (valid_targets == 1)
        )
    )

    true_negative = int(
        np.count_nonzero(
            (predictions == 0)
            & (valid_targets == 0)
        )
    )

    false_positive = int(
        np.count_nonzero(
            (predictions == 1)
            & (valid_targets == 0)
        )
    )

    false_negative = int(
        np.count_nonzero(
            (predictions == 0)
            & (valid_targets == 1)
        )
    )

    positive_count = (
        true_positive
        + false_negative
    )

    negative_count = (
        true_negative
        + false_positive
    )

    precision = safe_divide(
        true_positive,
        true_positive + false_positive,
    )

    recall = safe_divide(
        true_positive,
        positive_count,
    )

    specificity = safe_divide(
        true_negative,
        negative_count,
    )

    false_positive_rate = safe_divide(
        false_positive,
        negative_count,
    )

    false_negative_rate = safe_divide(
        false_negative,
        positive_count,
    )

    f1 = safe_divide(
        2 * true_positive,
        2 * true_positive
        + false_positive
        + false_negative,
    )

    accuracy = safe_divide(
        true_positive + true_negative,
        valid_count,
    )

    prevalence = safe_divide(
        positive_count,
        valid_count,
    )

    # Ranking metrics are deliberately reported as
    # unavailable when either class is absent.

    if (
        positive_count > 0
        and negative_count > 0
    ):

        average_precision = float(
            average_precision_score(
                valid_targets,
                valid_scores,
            )
        )

        roc_auc = float(
            roc_auc_score(
                valid_targets,
                valid_scores,
            )
        )

        balanced_accuracy = (
            recall + specificity
        ) / 2.0

    else:

        average_precision = None

        roc_auc = None

        balanced_accuracy = None

    return {
        "threshold": float(threshold),
        "valid_targets": valid_count,
        "excluded_targets": excluded_count,
        "positive_targets": positive_count,
        "negative_targets": negative_count,
        "positive_prevalence": prevalence,
        "true_positive": true_positive,
        "true_negative": true_negative,
        "false_positive": false_positive,
        "false_negative": false_negative,
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "false_positive_rate": false_positive_rate,
        "false_negative_rate": false_negative_rate,
        "f1": f1,
        "accuracy": accuracy,
        "balanced_accuracy": balanced_accuracy,
        "average_precision": average_precision,
        "roc_auc": roc_auc,
        "predicted_positive_rate": safe_divide(
            true_positive + false_positive,
            valid_count,
        ),
        "always_negative_accuracy": safe_divide(
            negative_count,
            valid_count,
        ),
        "random_ranking_ap_baseline": prevalence,
        "precision_defined": (
            true_positive + false_positive > 0
        ),
        "recall_defined": (
            positive_count > 0
        ),
        "specificity_defined": (
            negative_count > 0
        ),
    }


def calculate_multitarget_metrics(
    targets,
    scores,
    threshold=DEFAULT_THRESHOLD,
):

    targets = np.asarray(targets)

    scores = np.asarray(scores)

    expected_width = len(
        PREDICTION_TARGETS
    )

    if (
        targets.ndim != 2
        or scores.ndim != 2
    ):

        raise ValueError(
            "Expected two-dimensional matrices"
        )

    if targets.shape != scores.shape:

        raise ValueError(
            "Target and score shapes differ"
        )

    if targets.shape[1] != expected_width:

        raise ValueError(
            "Incorrect prediction target count"
        )

    per_target = {}

    for index, target in enumerate(
        PREDICTION_TARGETS
    ):

        per_target[target] = (
            calculate_binary_metrics(
                targets[:, index],
                scores[:, index],
                threshold=threshold,
            )
        )

    macro = {}

    metric_names = (
        "precision",
        "recall",
        "f1",
        "accuracy",
        "balanced_accuracy",
        "average_precision",
        "roc_auc",
        "false_positive_rate",
    )

    for metric in metric_names:

        values = [
            result[metric]
            for result in per_target.values()
            if result[metric] is not None
        ]

        macro[metric] = (
            float(np.mean(values))
            if values
            else None
        )

    totals = {}

    for name in (
        "true_positive",
        "true_negative",
        "false_positive",
        "false_negative",
        "valid_targets",
        "excluded_targets",
    ):

        totals[name] = sum(
            result[name]
            for result in per_target.values()
        )

    tp = totals["true_positive"]

    tn = totals["true_negative"]

    fp = totals["false_positive"]

    fn = totals["false_negative"]

    micro = {
        "precision": safe_divide(
            tp,
            tp + fp,
        ),
        "recall": safe_divide(
            tp,
            tp + fn,
        ),
        "f1": safe_divide(
            2 * tp,
            2 * tp + fp + fn,
        ),
        "accuracy": safe_divide(
            tp + tn,
            tp + tn + fp + fn,
        ),
    }

    return {
        "threshold": float(threshold),
        "per_target": per_target,
        "macro": macro,
        "micro": micro,
        "totals": totals,
    }


class EarlyStopping:
    """
    Monitor validation loss.

    The first finite loss establishes a baseline.

    The actual lowest observed loss is tracked
    separately from significant improvement.

    Patience resets only when loss improves
    by more than min_delta relative to the
    significant-improvement reference.
    """

    def __init__(
        self,
        patience=EARLY_STOPPING_PATIENCE,
        min_delta=MINIMUM_IMPROVEMENT,
    ):

        if (
            not isinstance(patience, int)
            or patience < 1
        ):

            raise ValueError(
                "Patience must be a positive integer"
            )

        if (
            not math.isfinite(min_delta)
            or min_delta < 0
        ):

            raise ValueError(
                "Minimum improvement must be finite and nonnegative"
            )

        self.patience = patience

        self.min_delta = float(min_delta)

        self.best_loss = None

        self.best_epoch = None

        self.reference_loss = None

        self.bad_epochs = 0

        self.last_epoch = 0

        self.should_stop = False

    def update(
        self,
        validation_loss,
        epoch,
    ):

        validation_loss = float(
            validation_loss
        )

        if not math.isfinite(
            validation_loss
        ):

            raise FloatingPointError(
                "Non-finite validation loss"
            )

        if validation_loss < 0:

            raise ValueError(
                "Validation loss cannot be negative"
            )

        if (
            not isinstance(epoch, int)
            or epoch <= self.last_epoch
        ):

            raise ValueError(
                "Epoch numbers must increase"
            )

        if self.should_stop:

            raise RuntimeError(
                "Early stopping already triggered"
            )

        self.last_epoch = epoch

        new_best = (
            self.best_loss is None
            or validation_loss < self.best_loss
        )

        if new_best:

            self.best_loss = (
                validation_loss
            )

            self.best_epoch = epoch

        significant_improvement = (
            self.reference_loss is None
            or validation_loss
            < self.reference_loss - self.min_delta
        )

        if significant_improvement:

            self.reference_loss = (
                validation_loss
            )

            self.bad_epochs = 0

        else:

            self.bad_epochs += 1

        self.should_stop = (
            self.bad_epochs >= self.patience
        )

        return {
            "epoch": epoch,
            "validation_loss": validation_loss,
            "new_best": new_best,
            "significant_improvement": (
                significant_improvement
            ),
            "best_loss": self.best_loss,
            "best_epoch": self.best_epoch,
            "bad_epochs": self.bad_epochs,
            "should_stop": self.should_stop,
        }

    def state_dict(self):

        return {
            "patience": self.patience,
            "min_delta": self.min_delta,
            "best_loss": self.best_loss,
            "best_epoch": self.best_epoch,
            "reference_loss": self.reference_loss,
            "bad_epochs": self.bad_epochs,
            "last_epoch": self.last_epoch,
            "should_stop": self.should_stop,
        }


@torch.inference_mode()
def evaluate_validation(
    model,
    loader,
    loss_function,
    device,
    threshold=DEFAULT_THRESHOLD,
):

    if loader.dataset.partition != "validation":

        raise ValueError(
            "Validation requires the validation partition"
        )

    if loader.drop_last:

        raise ValueError(
            "Validation must preserve every sample"
        )

    previous_mode = model.training

    model.eval()

    total_loss_numerator = 0.0

    total_valid_targets = 0

    processed_windows = 0

    target_batches = []

    score_batches = []

    index_batches = []

    started = time.perf_counter()

    try:

        for batch in loader:

            _, cpu_targets, row_indices = batch

            valid_count = int(
                (cpu_targets != -1)
                .sum()
                .item()
            )

            features, targets, _ = (
                move_batch_to_device(
                    batch,
                    device,
                    non_blocking=(
                        device.type == "cuda"
                    ),
                )
            )

            logits = model(features)

            scores = torch.sigmoid(
                logits
            )

            if not torch.isfinite(
                scores
            ).all().item():

                raise FloatingPointError(
                    "Non-finite validation scores"
                )

            if valid_count > 0:

                loss = loss_function(
                    logits,
                    targets,
                )

                total_loss_numerator += (
                    loss.item() * valid_count
                )

                total_valid_targets += (
                    valid_count
                )

            processed_windows += (
                features.shape[0]
            )

            target_batches.append(
                cpu_targets.numpy().copy()
            )

            score_batches.append(
                scores.cpu().numpy().copy()
            )

            index_batches.append(
                row_indices.numpy().copy()
            )

    finally:

        model.train(previous_mode)

    if total_valid_targets == 0:

        raise RuntimeError(
            "Validation contains no valid targets"
        )

    targets = np.concatenate(
        target_batches,
        axis=0,
    )

    scores = np.concatenate(
        score_batches,
        axis=0,
    )

    row_indices = np.concatenate(
        index_batches
    )

    expected_indices = (
        loader.dataset.row_indices.numpy()
    )

    require(
        processed_windows == len(loader.dataset),
        "Complete validation window coverage",
    )

    require(
        np.array_equal(
            row_indices,
            expected_indices,
        ),
        "Validation row ordering and coverage verified",
    )

    require(
        np.array_equal(
            targets,
            loader.dataset.targets.numpy(),
        ),
        "Validation target alignment verified",
    )

    metrics = calculate_multitarget_metrics(
        targets,
        scores,
        threshold=threshold,
    )

    require(
        metrics["totals"]["valid_targets"]
        == total_valid_targets,
        "Validation valid-target accounting verified",
    )

    require(
        metrics["totals"]["valid_targets"]
        + metrics["totals"]["excluded_targets"]
        == targets.size,
        "All validation target elements accounted for",
    )

    validation_loss = (
        total_loss_numerator
        / total_valid_targets
    )

    require(
        math.isfinite(validation_loss),
        "Validation loss is finite",
    )

    return {
        "validation_loss": validation_loss,
        "processed_windows": processed_windows,
        "valid_targets": total_valid_targets,
        "metrics": metrics,
        "elapsed_seconds": (
            time.perf_counter() - started
        ),
    }


def expect_rejection(
    function,
    description,
):

    rejected = False

    try:

        function()

    except (
        ValueError,
        FloatingPointError,
        RuntimeError,
    ):

        rejected = True

    require(
        rejected,
        description,
    )


def run_metric_tests():

    print()
    print("CLASSIFICATION METRIC UNIT TESTS")
    print("-" * 65)

    targets = np.array(
        [1, 1, 0, 0, -1],
        dtype=np.int8,
    )

    scores = np.array(
        [0.9, 0.2, 0.8, 0.1, 0.99]
    )

    result = calculate_binary_metrics(
        targets,
        scores,
    )

    for name in (
        "true_positive",
        "true_negative",
        "false_positive",
        "false_negative",
    ):

        require(
            result[name] == 1,
            f"Known confusion matrix: {name}",
        )

    for name in (
        "precision",
        "recall",
        "f1",
        "accuracy",
        "specificity",
        "false_positive_rate",
    ):

        require(
            np.isclose(
                result[name],
                0.5,
            ),
            f"Known metric calculation: {name}",
        )

    require(
        result["valid_targets"] == 4
        and result["excluded_targets"] == 1,
        "Excluded labels omitted from metrics",
    )

    require(
        np.isclose(
            result["average_precision"],
            5.0 / 6.0,
        ),
        "Average precision matches manual calculation",
    )

    require(
        np.isclose(
            result["roc_auc"],
            0.75,
        ),
        "ROC-AUC matches manual calculation",
    )

    modified_scores = scores.copy()

    modified_scores[-1] = 0.0

    modified = calculate_binary_metrics(
        targets,
        modified_scores,
    )

    require(
        result == modified,
        "Excluded scores cannot change metrics",
    )

    perfect = calculate_binary_metrics(
        [1, 1, 0, 0],
        [0.9, 0.8, 0.2, 0.1],
    )

    for name in (
        "precision",
        "recall",
        "f1",
        "accuracy",
        "average_precision",
        "roc_auc",
    ):

        require(
            np.isclose(
                perfect[name],
                1.0,
            ),
            f"Perfect prediction metric: {name}",
        )

    imbalanced_targets = np.zeros(
        100,
        dtype=np.int8,
    )

    imbalanced_targets[0] = 1

    always_negative = calculate_binary_metrics(
        imbalanced_targets,
        np.zeros(100),
    )

    require(
        np.isclose(
            always_negative["accuracy"],
            0.99,
        )
        and always_negative["recall"] == 0.0
        and always_negative["f1"] == 0.0,
        "Accuracy trap demonstrated on imbalanced labels",
    )

    require(
        np.isclose(
            always_negative["average_precision"],
            0.01,
        ),
        "Constant-score AP matches prevalence",
    )

    require(
        np.isclose(
            always_negative["roc_auc"],
            0.5,
        ),
        "Constant-score ROC-AUC equals chance",
    )

    boundary = calculate_binary_metrics(
        [1, 0],
        [0.5, 0.49],
    )

    require(
        boundary["true_positive"] == 1
        and boundary["true_negative"] == 1,
        "Threshold boundary is inclusive",
    )

    single_class = calculate_binary_metrics(
        [0, 0],
        [0.1, 0.2],
    )

    require(
        single_class["roc_auc"] is None
        and single_class["average_precision"] is None,
        "Single-class ranking metrics marked unavailable",
    )

    multitarget = calculate_multitarget_metrics(
        np.column_stack(
            [targets] * 3
        ),
        np.column_stack(
            [scores] * 3
        ),
    )

    require(
        np.isclose(
            multitarget["macro"]["f1"],
            0.5,
        )
        and np.isclose(
            multitarget["micro"]["f1"],
            0.5,
        ),
        "Macro and micro aggregation verified",
    )

    require(
        multitarget["totals"]["valid_targets"]
        == 12
        and multitarget["totals"]["excluded_targets"]
        == 3,
        "Multitarget label accounting verified",
    )

    expect_rejection(
        lambda: calculate_binary_metrics(
            [-1, -1],
            [0.1, 0.2],
        ),
        "Fully excluded target array rejected",
    )

    expect_rejection(
        lambda: calculate_binary_metrics(
            [0, 2],
            [0.1, 0.2],
        ),
        "Invalid target label rejected",
    )

    expect_rejection(
        lambda: calculate_binary_metrics(
            [0, 1],
            [0.1, np.nan],
        ),
        "Non-finite score rejected",
    )

    expect_rejection(
        lambda: calculate_binary_metrics(
            [0, 1],
            [0.1, 1.5],
        ),
        "Out-of-range score rejected",
    )

    expect_rejection(
        lambda: calculate_binary_metrics(
            [0, 1],
            [0.1],
        ),
        "Mismatched dimensions rejected",
    )

    expect_rejection(
        lambda: calculate_binary_metrics(
            [0, 1],
            [0.1, 0.2],
            threshold=1.1,
        ),
        "Invalid threshold rejected",
    )


def run_early_stopping_tests():

    print()
    print("EARLY STOPPING UNIT TESTS")
    print("-" * 65)

    stopper = EarlyStopping(
        patience=3,
        min_delta=0.01,
    )

    first = stopper.update(
        1.0,
        epoch=1,
    )

    require(
        first["new_best"]
        and first["significant_improvement"]
        and first["bad_epochs"] == 0,
        "First epoch establishes baseline",
    )

    improved = stopper.update(
        0.8,
        epoch=2,
    )

    require(
        improved["best_epoch"] == 2
        and improved["bad_epochs"] == 0,
        "Significant improvement resets patience",
    )

    small = stopper.update(
        0.795,
        epoch=3,
    )

    require(
        small["new_best"]
        and not small["significant_improvement"]
        and small["bad_epochs"] == 1,
        "Small improvement tracks best without resetting patience",
    )

    recovered = stopper.update(
        0.77,
        epoch=4,
    )

    require(
        recovered["bad_epochs"] == 0
        and recovered["best_epoch"] == 4,
        "Cumulative improvement resets patience",
    )

    stopper.update(
        0.78,
        epoch=5,
    )

    stopper.update(
        0.79,
        epoch=6,
    )

    stopped = stopper.update(
        0.80,
        epoch=7,
    )

    require(
        stopped["should_stop"]
        and stopped["bad_epochs"] == 3,
        "Early stopping triggers at exact patience limit",
    )

    require(
        stopper.best_epoch == 4
        and np.isclose(
            stopper.best_loss,
            0.77,
        ),
        "Best epoch retained after stopping",
    )

    expect_rejection(
        lambda: stopper.update(
            0.76,
            epoch=8,
        ),
        "Updates after early stopping rejected",
    )

    expect_rejection(
        lambda: EarlyStopping(
            patience=0
        ),
        "Invalid patience rejected",
    )

    expect_rejection(
        lambda: EarlyStopping(
            min_delta=-0.1
        ),
        "Negative minimum improvement rejected",
    )

    expect_rejection(
        lambda: EarlyStopping().update(
            float("nan"),
            epoch=1,
        ),
        "Non-finite validation loss rejected",
    )

    duplicate = EarlyStopping()

    duplicate.update(
        1.0,
        epoch=1,
    )

    expect_rejection(
        lambda: duplicate.update(
            0.9,
            epoch=1,
        ),
        "Duplicate epoch number rejected",
    )

    state = stopper.state_dict()

    require(
        state["best_epoch"] == 4
        and state["should_stop"],
        "Early stopping state export verified",
    )


def print_validation_metrics(result):

    print()
    print(
        f"Validation loss: "
        f"{result['validation_loss']:.6f}"
    )

    metrics = result["metrics"]

    for target, values in (
        metrics["per_target"].items()
    ):

        print()
        print(target)

        print(
            f"  Precision: "
            f"{values['precision']:.4f}"
        )

        print(
            f"  Recall: "
            f"{values['recall']:.4f}"
        )

        print(
            f"  F1: "
            f"{values['f1']:.4f}"
        )

        print(
            f"  Average precision: "
            f"{values['average_precision']:.4f}"
        )

        print(
            f"  ROC-AUC: "
            f"{values['roc_auc']:.4f}"
        )

        print(
            f"  False positive rate: "
            f"{values['false_positive_rate']:.4%}"
        )

        print(
            f"  TP: {values['true_positive']:,} | "
            f"FP: {values['false_positive']:,} | "
            f"TN: {values['true_negative']:,} | "
            f"FN: {values['false_negative']:,}"
        )

    print()
    print(
        f"Macro F1: "
        f"{metrics['macro']['f1']:.4f}"
    )

    print(
        f"Macro average precision: "
        f"{metrics['macro']['average_precision']:.4f}"
    )

    print(
        f"Macro ROC-AUC: "
        f"{metrics['macro']['roc_auc']:.4f}"
    )


def run_validation_experiment(
    training_dataset,
    validation_dataset,
    weights,
    device,
):

    configure_reproducibility()

    model = create_model().to(device)

    loss_function = (
        MaskedWeightedBCELoss(weights)
        .to(device)
    )

    optimizer = create_optimizer(model)

    training_loader = create_data_loader(
        training_dataset,
        batch_size=BATCH_SIZE,
        seed=RANDOM_SEED,
        pin_memory=(device.type == "cuda"),
    )

    validation_loader = create_data_loader(
        validation_dataset,
        batch_size=BATCH_SIZE,
        seed=RANDOM_SEED,
        pin_memory=(device.type == "cuda"),
    )

    stopper = EarlyStopping()

    print()
    print("UNTRAINED VALIDATION BASELINE")
    print("-" * 65)

    initial_parameters = {
        name: parameter.detach().clone()
        for name, parameter
        in model.named_parameters()
    }

    baseline = evaluate_validation(
        model,
        validation_loader,
        loss_function,
        device,
    )

    require(
        all(
            torch.equal(
                parameter.detach(),
                initial_parameters[name],
            )
            for name, parameter
            in model.named_parameters()
        ),
        "Validation does not modify model parameters",
    )

    require(
        all(
            parameter.grad is None
            for parameter in model.parameters()
        ),
        "Validation does not create gradients",
    )

    require(
        model.training,
        "Validation restores previous model mode",
    )

    print_validation_metrics(
        baseline
    )

    history = []

    best_state = None

    total_optimizer_steps = 0

    for epoch in range(
        1,
        EXPERIMENT_EPOCHS + 1,
    ):

        print()
        print("=" * 65)

        print(
            f"DISPOSABLE TRAINING EPOCH "
            f"{epoch}/{EXPERIMENT_EPOCHS}"
        )

        print("=" * 65)

        training_result = train_one_epoch(
            model=model,
            loader=training_loader,
            loss_function=loss_function,
            optimizer=optimizer,
            device=device,
            epoch_number=epoch,
            progress_interval=0,
        )

        total_optimizer_steps += (
            training_result["optimizer_steps"]
        )

        print(
            f"Training loss: "
            f"{training_result['training_loss']:.6f}"
        )

        validation_result = evaluate_validation(
            model,
            validation_loader,
            loss_function,
            device,
        )

        stopping_result = stopper.update(
            validation_result["validation_loss"],
            epoch,
        )

        if stopping_result["new_best"]:

            best_state = {
                name: tensor.detach().cpu().clone()
                for name, tensor
                in model.state_dict().items()
            }

        history.append({
            "epoch": epoch,
            "training": training_result,
            "validation": validation_result,
            "early_stopping": stopping_result,
        })

        print_validation_metrics(
            validation_result
        )

        print()
        print(
            f"Best epoch: "
            f"{stopper.best_epoch}"
        )

        print(
            f"Best validation loss: "
            f"{stopper.best_loss:.6f}"
        )

        print(
            f"Patience counter: "
            f"{stopper.bad_epochs}"
            f"/{stopper.patience}"
        )

        if stopper.should_stop:

            print(
                "Early stopping triggered"
            )

            break

    require(
        best_state is not None,
        "Best model state retained in memory",
    )

    require(
        total_optimizer_steps
        == len(history) * len(training_loader),
        "All experimental optimizer updates accounted for",
    )

    best_history = min(
        history,
        key=lambda entry: (
            entry["validation"]["validation_loss"]
        ),
    )

    require(
        stopper.best_epoch
        == best_history["epoch"],
        "Best epoch agrees with independent history search",
    )

    require(
        np.isclose(
            stopper.best_loss,
            best_history["validation"]["validation_loss"],
            rtol=0.0,
            atol=1e-12,
        ),
        "Best validation loss agrees with history",
    )

    model.load_state_dict(
        best_state
    )

    restored = evaluate_validation(
        model,
        validation_loader,
        loss_function,
        device,
    )

    require(
        np.isclose(
            restored["validation_loss"],
            stopper.best_loss,
            rtol=1e-6,
            atol=1e-7,
        ),
        "Restored best model reproduces validation loss",
    )

    require(
        np.isclose(
            restored["metrics"]["macro"]["average_precision"],
            best_history["validation"]["metrics"]["macro"][
                "average_precision"
            ],
            rtol=1e-6,
            atol=1e-7,
        ),
        "Restored model reproduces average precision",
    )

    print()
    print("BEST EXPERIMENTAL MODEL")
    print("-" * 65)

    print(
        f"Best epoch: {stopper.best_epoch}"
    )

    print_validation_metrics(
        restored
    )

    return {
        "device": str(device),
        "baseline": baseline,
        "history": history,
        "best_epoch": stopper.best_epoch,
        "best_validation": restored,
        "early_stopping_state": (
            stopper.state_dict()
        ),
        "epochs_completed": len(history),
        "optimizer_steps": total_optimizer_steps,
        "validation_loss_improved": (
            restored["validation_loss"]
            < baseline["validation_loss"]
        ),
        "best_model_restoration_verified": True,
        "checkpoint_saved": False,
    }


def main():

    started = time.perf_counter()

    print("=" * 65)
    print("DRIVESENSE VALIDATION AND EARLY STOPPING")
    print("=" * 65)

    (
        dataset_hash,
        loader_report,
        recommended_device,
    ) = verify_validation_inputs()

    run_metric_tests()

    run_early_stopping_tests()

    print()
    print("PREPARING TRAINING AND VALIDATION DATA")
    print("-" * 65)

    data = load_normalized_arrays()

    training_dataset = DriveSenseDataset(
        data,
        "train",
    )

    validation_dataset = DriveSenseDataset(
        data,
        "validation",
    )

    del data

    require(
        set(
            training_dataset.session_ids.tolist()
        ).isdisjoint(
            validation_dataset.session_ids.tolist()
        ),
        "Training and validation sessions remain isolated",
    )

    require(
        set(
            training_dataset.row_indices.tolist()
        ).isdisjoint(
            validation_dataset.row_indices.tolist()
        ),
        "Training and validation rows remain isolated",
    )

    require(
        training_dataset.constant_feature_mask.tolist()
        == loader_report["constant_feature_mask"]
        and validation_dataset.constant_feature_mask.tolist()
        == loader_report["constant_feature_mask"],
        "Training and validation use identical feature masking",
    )

    weights, _, weight_hash = (
        load_training_class_weights()
    )

    require(
        weight_hash == dataset_hash,
        "Validation loss uses verified training-only weights",
    )

    for index, target in enumerate(
        PREDICTION_TARGETS
    ):

        labels = validation_dataset.targets[
            :, index
        ]

        require(
            (labels == 1).any().item()
            and (labels == 0).any().item(),
            f"{target}: both validation classes available",
        )

    device = torch.device(
        "cuda:0"
        if (
            recommended_device == "cuda"
            and torch.cuda.is_available()
        )
        else "cpu"
    )

    print()
    print(
        f"Selected device: {device}"
    )

    print(
        f"Experimental epochs: "
        f"{EXPERIMENT_EPOCHS}"
    )

    print(
        f"Training windows: "
        f"{len(training_dataset):,}"
    )

    print(
        f"Validation windows: "
        f"{len(validation_dataset):,}"
    )

    print(
        f"Diagnostic threshold: "
        f"{DEFAULT_THRESHOLD}"
    )

    print(
        f"Early stopping patience: "
        f"{EARLY_STOPPING_PATIENCE}"
    )

    print(
        f"Minimum improvement: "
        f"{MINIMUM_IMPROVEMENT}"
    )

    # Verify that validation cannot be accidentally
    # used to update model parameters.

    probe_model = create_model().to(device)

    probe_loss = (
        MaskedWeightedBCELoss(weights)
        .to(device)
    )

    probe_optimizer = create_optimizer(
        probe_model
    )

    validation_probe_loader = create_data_loader(
        validation_dataset
    )

    training_probe_loader = create_data_loader(
        training_dataset
    )

    expect_rejection(
        lambda: train_one_epoch(
            probe_model,
            validation_probe_loader,
            probe_loss,
            probe_optimizer,
            device,
            epoch_number=1,
            progress_interval=0,
        ),
        "Training engine rejects validation partition",
    )

    expect_rejection(
        lambda: evaluate_validation(
            probe_model,
            training_probe_loader,
            probe_loss,
            device,
        ),
        "Validation engine rejects training partition",
    )

    del probe_model
    del probe_loss
    del probe_optimizer
    del validation_probe_loader
    del training_probe_loader

    experiment = run_validation_experiment(
        training_dataset,
        validation_dataset,
        weights,
        device,
    )

    require(
        calculate_sha256(NORMALIZED_PATH)
        == dataset_hash,
        "Normalized dataset remains unchanged",
    )

    elapsed = (
        time.perf_counter() - started
    )

    report = {
        "validation_stage": "19.6.2",
        "validation_engine_validation": "passed",
        "validation_engine_version": (
            VALIDATION_ENGINE_VERSION
        ),
        "training_engine_version": (
            TRAINING_ENGINE_VERSION
        ),
        "dataset_version": DATASET_VERSION,
        "feature_version": FEATURE_VERSION,
        "normalization_version": NORMALIZATION_VERSION,
        "model_version": MODEL_VERSION,
        "architecture_version": ARCHITECTURE_VERSION,
        "loss_version": LOSS_VERSION,
        "loader_version": LOADER_VERSION,
        "normalized_dataset_fingerprint": dataset_hash,
        "random_seed": RANDOM_SEED,
        "prediction_targets": list(
            PREDICTION_TARGETS
        ),
        "positive_weights": weights.tolist(),
        "diagnostic_threshold": DEFAULT_THRESHOLD,
        "early_stopping_patience": (
            EARLY_STOPPING_PATIENCE
        ),
        "minimum_improvement": (
            MINIMUM_IMPROVEMENT
        ),
        "early_stopping_monitor": (
            "validation_loss"
        ),
        "metric_unit_tests_passed": True,
        "early_stopping_unit_tests_passed": True,
        "training_validation_isolation_verified": True,
        "experiment": experiment,
        "disposable_optimizer_steps": (
            experiment["optimizer_steps"]
        ),
        "production_optimizer_steps": 0,
        "production_model_training_started": False,
        "production_checkpoint_saved": False,
        "validation_model_evaluation_performed": True,
        "test_model_evaluation_performed": False,
        "checkpoint_management_implemented": False,
        "execution_time_seconds": round(
            elapsed,
            3,
        ),
        "limitations": [
            "Validation data is synthetic",
            "Validation sessions share the same generator family",
            "Metrics are observation-window-level",
            "Overlapping windows are not independent",
            "Diagnostic threshold is not optimized",
            "Weighted sigmoid scores are not calibrated probabilities",
            "Zero-denominator classification metrics use zero with definition flags",
            "Ranking metrics unavailable for single-class targets",
            "Five-epoch experiment is not full model training",
            "Actual patience exhaustion tested using controlled loss sequences",
            "Best experimental model retained only in memory",
            "No test partition predictions evaluated",
            "No real vehicle validation performed",
        ],
    }

    temporary_report = REPORT_PATH.with_suffix(
        ".tmp"
    )

    with temporary_report.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            report,
            file,
            indent=4,
            allow_nan=False,
        )

    temporary_report.replace(
        REPORT_PATH
    )

    baseline = experiment["baseline"]

    best = experiment["best_validation"]

    initial_loss = baseline[
        "validation_loss"
    ]

    best_loss = best[
        "validation_loss"
    ]

    loss_reduction = safe_divide(
        initial_loss - best_loss,
        initial_loss,
    ) * 100.0

    print()
    print("=" * 65)
    print("VALIDATION ENGINE SUMMARY")
    print("=" * 65)

    print(
        f"Device: {device}"
    )

    print(
        f"Experimental epochs: "
        f"{experiment['epochs_completed']}"
    )

    print(
        f"Best epoch: "
        f"{experiment['best_epoch']}"
    )

    print(
        f"Initial validation loss: "
        f"{initial_loss:.6f}"
    )

    print(
        f"Best validation loss: "
        f"{best_loss:.6f}"
    )

    print(
        f"Validation loss reduction: "
        f"{loss_reduction:.2f}%"
    )

    print()
    print("BASELINE VS BEST MODEL")

    for name in (
        "f1",
        "average_precision",
        "roc_auc",
    ):

        before = baseline[
            "metrics"
        ]["macro"][name]

        after = best[
            "metrics"
        ]["macro"][name]

        print(
            f"  Macro {name}: "
            f"{before:.6f} -> {after:.6f}"
        )

    print()
    print(
        f"Disposable optimizer steps: "
        f"{experiment['optimizer_steps']:,}"
    )

    print(
        f"Execution time: "
        f"{elapsed:.2f}s"
    )

    print(
        f"Validation report: "
        f"{REPORT_PATH}"
    )

    print()
    print("Metric unit tests: PASSED")
    print("Early stopping unit tests: PASSED")
    print("Validation coverage: VERIFIED")
    print("Training/validation isolation: VERIFIED")
    print("Best model restoration: VERIFIED")
    print("Production optimizer steps: 0")
    print("Production checkpoint saved: NO")
    print("Test predictions evaluated: NO")
    print("Original dataset modifications: NONE")
    print("Production database writes: NONE")
    print("Real vehicle validation: NOT PERFORMED")

    print()
    print("=" * 65)
    print("ALL VALIDATION ENGINE TESTS PASSED")
    print("READY FOR STAGE 19.6.3")
    print("=" * 65)


if __name__ == "__main__":
    main()
