
"""
DriveSense V1
Stage 19.7.1 - Prediction Score Analysis

Validation-only evaluation of the permanently trained model.

Implements:
    - Checkpoint integrity verification
    - Validation prediction extraction
    - Prediction score distributions
    - Precision-recall curves
    - ROC curves
    - Threshold sensitivity analysis
    - Confusion matrices
    - Prediction score statistics
    - Evaluation report generation

No model training or checkpoint modifications.
No test partition predictions.
"""

import json
import math
import time

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch

from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

from ai.config import (
    RANDOM_SEED,
    PREDICTION_TARGETS,
    REPORT_DIR,
)

from ai.normalize_features import (
    NORMALIZED_PATH,
)

from ai.loss import (
    MaskedWeightedBCELoss,
)

from ai.data_loader import (
    DriveSenseDataset,
    create_data_loader,
    load_normalized_arrays,
)

from ai.checkpoint import (
    expected_versions,
    load_checkpoint,
    restore_model,
    checksum_path,
    BEST_CHECKPOINT_PATH,
    LATEST_CHECKPOINT_PATH,
)

from ai.validation import (
    evaluate_validation,
    DEFAULT_THRESHOLD,
)

from ai.train_model import (
    REPORT_PATH as TRAINING_REPORT_PATH,
)

from ai.validate_dataset import (
    require,
    calculate_sha256,
)


EVALUATION_VERSION = "1.0.0"

REPORT_PATH = (
    REPORT_DIR / "prediction_score_analysis.json"
)

PLOT_DIR = (
    REPORT_DIR / "model_evaluation_plots"
)

PREDICTION_PATH = (
    REPORT_DIR / "validation_predictions.npz"
)

THRESHOLDS = (
    0.10,
    0.20,
    0.30,
    0.40,
    0.50,
    0.60,
    0.70,
    0.80,
    0.85,
    0.90,
    0.92,
    0.95,
    0.97,
    0.98,
    0.99,
    0.995,
    0.999,
)

TARGET_DISPLAY_NAMES = (
    "Engine overheating",
    "Low charging voltage",
    "High charging voltage",
)


def verify_evaluation_inputs():

    require(
        TRAINING_REPORT_PATH.exists(),
        "Full training report exists",
    )

    with TRAINING_REPORT_PATH.open(
        "r",
        encoding="utf-8",
    ) as file:

        report = json.load(file)

    require(
        report["full_training_status"] == "completed",
        "Permanent model training completed",
    )

    require(
        report["ready_for_model_evaluation"],
        "Model ready for evaluation",
    )

    require(
        report["checkpoint_restoration_verified"],
        "Checkpoint restoration previously verified",
    )

    require(
        report["test_model_evaluation_performed"] is False,
        "Test partition remains unevaluated",
    )

    for name, expected in expected_versions().items():

        require(
            report[name] == expected,
            f"Verified {name}",
        )

    dataset_hash = calculate_sha256(
        NORMALIZED_PATH
    )

    require(
        dataset_hash
        == report["normalized_dataset_fingerprint"],
        "Normalized dataset fingerprint verified",
    )

    for name, path in (
        ("best", BEST_CHECKPOINT_PATH),
        ("latest", LATEST_CHECKPOINT_PATH),
    ):

        require(
            path.exists(),
            f"{name} checkpoint exists",
        )

        require(
            checksum_path(path).exists(),
            f"{name} checkpoint checksum exists",
        )

        require(
            calculate_sha256(path)
            == report["checkpoints"][name]["sha256"],
            f"{name} checkpoint fingerprint verified",
        )

    return dataset_hash, report


@torch.inference_mode()
def collect_predictions(model, loader):

    if loader.dataset.partition != "validation":

        raise ValueError(
            "Prediction analysis requires validation data"
        )

    model.eval()

    all_logits = []
    all_scores = []
    all_targets = []
    all_indices = []

    for features, targets, indices in loader:

        logits = model(features)

        scores = torch.sigmoid(logits)

        if not torch.isfinite(logits).all().item():

            raise FloatingPointError(
                "Non-finite prediction logits"
            )

        if not torch.isfinite(scores).all().item():

            raise FloatingPointError(
                "Non-finite prediction scores"
            )

        all_logits.append(
            logits.cpu().numpy()
        )

        all_scores.append(
            scores.cpu().numpy()
        )

        all_targets.append(
            targets.cpu().numpy()
        )

        all_indices.append(
            indices.cpu().numpy()
        )

    logits = np.concatenate(
        all_logits,
        axis=0,
    )

    scores = np.concatenate(
        all_scores,
        axis=0,
    )

    targets = np.concatenate(
        all_targets,
        axis=0,
    )

    indices = np.concatenate(
        all_indices,
        axis=0,
    )

    expected_shape = (
        len(loader.dataset),
        len(PREDICTION_TARGETS),
    )

    require(
        logits.shape == expected_shape,
        "Prediction logit dimensions verified",
    )

    require(
        scores.shape == expected_shape,
        "Prediction score dimensions verified",
    )

    require(
        targets.shape == expected_shape,
        "Prediction target dimensions verified",
    )

    require(
        np.array_equal(
            indices,
            loader.dataset.row_indices.numpy(),
        ),
        "Complete validation row coverage and ordering",
    )

    require(
        np.array_equal(
            targets,
            loader.dataset.targets.numpy(),
        ),
        "Prediction targets correctly aligned",
    )

    require(
        np.unique(indices).size == len(indices),
        "No duplicate prediction rows",
    )

    require(
        np.all(
            (scores >= 0.0)
            & (scores <= 1.0)
        ),
        "All prediction scores within valid range",
    )

    return logits, scores, targets, indices


def safe_divide(numerator, denominator):

    if denominator == 0:

        return 0.0

    return float(
        numerator / denominator
    )


def classification_metrics(
    targets,
    scores,
    threshold,
):

    valid = targets != -1

    labels = targets[valid]

    predictions = (
        scores[valid] >= threshold
    )

    tp = int(np.sum(
        (labels == 1) & predictions
    ))

    fp = int(np.sum(
        (labels == 0) & predictions
    ))

    tn = int(np.sum(
        (labels == 0) & ~predictions
    ))

    fn = int(np.sum(
        (labels == 1) & ~predictions
    ))

    precision = safe_divide(
        tp,
        tp + fp,
    )

    recall = safe_divide(
        tp,
        tp + fn,
    )

    specificity = safe_divide(
        tn,
        tn + fp,
    )

    f1 = safe_divide(
        2 * precision * recall,
        precision + recall,
    )

    return {
        "threshold": float(threshold),
        "true_positive": tp,
        "false_positive": fp,
        "true_negative": tn,
        "false_negative": fn,
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "f1": f1,
        "false_positive_rate": safe_divide(
            fp,
            fp + tn,
        ),
        "false_negative_rate": safe_divide(
            fn,
            fn + tp,
        ),
        "predicted_positive": tp + fp,
        "valid_targets": int(valid.sum()),
        "excluded_targets": int((~valid).sum()),
    }


def describe_scores(values):

    values = np.asarray(
        values,
        dtype=np.float64,
    )

    if values.size == 0:

        raise ValueError(
            "Cannot describe empty score distribution"
        )

    return {
        "count": int(values.size),
        "minimum": float(values.min()),
        "maximum": float(values.max()),
        "mean": float(values.mean()),
        "standard_deviation": float(values.std()),
        "percentile_01": float(
            np.percentile(values, 1)
        ),
        "percentile_05": float(
            np.percentile(values, 5)
        ),
        "percentile_25": float(
            np.percentile(values, 25)
        ),
        "median": float(
            np.percentile(values, 50)
        ),
        "percentile_75": float(
            np.percentile(values, 75)
        ),
        "percentile_95": float(
            np.percentile(values, 95)
        ),
        "percentile_99": float(
            np.percentile(values, 99)
        ),
    }


def analyze_target(targets, scores):

    valid = targets != -1

    valid_targets = targets[valid]

    valid_scores = scores[valid]

    positive_scores = valid_scores[
        valid_targets == 1
    ]

    negative_scores = valid_scores[
        valid_targets == 0
    ]

    require(
        positive_scores.size > 0
        and negative_scores.size > 0,
        "Both classification classes available",
    )

    threshold_results = [
        classification_metrics(
            targets,
            scores,
            threshold,
        )
        for threshold in THRESHOLDS
    ]

    for result in threshold_results:

        require_counts = (
            result["true_positive"]
            + result["false_positive"]
            + result["true_negative"]
            + result["false_negative"]
        )

        if require_counts != valid_targets.size:

            raise AssertionError(
                "Confusion matrix accounting failed"
            )

    for previous, current in zip(
        threshold_results,
        threshold_results[1:],
    ):

        if (
            current["true_positive"]
            > previous["true_positive"]
            or current["false_positive"]
            > previous["false_positive"]
        ):

            raise AssertionError(
                "Threshold monotonicity check failed"
            )

    baseline = classification_metrics(
        targets,
        scores,
        DEFAULT_THRESHOLD,
    )

    return {
        "positive_windows": int(
            positive_scores.size
        ),
        "negative_windows": int(
            negative_scores.size
        ),
        "excluded_windows": int(
            (~valid).sum()
        ),
        "positive_prevalence": float(
            positive_scores.size
            / valid_targets.size
        ),
        "positive_score_statistics": (
            describe_scores(positive_scores)
        ),
        "negative_score_statistics": (
            describe_scores(negative_scores)
        ),
        "roc_auc": float(
            roc_auc_score(
                valid_targets,
                valid_scores,
            )
        ),
        "average_precision": float(
            average_precision_score(
                valid_targets,
                valid_scores,
            )
        ),
        "default_threshold_metrics": baseline,
        "threshold_sweep": threshold_results,
    }


def configure_plots():

    plt.style.use("dark_background")

    plt.rcParams.update({
        "figure.facecolor": "#101827",
        "axes.facecolor": "#101827",
        "axes.edgecolor": "#64748b",
        "axes.labelcolor": "#e2e8f0",
        "text.color": "#e2e8f0",
        "xtick.color": "#cbd5e1",
        "ytick.color": "#cbd5e1",
        "grid.color": "#334155",
        "grid.alpha": 0.45,
        "font.size": 10,
        "figure.dpi": 140,
    })


def save_figure(fig, filename):

    path = PLOT_DIR / filename

    fig.savefig(
        path,
        dpi=160,
        bbox_inches="tight",
    )

    plt.close(fig)

    require(
        path.exists()
        and path.stat().st_size > 0,
        f"Generated {filename}",
    )

    return filename


def plot_score_distributions(
    targets,
    scores,
):

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(16, 5),
    )

    bins = np.linspace(
        0,
        1,
        41,
    )

    for index, ax in enumerate(axes):

        labels = targets[:, index]

        values = scores[:, index]

        negative = values[labels == 0]

        positive = values[labels == 1]

        ax.hist(
            negative,
            bins=bins,
            weights=np.full(
                negative.size,
                1.0 / negative.size,
            ),
            alpha=0.65,
            color="#38bdf8",
            label="Negative windows",
        )

        ax.hist(
            positive,
            bins=bins,
            weights=np.full(
                positive.size,
                1.0 / positive.size,
            ),
            alpha=0.65,
            color="#fb923c",
            label="Positive windows",
        )

        ax.axvline(
            DEFAULT_THRESHOLD,
            color="#f8fafc",
            linestyle="--",
            label="Current threshold",
        )

        ax.set_title(
            TARGET_DISPLAY_NAMES[index]
        )

        ax.set_xlabel(
            "Prediction score"
        )

        ax.set_ylabel(
            "Fraction within class"
        )

        ax.set_xlim(0, 1)

        ax.grid(True)

        ax.legend(fontsize=8)

    fig.suptitle(
        "DriveSense | Validation Score Distributions",
        fontsize=16,
    )

    fig.tight_layout()

    return save_figure(
        fig,
        "01_score_distributions.png",
    )


def plot_precision_recall(
    targets,
    scores,
    analysis,
):

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(16, 5),
    )

    for index, ax in enumerate(axes):

        valid = targets[:, index] != -1

        labels = targets[valid, index]

        values = scores[valid, index]

        precision, recall, _ = (
            precision_recall_curve(
                labels,
                values,
            )
        )

        result = analysis[
            PREDICTION_TARGETS[index]
        ]

        ax.plot(
            recall,
            precision,
            color="#38bdf8",
            linewidth=2,
            label=(
                f"AP = "
                f"{result['average_precision']:.3f}"
            ),
        )

        ax.axhline(
            result["positive_prevalence"],
            linestyle="--",
            color="#94a3b8",
            label="Prevalence baseline",
        )

        baseline = result[
            "default_threshold_metrics"
        ]

        ax.scatter(
            baseline["recall"],
            baseline["precision"],
            color="#fb923c",
            s=55,
            label="Threshold 0.50",
            zorder=5,
        )

        ax.set_title(
            TARGET_DISPLAY_NAMES[index]
        )

        ax.set_xlabel("Recall")

        ax.set_ylabel("Precision")

        ax.set_xlim(0, 1.02)

        ax.set_ylim(0, 1.02)

        ax.grid(True)

        ax.legend(fontsize=8)

    fig.suptitle(
        "DriveSense | Precision-Recall Curves",
        fontsize=16,
    )

    fig.tight_layout()

    return save_figure(
        fig,
        "02_precision_recall_curves.png",
    )


def plot_roc_curves(
    targets,
    scores,
    analysis,
):

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(16, 5),
    )

    for index, ax in enumerate(axes):

        valid = targets[:, index] != -1

        labels = targets[valid, index]

        values = scores[valid, index]

        fpr, tpr, _ = roc_curve(
            labels,
            values,
        )

        result = analysis[
            PREDICTION_TARGETS[index]
        ]

        ax.plot(
            fpr,
            tpr,
            color="#22c55e",
            linewidth=2,
            label=(
                f"AUC = "
                f"{result['roc_auc']:.3f}"
            ),
        )

        ax.plot(
            [0, 1],
            [0, 1],
            linestyle="--",
            color="#94a3b8",
            label="Random ranking",
        )

        baseline = result[
            "default_threshold_metrics"
        ]

        ax.scatter(
            baseline["false_positive_rate"],
            baseline["recall"],
            color="#fb923c",
            s=55,
            label="Threshold 0.50",
            zorder=5,
        )

        ax.set_title(
            TARGET_DISPLAY_NAMES[index]
        )

        ax.set_xlabel(
            "False positive rate"
        )

        ax.set_ylabel(
            "True positive rate"
        )

        ax.set_xlim(0, 1.02)

        ax.set_ylim(0, 1.02)

        ax.grid(True)

        ax.legend(fontsize=8)

    fig.suptitle(
        "DriveSense | ROC Curves",
        fontsize=16,
    )

    fig.tight_layout()

    return save_figure(
        fig,
        "03_roc_curves.png",
    )


def plot_threshold_performance(analysis):

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(16, 5),
    )

    for index, ax in enumerate(axes):

        rows = analysis[
            PREDICTION_TARGETS[index]
        ]["threshold_sweep"]

        thresholds = [
            row["threshold"]
            for row in rows
        ]

        for metric, color, label in (
            ("precision", "#38bdf8", "Precision"),
            ("recall", "#22c55e", "Recall"),
            ("f1", "#fb923c", "F1"),
            (
                "false_positive_rate",
                "#f87171",
                "False positive rate",
            ),
        ):

            ax.plot(
                thresholds,
                [
                    row[metric]
                    for row in rows
                ],
                marker=".",
                color=color,
                label=label,
            )

        ax.axvline(
            DEFAULT_THRESHOLD,
            linestyle="--",
            color="#f8fafc",
            alpha=0.7,
        )

        ax.set_title(
            TARGET_DISPLAY_NAMES[index]
        )

        ax.set_xlabel(
            "Classification threshold"
        )

        ax.set_ylabel(
            "Metric value"
        )

        ax.set_xlim(0.1, 1.0)

        ax.set_ylim(0, 1.02)

        ax.grid(True)

        ax.legend(fontsize=8)

    fig.suptitle(
        "DriveSense | Threshold Sensitivity",
        fontsize=16,
    )

    fig.tight_layout()

    return save_figure(
        fig,
        "04_threshold_performance.png",
    )


def plot_confusion_matrices(analysis):

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(15, 5),
    )

    for index, ax in enumerate(axes):

        result = analysis[
            PREDICTION_TARGETS[index]
        ]["default_threshold_metrics"]

        matrix = np.array([
            [
                result["true_negative"],
                result["false_positive"],
            ],
            [
                result["false_negative"],
                result["true_positive"],
            ],
        ])

        normalized = (
            matrix
            / matrix.sum(
                axis=1,
                keepdims=True,
            )
        )

        ax.imshow(
            normalized,
            cmap="Blues",
            vmin=0,
            vmax=1,
        )

        for row in range(2):

            for column in range(2):

                value = normalized[
                    row,
                    column,
                ]

                ax.text(
                    column,
                    row,
                    (
                        f"{matrix[row, column]:,}\n"
                        f"{value:.1%}"
                    ),
                    ha="center",
                    va="center",
                    color=(
                        "white"
                        if value > 0.55
                        else "#0f172a"
                    ),
                    fontsize=13,
                )

        ax.set_xticks(
            [0, 1],
            ["Negative", "Positive"],
        )

        ax.set_yticks(
            [0, 1],
            ["Negative", "Positive"],
        )

        ax.set_xlabel(
            "Predicted class"
        )

        ax.set_ylabel(
            "Actual class"
        )

        ax.set_title(
            TARGET_DISPLAY_NAMES[index]
        )

    fig.suptitle(
        "DriveSense | Confusion Matrices at 0.50",
        fontsize=16,
    )

    fig.tight_layout()

    return save_figure(
        fig,
        "05_confusion_matrices.png",
    )


def plot_false_positive_counts(analysis):

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(16, 5),
    )

    for index, ax in enumerate(axes):

        rows = analysis[
            PREDICTION_TARGETS[index]
        ]["threshold_sweep"]

        thresholds = [
            row["threshold"]
            for row in rows
        ]

        ax.plot(
            thresholds,
            [
                row["false_positive"]
                for row in rows
            ],
            color="#f87171",
            marker=".",
            label="False positive windows",
        )

        ax.plot(
            thresholds,
            [
                row["true_positive"]
                for row in rows
            ],
            color="#22c55e",
            marker=".",
            label="True positive windows",
        )

        ax.axvline(
            DEFAULT_THRESHOLD,
            color="#f8fafc",
            linestyle="--",
            alpha=0.7,
        )

        ax.set_title(
            TARGET_DISPLAY_NAMES[index]
        )

        ax.set_xlabel(
            "Classification threshold"
        )

        ax.set_ylabel(
            "Window count"
        )

        ax.set_yscale(
            "symlog",
            linthresh=10,
        )

        ax.grid(True)

        ax.legend(fontsize=8)

    fig.suptitle(
        "DriveSense | True and False Positive Counts",
        fontsize=16,
    )

    fig.tight_layout()

    return save_figure(
        fig,
        "06_false_positive_counts.png",
    )


def run_metric_unit_tests():

    targets = np.array(
        [1, 1, 0, 0, -1],
        dtype=np.int8,
    )

    scores = np.array(
        [0.9, 0.4, 0.8, 0.1, 0.99],
        dtype=np.float32,
    )

    result = classification_metrics(
        targets,
        scores,
        0.5,
    )

    require(
        result["true_positive"] == 1
        and result["false_positive"] == 1
        and result["true_negative"] == 1
        and result["false_negative"] == 1,
        "Confusion matrix unit test passed",
    )

    require(
        result["excluded_targets"] == 1
        and result["valid_targets"] == 4,
        "Excluded label masking unit test passed",
    )

    require(
        result["precision"] == 0.5
        and result["recall"] == 0.5
        and result["f1"] == 0.5,
        "Classification metric unit test passed",
    )

    boundary = classification_metrics(
        np.array([1, 0]),
        np.array([0.5, 0.5]),
        0.5,
    )

    require(
        boundary["true_positive"] == 1
        and boundary["false_positive"] == 1,
        "Inclusive threshold boundary verified",
    )

    empty = classification_metrics(
        targets,
        scores,
        1.0,
    )

    require(
        empty["predicted_positive"] == 0
        and empty["precision"] == 0.0,
        "Zero-positive prediction handling verified",
    )


def print_target_analysis(name, result):

    print()
    print("=" * 88)
    print(name.upper())
    print("=" * 88)

    print(
        f"Positive windows: "
        f"{result['positive_windows']:,}"
    )

    print(
        f"Negative windows: "
        f"{result['negative_windows']:,}"
    )

    print(
        f"Excluded windows: "
        f"{result['excluded_windows']:,}"
    )

    print(
        f"Positive prevalence: "
        f"{result['positive_prevalence']:.4%}"
    )

    print(
        f"ROC-AUC: "
        f"{result['roc_auc']:.6f}"
    )

    print(
        f"Average precision: "
        f"{result['average_precision']:.6f}"
    )

    print()
    print("SCORE DISTRIBUTIONS")
    print("-" * 65)

    print(
        f"{'Statistic':<24}"
        f"{'Positive':>15}"
        f"{'Negative':>15}"
    )

    positive = result[
        "positive_score_statistics"
    ]

    negative = result[
        "negative_score_statistics"
    ]

    for key in (
        "minimum",
        "percentile_05",
        "percentile_25",
        "median",
        "mean",
        "percentile_75",
        "percentile_95",
        "percentile_99",
        "maximum",
    ):

        print(
            f"{key:<24}"
            f"{positive[key]:>15.6f}"
            f"{negative[key]:>15.6f}"
        )

    print()
    print("THRESHOLD SENSITIVITY")
    print("-" * 88)

    print(
        f"{'Threshold':>10}"
        f"{'Precision':>12}"
        f"{'Recall':>10}"
        f"{'F1':>10}"
        f"{'FPR':>10}"
        f"{'TP':>8}"
        f"{'FP':>8}"
        f"{'FN':>8}"
    )

    for row in result["threshold_sweep"]:

        print(
            f"{row['threshold']:>10.3f}"
            f"{row['precision']:>12.2%}"
            f"{row['recall']:>10.2%}"
            f"{row['f1']:>10.2%}"
            f"{row['false_positive_rate']:>10.2%}"
            f"{row['true_positive']:>8,}"
            f"{row['false_positive']:>8,}"
            f"{row['false_negative']:>8,}"
        )


def main():

    started = time.perf_counter()

    print("=" * 88)
    print("DRIVESENSE V1 - PREDICTION SCORE ANALYSIS")
    print("=" * 88)

    dataset_hash, training_report = (
        verify_evaluation_inputs()
    )

    protected_paths = (
        NORMALIZED_PATH,
        BEST_CHECKPOINT_PATH,
        checksum_path(BEST_CHECKPOINT_PATH),
        LATEST_CHECKPOINT_PATH,
        checksum_path(LATEST_CHECKPOINT_PATH),
        TRAINING_REPORT_PATH,
    )

    original_hashes = {
        str(path): calculate_sha256(path)
        for path in protected_paths
    }

    print()
    print("METRIC UNIT TESTS")
    print("-" * 65)

    run_metric_unit_tests()

    print()
    print("RESTORING BEST TRAINED MODEL")
    print("-" * 65)

    checkpoint = load_checkpoint(
        BEST_CHECKPOINT_PATH,
        dataset_hash,
    )

    require(
        checkpoint["experimental"] is False,
        "Permanent checkpoint loaded",
    )

    require(
        checkpoint["epoch"]
        == training_report["best_epoch"],
        "Best checkpoint epoch verified",
    )

    device = torch.device("cpu")

    model, _ = restore_model(
        checkpoint,
        device=device,
        restore_optimizer=False,
    )

    require(
        not model.training,
        "Model is in inference mode",
    )

    initial_parameters = {
        name: parameter.detach().clone()
        for name, parameter
        in model.named_parameters()
    }

    data = load_normalized_arrays()

    validation_dataset = DriveSenseDataset(
        data,
        "validation",
    )

    del data

    require(
        len(validation_dataset) == 37732,
        "Expected validation window count verified",
    )

    require(
        len(set(
            validation_dataset.session_ids.tolist()
        )) == 300,
        "Expected validation session count verified",
    )

    require(
        np.array_equal(
            validation_dataset.constant_feature_mask,
            checkpoint["preprocessing"][
                "constant_feature_mask"
            ].numpy(),
        ),
        "Checkpoint feature mask matches validation data",
    )

    loader = create_data_loader(
        validation_dataset,
        seed=RANDOM_SEED,
    )

    loss_function = MaskedWeightedBCELoss(
        checkpoint["positive_weights"]
    ).to(device)

    reproduced = evaluate_validation(
        model,
        loader,
        loss_function,
        device,
    )

    require(
        math.isclose(
            reproduced["validation_loss"],
            checkpoint["validation_metrics"][
                "validation_loss"
            ],
            rel_tol=1e-7,
            abs_tol=1e-8,
        ),
        "Saved validation loss reproduced",
    )

    require(
        reproduced["metrics"]
        == checkpoint["validation_metrics"]["metrics"],
        "Saved validation metrics reproduced",
    )

    print()
    print("EXTRACTING VALIDATION PREDICTIONS")
    print("-" * 65)

    logits, scores, targets, indices = (
        collect_predictions(
            model,
            loader,
        )
    )

    analysis = {}

    for index, name in enumerate(
        PREDICTION_TARGETS
    ):

        analysis[name] = analyze_target(
            targets[:, index],
            scores[:, index],
        )

        print_target_analysis(
            name,
            analysis[name],
        )

    macro_auc = float(np.mean([
        result["roc_auc"]
        for result in analysis.values()
    ]))

    macro_ap = float(np.mean([
        result["average_precision"]
        for result in analysis.values()
    ]))

    macro_f1 = float(np.mean([
        result["default_threshold_metrics"]["f1"]
        for result in analysis.values()
    ]))

    expected_macro = reproduced[
        "metrics"
    ]["macro"]

    for name, actual in (
        ("roc_auc", macro_auc),
        ("average_precision", macro_ap),
        ("f1", macro_f1),
    ):

        require(
            math.isclose(
                actual,
                expected_macro[name],
                rel_tol=1e-7,
                abs_tol=1e-8,
            ),
            f"Independent macro {name} reproduced",
        )

    PLOT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    configure_plots()

    print()
    print("GENERATING EVALUATION FIGURES")
    print("-" * 65)

    plots = [
        plot_score_distributions(
            targets,
            scores,
        ),
        plot_precision_recall(
            targets,
            scores,
            analysis,
        ),
        plot_roc_curves(
            targets,
            scores,
            analysis,
        ),
        plot_threshold_performance(
            analysis,
        ),
        plot_confusion_matrices(
            analysis,
        ),
        plot_false_positive_counts(
            analysis,
        ),
    ]

    temporary_predictions = (
        PREDICTION_PATH.with_suffix(".tmp.npz")
    )

    np.savez_compressed(
        temporary_predictions,
        logits=logits,
        scores=scores,
        targets=targets,
        row_indices=indices,
        session_ids=validation_dataset.session_ids,
        window_starts=validation_dataset.window_starts,
        window_ends=validation_dataset.window_ends,
        prediction_targets=np.asarray(
            PREDICTION_TARGETS,
            dtype=str,
        ),
        partition=np.asarray("validation"),
        dataset_fingerprint=np.asarray(
            dataset_hash
        ),
        checkpoint_fingerprint=np.asarray(
            original_hashes[
                str(BEST_CHECKPOINT_PATH)
            ]
        ),
        evaluation_version=np.asarray(
            EVALUATION_VERSION
        ),
    )

    temporary_predictions.replace(
        PREDICTION_PATH
    )

    with np.load(
        PREDICTION_PATH,
        allow_pickle=False,
    ) as saved:

        for name, expected in (
            ("logits", logits),
            ("scores", scores),
            ("targets", targets),
            ("row_indices", indices),
            (
                "session_ids",
                validation_dataset.session_ids,
            ),
            (
                "window_starts",
                validation_dataset.window_starts,
            ),
            (
                "window_ends",
                validation_dataset.window_ends,
            ),
        ):

            require(
                np.array_equal(
                    saved[name],
                    expected,
                ),
                f"Saved prediction {name} verified",
            )

    require(
        all(
            torch.equal(
                parameter,
                initial_parameters[name],
            )
            for name, parameter
            in model.named_parameters()
        ),
        "Model parameters remain unchanged",
    )

    require(
        all(
            parameter.grad is None
            for parameter in model.parameters()
        ),
        "No gradient calculations performed",
    )

    final_hashes = {
        str(path): calculate_sha256(path)
        for path in protected_paths
    }

    require(
        original_hashes == final_hashes,
        "All protected training artifacts unchanged",
    )

    total_tp = sum(
        result["default_threshold_metrics"][
            "true_positive"
        ]
        for result in analysis.values()
    )

    total_fp = sum(
        result["default_threshold_metrics"][
            "false_positive"
        ]
        for result in analysis.values()
    )

    total_fn = sum(
        result["default_threshold_metrics"][
            "false_negative"
        ]
        for result in analysis.values()
    )

    elapsed = time.perf_counter() - started

    report = {
        "validation_stage": "19.7.1",
        "prediction_score_analysis": "passed",
        "evaluation_version": EVALUATION_VERSION,
        **expected_versions(),
        "normalized_dataset_fingerprint": dataset_hash,
        "checkpoint_fingerprint": original_hashes[
            str(BEST_CHECKPOINT_PATH)
        ],
        "checkpoint_epoch": checkpoint["epoch"],
        "evaluation_partition": "validation",
        "validation_windows": len(validation_dataset),
        "validation_sessions": 300,
        "prediction_targets": list(PREDICTION_TARGETS),
        "prediction_shape": list(scores.shape),
        "prediction_score_count": int(scores.size),
        "default_threshold": DEFAULT_THRESHOLD,
        "thresholds_evaluated": list(THRESHOLDS),
        "target_analysis": analysis,
        "macro_roc_auc": macro_auc,
        "macro_average_precision": macro_ap,
        "macro_f1": macro_f1,
        "default_threshold_totals": {
            "true_positive": total_tp,
            "false_positive": total_fp,
            "false_negative": total_fn,
            "micro_precision": safe_divide(
                total_tp,
                total_tp + total_fp,
            ),
            "micro_recall": safe_divide(
                total_tp,
                total_tp + total_fn,
            ),
        },
        "prediction_artifact": {
            "filename": PREDICTION_PATH.name,
            "sha256": calculate_sha256(
                PREDICTION_PATH
            ),
            "bytes": PREDICTION_PATH.stat().st_size,
        },
        "generated_plots": plots,
        "metric_unit_tests_passed": True,
        "prediction_coverage_verified": True,
        "prediction_alignment_verified": True,
        "checkpoint_metrics_reproduced": True,
        "model_parameters_unchanged": True,
        "training_artifacts_unchanged": True,
        "optimizer_steps": 0,
        "threshold_optimization_performed": False,
        "test_model_evaluation_performed": False,
        "real_vehicle_validation_performed": False,
        "ready_for_threshold_optimization": True,
        "execution_time_seconds": round(elapsed, 3),
        "limitations": [
            "Evaluation uses synthetic validation sessions",
            "Validation data previously used for checkpoint selection",
            "Overlapping windows are not independent",
            "Weighted sigmoid scores are not calibrated probabilities",
            "Threshold sweep is exploratory",
            "No operational warning thresholds selected",
            "Window false positives are not independent warning events",
            "False alarms per driving hour not evaluated",
            "Prediction lead time not evaluated",
            "Independent test predictions remain unevaluated",
            "Real vehicle performance remains unknown",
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

    print()
    print("=" * 88)
    print("PREDICTION SCORE ANALYSIS SUMMARY")
    print("=" * 88)

    print(
        f"Checkpoint epoch: "
        f"{checkpoint['epoch']}"
    )

    print(
        f"Validation windows: "
        f"{len(validation_dataset):,}"
    )

    print("Validation sessions: 300")

    print(
        f"Prediction scores: "
        f"{scores.size:,}"
    )

    print(
        f"Thresholds per target: "
        f"{len(THRESHOLDS)}"
    )

    print(
        f"Total threshold evaluations: "
        f"{len(THRESHOLDS) * len(PREDICTION_TARGETS)}"
    )

    print(
        f"Macro ROC-AUC: "
        f"{macro_auc:.4%}"
    )

    print(
        f"Macro average precision: "
        f"{macro_ap:.4%}"
    )

    print(
        f"Macro F1 at default threshold: "
        f"{macro_f1:.4%}"
    )

    print()
    print("DEFAULT THRESHOLD TOTALS")

    print(
        f"True positive windows: "
        f"{total_tp:,}"
    )

    print(
        f"False positive windows: "
        f"{total_fp:,}"
    )

    print(
        f"False negative windows: "
        f"{total_fn:,}"
    )

    print(
        f"Micro precision: "
        f"{safe_divide(total_tp, total_tp + total_fp):.4%}"
    )

    print(
        f"Micro recall: "
        f"{safe_divide(total_tp, total_tp + total_fn):.4%}"
    )

    print()
    print(
        f"Generated figures: "
        f"{len(plots)}"
    )

    print(
        f"Prediction artifact: "
        f"{PREDICTION_PATH}"
    )

    print(
        f"Evaluation report: "
        f"{REPORT_PATH}"
    )

    print(
        f"Plot directory: "
        f"{PLOT_DIR}"
    )

    print(
        f"Execution time: "
        f"{elapsed:.2f}s"
    )

    print()
    print("Model parameters modified: NO")
    print("Checkpoint modifications: NONE")
    print("Optimizer steps: 0")
    print("Operational thresholds selected: NO")
    print("Test predictions evaluated: NO")
    print("Original dataset modifications: NONE")
    print("Production database writes: NONE")

    print()
    print("=" * 88)
    print("ALL PREDICTION SCORE ANALYSIS TESTS PASSED")
    print("READY FOR STAGE 19.7.2 - THRESHOLD OPTIMIZATION")
    print("=" * 88)


if __name__ == "__main__":
    main()
