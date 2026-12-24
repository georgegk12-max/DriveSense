
"""
DriveSense V1
Stage 19.5.2 - Masked Weighted Binary Cross-Entropy

Independent binary prediction targets with:
    0 = Negative
    1 = Positive
   -1 = Excluded

Positive class weights are derived exclusively from
the validated training partition.

No model training or optimizer updates.
"""

import json
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ai.config import (
    DATASET_VERSION,
    MODEL_VERSION,
    PREDICTION_TARGETS,
    REPORT_DIR,
)

from ai.temporal_features import FEATURE_VERSION

from ai.build_features import (
    PARTITION_CODES,
    EXPECTED_COUNTS,
)

from ai.normalize_features import (
    NORMALIZED_PATH,
    NORMALIZATION_VERSION,
)

from ai.model import (
    create_model,
    INPUT_SIZE,
    OUTPUT_SIZE,
    ARCHITECTURE_VERSION,
    REPORT_PATH as ARCHITECTURE_REPORT_PATH,
)

from ai.validate_dataset import (
    require,
    calculate_sha256,
)


LOSS_VERSION = "1.0.0"

AUDIT_REPORT_PATH = (
    REPORT_DIR / "final_feature_audit.json"
)

REPORT_PATH = (
    REPORT_DIR / "loss_validation.json"
)


def load_training_class_weights():
    """
    Independently derive positive class weights
    from training labels only.

    Positive weight = negative count / positive count.
    """

    require(
        AUDIT_REPORT_PATH.exists(),
        "Final feature audit report exists",
    )

    require(
        ARCHITECTURE_REPORT_PATH.exists(),
        "Model architecture report exists",
    )

    require(
        NORMALIZED_PATH.exists(),
        "Normalized dataset exists",
    )

    with AUDIT_REPORT_PATH.open(
        "r", encoding="utf-8"
    ) as file:
        audit = json.load(file)

    with ARCHITECTURE_REPORT_PATH.open(
        "r", encoding="utf-8"
    ) as file:
        architecture = json.load(file)

    require(
        audit["feature_audit"] == "passed",
        "Final feature audit passed",
    )

    require(
        audit["ready_for_model_development"] is True,
        "Dataset approved for model development",
    )

    require(
        architecture["architecture_validation"]
        == "passed",
        "Model architecture validation passed",
    )

    require(
        architecture["architecture_version"]
        == ARCHITECTURE_VERSION
        and architecture["model_version"]
        == MODEL_VERSION,
        "Model architecture versions match",
    )

    require(
        audit["dataset_version"] == DATASET_VERSION
        and audit["feature_version"] == FEATURE_VERSION
        and audit["normalization_version"]
        == NORMALIZATION_VERSION,
        "Dataset artifact versions match",
    )

    dataset_hash = calculate_sha256(
        NORMALIZED_PATH
    )

    require(
        dataset_hash
        == audit["fingerprints"]["normalized_fingerprint"],
        "Normalized dataset fingerprint verified",
    )

    with np.load(
        NORMALIZED_PATH,
        allow_pickle=False,
    ) as archive:

        partition_codes = archive["partition_codes"]

        training_mask = (
            partition_codes
            == PARTITION_CODES["train"]
        )

        training_targets = archive["y"][
            training_mask
        ]

        target_names = tuple(
            archive["target_names"]
        )

    require(
        target_names == PREDICTION_TARGETS,
        "Prediction target ordering verified",
    )

    require(
        training_targets.shape
        == (
            EXPECTED_COUNTS["train"],
            OUTPUT_SIZE,
        ),
        "Only expected training labels selected",
    )

    require(
        np.isin(
            training_targets,
            [-1, 0, 1],
        ).all(),
        "Training label values are valid",
    )

    weights = []
    statistics = {}

    for index, target in enumerate(
        PREDICTION_TARGETS
    ):

        values = training_targets[:, index]

        positive = int(
            np.sum(values == 1)
        )

        negative = int(
            np.sum(values == 0)
        )

        excluded = int(
            np.sum(values == -1)
        )

        require(
            positive > 0 and negative > 0,
            f"{target}: both classes available",
        )

        require(
            positive + negative + excluded
            == len(training_targets),
            f"{target}: label accounting verified",
        )

        weight = negative / positive

        previous = audit["training_targets"][target]

        require(
            positive == previous["positive"]
            and negative == previous["negative"]
            and excluded == previous["excluded"],
            f"{target}: counts match final feature audit",
        )

        require(
            np.isclose(
                weight,
                previous["candidate_positive_weight"],
                rtol=1e-10,
                atol=1e-10,
            ),
            f"{target}: class weight verified",
        )

        weights.append(weight)

        statistics[target] = {
            "positive": positive,
            "negative": negative,
            "excluded": excluded,
            "positive_weight": weight,
            "positive_rate_pct": (
                100.0 * positive
                / (positive + negative)
            ),
        }

    weights = torch.tensor(
        weights,
        dtype=torch.float32,
    )

    require(
        weights.shape == (OUTPUT_SIZE,),
        "Exactly three positive class weights",
    )

    require(
        torch.isfinite(weights).all().item()
        and torch.all(weights > 0).item(),
        "Class weights are finite and positive",
    )

    return weights, statistics, dataset_hash


class MaskedWeightedBCELoss(nn.Module):
    """
    Masked weighted binary cross-entropy.

    Reduction:
        Sum of valid weighted losses divided by
        the number of valid target elements.

    Excluded targets contribute zero loss
    and zero gradient.
    """

    def __init__(self, positive_weights):

        super().__init__()

        weights = torch.as_tensor(
            positive_weights,
            dtype=torch.float32,
        ).detach().clone()

        if weights.shape != (OUTPUT_SIZE,):
            raise ValueError(
                f"Expected {OUTPUT_SIZE} class weights"
            )

        if not torch.isfinite(weights).all().item():
            raise ValueError(
                "Class weights must be finite"
            )

        if not torch.all(weights > 0).item():
            raise ValueError(
                "Class weights must be positive"
            )

        # A registered buffer moves with loss.to(device)
        # but is not a trainable parameter.
        self.register_buffer(
            "positive_weights",
            weights,
        )

    def forward(self, logits, targets):

        if logits.ndim != 2:
            raise ValueError(
                "Logits must be a two-dimensional matrix"
            )

        if logits.shape != targets.shape:
            raise ValueError(
                "Logits and targets must have identical shapes"
            )

        if logits.shape[1] != OUTPUT_SIZE:
            raise ValueError(
                f"Expected {OUTPUT_SIZE} prediction outputs"
            )

        if logits.shape[0] == 0:
            raise ValueError(
                "Empty batches are not supported"
            )

        if not logits.is_floating_point():
            raise ValueError(
                "Logits must use a floating-point dtype"
            )

        if logits.device != targets.device:
            raise ValueError(
                "Logits and targets must use the same device"
            )

        if logits.device != self.positive_weights.device:
            raise ValueError(
                "Move the loss function to the model device"
            )

        if not torch.isfinite(logits).all().item():
            raise ValueError(
                "Logits contain non-finite values"
            )

        allowed = (
            (targets == -1)
            | (targets == 0)
            | (targets == 1)
        )

        if not allowed.all().item():
            raise ValueError(
                "Targets must contain only -1, 0 or 1"
            )

        valid_mask = targets != -1

        valid_count = valid_mask.sum()

        if valid_count.item() == 0:
            raise ValueError(
                "Batch contains no valid prediction targets"
            )

        # BCE requires binary targets.
        # Replace excluded labels before computing BCE.
        safe_targets = torch.where(
            valid_mask,
            targets,
            torch.zeros_like(targets),
        ).to(dtype=logits.dtype)

        # Replace excluded logits as well.
        # This ensures zero gradient at masked positions.
        safe_logits = torch.where(
            valid_mask,
            logits,
            torch.zeros_like(logits),
        )

        weights = self.positive_weights.to(
            dtype=logits.dtype
        )

        element_losses = (
            F.binary_cross_entropy_with_logits(
                safe_logits,
                safe_targets,
                pos_weight=weights,
                reduction="none",
            )
        )

        masked_losses = torch.where(
            valid_mask,
            element_losses,
            torch.zeros_like(element_losses),
        )

        loss = (
            masked_losses.sum()
            / valid_count
        )

        if not torch.isfinite(loss).item():
            raise FloatingPointError(
                "Calculated loss is not finite"
            )

        return loss


def expect_rejection(function, description):
    """Confirm invalid inputs are rejected."""

    try:
        function()

    except (ValueError, FloatingPointError):
        rejected = True

    else:
        rejected = False

    require(rejected, description)


def run_loss_tests(weights):

    unit_loss = MaskedWeightedBCELoss(
        torch.ones(OUTPUT_SIZE)
    )

    weighted_loss = MaskedWeightedBCELoss(
        weights
    )

    print()
    print("STANDARD BCE EQUIVALENCE")
    print("-" * 65)

    logits = torch.tensor(
        [
            [0.2, -1.0, 2.0],
            [-0.4, 1.5, -2.0],
        ],
        dtype=torch.float32,
    )

    targets = torch.tensor(
        [
            [1, 0, 1],
            [0, 1, 0],
        ],
        dtype=torch.int8,
    )

    actual = unit_loss(
        logits,
        targets,
    )

    expected = F.binary_cross_entropy_with_logits(
        logits,
        targets.float(),
    )

    require(
        torch.allclose(actual, expected),
        "Unweighted loss matches standard PyTorch BCE",
    )

    actual = weighted_loss(
        logits,
        targets,
    )

    expected = F.binary_cross_entropy_with_logits(
        logits,
        targets.float(),
        pos_weight=weights,
    )

    require(
        torch.allclose(actual, expected),
        "Weighted loss matches standard weighted BCE",
    )

    print()
    print("MASKING VALIDATION")
    print("-" * 65)

    masked_logits = torch.tensor(
        [
            [0.5, -1.0, 2.0],
            [-0.5, 1.0, -2.0],
        ],
        dtype=torch.float32,
        requires_grad=True,
    )

    masked_targets = torch.tensor(
        [
            [1, -1, 0],
            [-1, 1, -1],
        ],
        dtype=torch.int8,
    )

    valid_mask = masked_targets != -1

    loss = weighted_loss(
        masked_logits,
        masked_targets,
    )

    # Independent scalar calculation.
    manual_terms = []

    for row in range(
        masked_targets.shape[0]
    ):

        for column in range(OUTPUT_SIZE):

            target = int(
                masked_targets[row, column]
            )

            if target == -1:
                continue

            logit = masked_logits[
                row, column
            ].detach()

            if target == 1:

                term = (
                    weights[column]
                    * F.softplus(-logit)
                )

            else:

                term = F.softplus(logit)

            manual_terms.append(term)

    manual_loss = torch.stack(
        manual_terms
    ).mean()

    require(
        torch.allclose(loss, manual_loss),
        "Masked weighted loss matches independent calculation",
    )

    require(
        loss.ndim == 0,
        "Loss returns a scalar",
    )

    require(
        torch.isfinite(loss).item(),
        "Masked loss is finite",
    )

    altered_logits = (
        masked_logits.detach().clone()
    )

    altered_logits[~valid_mask] = 1000000.0

    altered_loss = weighted_loss(
        altered_logits,
        masked_targets,
    )

    require(
        torch.equal(
            loss.detach(),
            altered_loss,
        ),
        "Excluded logits cannot change calculated loss",
    )

    loss.backward()

    require(
        masked_logits.grad is not None,
        "Loss supports backward propagation",
    )

    require(
        torch.isfinite(
            masked_logits.grad
        ).all().item(),
        "Loss gradients are finite",
    )

    require(
        torch.all(
            masked_logits.grad[~valid_mask] == 0
        ).item(),
        "Excluded targets produce exactly zero gradient",
    )

    require(
        torch.all(
            masked_logits.grad[valid_mask] != 0
        ).item(),
        "Valid targets produce learning gradients",
    )

    print()
    print("CLASS WEIGHT VALIDATION")
    print("-" * 65)

    zero_logits = torch.zeros(
        1,
        OUTPUT_SIZE,
    )

    positive_targets = torch.ones(
        1,
        OUTPUT_SIZE,
    )

    negative_targets = torch.zeros(
        1,
        OUTPUT_SIZE,
    )

    positive_unweighted = unit_loss(
        zero_logits,
        positive_targets,
    )

    positive_weighted = weighted_loss(
        zero_logits,
        positive_targets,
    )

    require(
        torch.allclose(
            positive_weighted,
            positive_unweighted * weights.mean(),
        ),
        "Positive losses receive expected class weighting",
    )

    require(
        torch.allclose(
            weighted_loss(
                zero_logits,
                negative_targets,
            ),
            unit_loss(
                zero_logits,
                negative_targets,
            ),
        ),
        "Negative losses remain unweighted",
    )

    for index, target in enumerate(
        PREDICTION_TARGETS
    ):

        isolated_targets = torch.full(
            (1, OUTPUT_SIZE),
            -1,
            dtype=torch.int8,
        )

        isolated_targets[0, index] = 1

        actual = weighted_loss(
            zero_logits,
            isolated_targets,
        )

        expected = (
            torch.log(torch.tensor(2.0))
            * weights[index]
        )

        require(
            torch.allclose(actual, expected),
            f"{target}: independent class weighting",
        )

    require(
        len(
            list(weighted_loss.parameters())
        ) == 0,
        "Class weights are not trainable parameters",
    )

    require(
        "positive_weights"
        in weighted_loss.state_dict(),
        "Class weights are registered model buffers",
    )

    print()
    print("NUMERICAL STABILITY")
    print("-" * 65)

    extreme_logits = torch.tensor(
        [
            [1000.0, -1000.0, 1000.0],
            [-1000.0, 1000.0, -1000.0],
        ],
        requires_grad=True,
    )

    extreme_targets = torch.tensor(
        [
            [0, 1, 0],
            [1, 0, 1],
        ],
        dtype=torch.int8,
    )

    extreme_loss = weighted_loss(
        extreme_logits,
        extreme_targets,
    )

    require(
        torch.isfinite(extreme_loss).item(),
        "Extreme logits produce finite loss",
    )

    extreme_loss.backward()

    require(
        torch.isfinite(
            extreme_logits.grad
        ).all().item(),
        "Extreme logits produce finite gradients",
    )

    correct_logits = torch.tensor(
        [[20.0, -20.0, 20.0]]
    )

    incorrect_logits = -correct_logits

    correct_targets = torch.tensor(
        [[1, 0, 1]]
    )

    require(
        weighted_loss(
            correct_logits,
            correct_targets,
        ).item()
        <
        weighted_loss(
            incorrect_logits,
            correct_targets,
        ).item(),
        "Correct predictions receive lower loss",
    )

    print()
    print("INVALID INPUT VALIDATION")
    print("-" * 65)

    expect_rejection(
        lambda: MaskedWeightedBCELoss(
            [1.0, 2.0]
        ),
        "Incorrect class weight count rejected",
    )

    expect_rejection(
        lambda: MaskedWeightedBCELoss(
            [1.0, 0.0, 1.0]
        ),
        "Zero class weight rejected",
    )

    expect_rejection(
        lambda: MaskedWeightedBCELoss(
            [1.0, -1.0, 1.0]
        ),
        "Negative class weight rejected",
    )

    expect_rejection(
        lambda: MaskedWeightedBCELoss(
            [1.0, float("nan"), 1.0]
        ),
        "Non-finite class weight rejected",
    )

    expect_rejection(
        lambda: weighted_loss(
            torch.zeros(1, OUTPUT_SIZE),
            torch.full(
                (1, OUTPUT_SIZE),
                -1,
            ),
        ),
        "Fully excluded batch rejected",
    )

    expect_rejection(
        lambda: weighted_loss(
            torch.zeros(1, OUTPUT_SIZE),
            torch.tensor([[0, 2, 1]]),
        ),
        "Invalid target label rejected",
    )

    expect_rejection(
        lambda: weighted_loss(
            torch.zeros(1, OUTPUT_SIZE),
            torch.tensor([[0.0, 0.5, 1.0]]),
        ),
        "Nonbinary target rejected",
    )

    expect_rejection(
        lambda: weighted_loss(
            torch.zeros(1, OUTPUT_SIZE),
            torch.tensor(
                [[0.0, float("nan"), 1.0]]
            ),
        ),
        "Non-finite target rejected",
    )

    expect_rejection(
        lambda: weighted_loss(
            torch.tensor(
                [[0.0, float("inf"), 1.0]]
            ),
            torch.zeros(1, OUTPUT_SIZE),
        ),
        "Non-finite logits rejected",
    )

    expect_rejection(
        lambda: weighted_loss(
            torch.zeros(2, OUTPUT_SIZE),
            torch.zeros(1, OUTPUT_SIZE),
        ),
        "Mismatched batch dimensions rejected",
    )

    expect_rejection(
        lambda: weighted_loss(
            torch.zeros(1, OUTPUT_SIZE + 1),
            torch.zeros(1, OUTPUT_SIZE + 1),
        ),
        "Incorrect output count rejected",
    )

    expect_rejection(
        lambda: weighted_loss(
            torch.zeros(OUTPUT_SIZE),
            torch.zeros(OUTPUT_SIZE),
        ),
        "Invalid tensor rank rejected",
    )

    expect_rejection(
        lambda: weighted_loss(
            torch.zeros(0, OUTPUT_SIZE),
            torch.zeros(0, OUTPUT_SIZE),
        ),
        "Empty batch rejected",
    )

    print()
    print("NEURAL NETWORK INTEGRATION")
    print("-" * 65)

    model = create_model()

    original_parameters = [
        parameter.detach().clone()
        for parameter in model.parameters()
    ]

    generator = torch.Generator()

    generator.manual_seed(42)

    features = torch.randn(
        8,
        INPUT_SIZE,
        generator=generator,
    )

    integration_targets = torch.tensor(
        [
            [0, 0, 0],
            [1, 0, 0],
            [0, 1, 0],
            [0, 0, 1],
            [-1, 0, 0],
            [0, -1, 1],
            [1, 0, -1],
            [-1, -1, 0],
        ],
        dtype=torch.int8,
    )

    model.train()

    model.zero_grad(set_to_none=True)

    integration_logits = model(features)

    integration_loss = weighted_loss(
        integration_logits,
        integration_targets,
    )

    require(
        torch.isfinite(
            integration_loss
        ).item(),
        "Neural network produces finite weighted loss",
    )

    integration_loss.backward()

    require(
        all(
            parameter.grad is not None
            for parameter in model.parameters()
        ),
        "Weighted loss propagates through every model layer",
    )

    require(
        all(
            torch.isfinite(
                parameter.grad
            ).all().item()
            for parameter in model.parameters()
        ),
        "All model gradients remain finite",
    )

    require(
        any(
            torch.count_nonzero(
                parameter.grad
            ).item() > 0
            for parameter in model.parameters()
        ),
        "Weighted loss produces nonzero learning gradients",
    )

    require(
        all(
            torch.equal(original, current)
            for original, current in zip(
                original_parameters,
                model.parameters(),
            )
        ),
        "Loss validation did not update model parameters",
    )

    model.zero_grad(set_to_none=True)

    model.eval()

    return {
        "standard_bce_equivalence": True,
        "weighted_bce_equivalence": True,
        "independent_masked_loss_verified": True,
        "excluded_gradient_zero": True,
        "numerical_stability_verified": True,
        "invalid_inputs_rejected": True,
        "model_backward_pass_verified": True,
        "model_parameters_unchanged": True,
        "optimizer_steps": 0,
    }


def main():

    started = time.perf_counter()

    print("=" * 65)
    print("DRIVESENSE MASKED WEIGHTED TRAINING LOSS")
    print("=" * 65)

    print()
    print("TRAINING CLASS WEIGHT DERIVATION")
    print("-" * 65)

    weights, statistics, dataset_hash = (
        load_training_class_weights()
    )

    test_results = run_loss_tests(weights)

    require(
        calculate_sha256(NORMALIZED_PATH)
        == dataset_hash,
        "Normalized dataset remains unchanged",
    )

    elapsed = time.perf_counter() - started

    report = {
        "validation_stage": "19.5.2",
        "loss_validation": "passed",
        "loss_version": LOSS_VERSION,
        "dataset_version": DATASET_VERSION,
        "feature_version": FEATURE_VERSION,
        "normalization_version": NORMALIZATION_VERSION,
        "model_version": MODEL_VERSION,
        "architecture_version": ARCHITECTURE_VERSION,
        "loss_type": (
            "masked_weighted_binary_cross_entropy_with_logits"
        ),
        "reduction": "mean_over_valid_target_elements",
        "excluded_label": -1,
        "negative_label": 0,
        "positive_label": 1,
        "weighting_partition": "train",
        "weighting_method": "negative_count / positive_count",
        "training_windows": EXPECTED_COUNTS["train"],
        "prediction_targets": list(PREDICTION_TARGETS),
        "positive_weights": weights.tolist(),
        "training_target_statistics": statistics,
        "normalized_dataset_fingerprint": dataset_hash,
        "validation_device": "cpu",
        "test_results": test_results,
        "model_training_started": False,
        "optimizer_steps": 0,
        "execution_time_seconds": round(elapsed, 3),
        "limitations": [
            "Class weights are initial training candidates",
            "Weighted sigmoid scores are not calibrated probabilities",
            "Training performance has not been evaluated",
            "Global valid-element reduction selected",
            "Fully excluded batches must be skipped by training pipeline",
            "Runtime tensor validation may introduce GPU synchronization overhead",
            "CUDA validation not performed yet",
            "Real vehicle validation not performed",
        ],
    }

    temporary_report = REPORT_PATH.with_suffix(
        ".tmp"
    )

    with temporary_report.open(
        "w", encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=4,
            allow_nan=False,
        )

    temporary_report.replace(REPORT_PATH)

    print()
    print("=" * 65)
    print("MASKED WEIGHTED LOSS SUMMARY")
    print("=" * 65)

    print()
    print("TRAINING CLASS WEIGHTS")

    for target in PREDICTION_TARGETS:

        stats = statistics[target]

        print()
        print(target)
        print(f"  Positive: {stats['positive']:,}")
        print(f"  Negative: {stats['negative']:,}")
        print(f"  Excluded: {stats['excluded']:,}")
        print(
            f"  Positive weight: "
            f"{stats['positive_weight']:.4f}"
        )

    print()
    print("Loss: Masked weighted BCE with logits")
    print("Reduction: Mean over valid target elements")
    print("Excluded target contribution: ZERO")
    print("Excluded target gradient: ZERO")
    print("Positive weights trainable: NO")
    print("Class weights fitted on: TRAIN ONLY")
    print("CPU backward propagation: PASSED")

    print()
    print(f"Execution time: {elapsed:.2f}s")
    print(f"Loss validation report: {REPORT_PATH}")

    print()
    print("Optimizer steps: 0")
    print("Model training: NOT STARTED")
    print("Validation labels used for weighting: NO")
    print("Test labels used for weighting: NO")
    print("Original dataset modifications: NONE")
    print("Production database writes: NONE")

    print()
    print("=" * 65)
    print("ALL MASKED WEIGHTED LOSS TESTS PASSED")
    print("=" * 65)


if __name__ == "__main__":
    main()
