
"""
DriveSense V1
Stage 19.6.1 - Neural Network Training Engine

Implements:
    - Reproducible training initialization
    - Complete training epochs
    - Adam optimization
    - Valid-target-weighted epoch loss accounting
    - CPU and CUDA training benchmarks
    - Gradient and parameter validation
    - Training partition isolation

This stage performs disposable one-epoch training
experiments. Production checkpoint management and
early stopping will be implemented in later stages.
"""

import json
import math
import random
import time

import numpy as np
import torch

from ai.config import (
    DATASET_VERSION,
    MODEL_VERSION,
    RANDOM_SEED,
    BATCH_SIZE,
    LEARNING_RATE,
    MAX_EPOCHS,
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

from ai.validate_model import (
    REPORT_PATH as INTEGRATION_REPORT_PATH,
    verify_integration_inputs,
)

from ai.validate_dataset import (
    require,
    calculate_sha256,
)


TRAINING_ENGINE_VERSION = "1.0.0"

REPORT_PATH = (
    REPORT_DIR / "training_engine_validation.json"
)

PROGRESS_INTERVAL = 100


def configure_reproducibility(
    seed=RANDOM_SEED,
):
    """
    Configure reproducible random initialization.

    Exact reproducibility across different hardware
    and PyTorch versions is not guaranteed.
    """

    random.seed(seed)

    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():

        torch.cuda.manual_seed_all(seed)

    torch.set_float32_matmul_precision(
        "highest"
    )


def synchronize(device):

    if device.type == "cuda":

        torch.cuda.synchronize(device)


def verify_training_inputs():

    dataset_hash, loader_report = (
        verify_integration_inputs()
    )

    require(
        INTEGRATION_REPORT_PATH.exists(),
        "Model integration report exists",
    )

    with INTEGRATION_REPORT_PATH.open(
        "r",
        encoding="utf-8",
    ) as file:

        report = json.load(file)

    require(
        report["integration_validation"]
        == "passed",
        "CPU and CUDA integration validation passed",
    )

    require(
        report["ready_for_model_training"]
        is True,
        "Model approved for training development",
    )

    expected_versions = {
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
        "Training dataset fingerprint verified",
    )

    require(
        report["production_optimizer_steps"] == 0,
        "Previous validation used disposable models only",
    )

    require(
        report["cuda_transfer_validation"] is True,
        "CUDA transfer validation verified",
    )

    require(
        report["constant_feature_masking"] is True,
        "Constant feature masking verified",
    )

    require(
        loader_report[
            "test_loader_included_by_default"
        ] is False,
        "Test partition excluded from training",
    )

    return dataset_hash, loader_report


def create_optimizer(model):

    return torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
    )


def validate_gradients(model):

    squared_norm = 0.0

    for name, parameter in (
        model.named_parameters()
    ):

        if parameter.grad is None:

            raise RuntimeError(
                f"Missing gradient: {name}"
            )

        gradient = parameter.grad.detach()

        if not torch.isfinite(
            gradient
        ).all().item():

            raise FloatingPointError(
                f"Non-finite gradient: {name}"
            )

        squared_norm += (
            gradient.double()
            .square()
            .sum()
            .item()
        )

    return math.sqrt(
        squared_norm
    )


def validate_parameters(model):

    for name, parameter in (
        model.named_parameters()
    ):

        if not torch.isfinite(
            parameter
        ).all().item():

            raise FloatingPointError(
                f"Non-finite parameter: {name}"
            )


def train_one_epoch(
    model,
    loader,
    loss_function,
    optimizer,
    device,
    epoch_number,
    progress_interval=PROGRESS_INTERVAL,
):
    """
    Train one complete epoch.

    Epoch loss is calculated using the total weighted
    loss numerator divided by the total number of
    valid target elements.

    This avoids incorrectly giving a small final
    batch the same weight as a full batch.
    """

    if loader.dataset.partition != "train":

        raise ValueError(
            "Training requires the training partition"
        )

    if loader.drop_last:

        raise ValueError(
            "Training must preserve final partial batches"
        )

    model.train()

    total_loss_numerator = 0.0

    total_valid_targets = 0

    total_excluded_targets = 0

    processed_windows = 0

    optimizer_steps = 0

    skipped_batches = 0

    gradient_norm_sum = 0.0

    maximum_gradient_norm = 0.0

    minimum_batch_loss = float("inf")

    maximum_batch_loss = 0.0

    observed_indices = []

    positive_counts = torch.zeros(
        len(PREDICTION_TARGETS),
        dtype=torch.int64,
    )

    negative_counts = torch.zeros(
        len(PREDICTION_TARGETS),
        dtype=torch.int64,
    )

    excluded_counts = torch.zeros(
        len(PREDICTION_TARGETS),
        dtype=torch.int64,
    )

    synchronize(device)

    started = time.perf_counter()

    for batch_number, batch in enumerate(
        loader,
        start=1,
    ):

        cpu_features, cpu_targets, row_indices = (
            batch
        )

        batch_size = cpu_features.shape[0]

        valid_count = int(
            (cpu_targets != -1)
            .sum()
            .item()
        )

        excluded_count = int(
            (cpu_targets == -1)
            .sum()
            .item()
        )

        positive_counts += (
            (cpu_targets == 1)
            .sum(dim=0)
        )

        negative_counts += (
            (cpu_targets == 0)
            .sum(dim=0)
        )

        excluded_counts += (
            (cpu_targets == -1)
            .sum(dim=0)
        )

        processed_windows += batch_size

        total_excluded_targets += (
            excluded_count
        )

        observed_indices.append(
            row_indices.numpy().copy()
        )

        # Defensive handling for future datasets.
        # The current validated dataset has at least
        # one valid target per observation.

        if valid_count == 0:

            skipped_batches += 1

            continue

        features, targets, _ = (
            move_batch_to_device(
                batch,
                device,
                non_blocking=(
                    device.type == "cuda"
                ),
            )
        )

        optimizer.zero_grad(
            set_to_none=True
        )

        logits = model(features)

        loss = loss_function(
            logits,
            targets,
        )

        loss.backward()

        gradient_norm = (
            validate_gradients(model)
        )

        if not math.isfinite(
            gradient_norm
        ):

            raise FloatingPointError(
                "Non-finite global gradient norm"
            )

        optimizer.step()

        validate_parameters(model)

        loss_value = loss.detach().item()

        total_loss_numerator += (
            loss_value * valid_count
        )

        total_valid_targets += valid_count

        optimizer_steps += 1

        gradient_norm_sum += gradient_norm

        maximum_gradient_norm = max(
            maximum_gradient_norm,
            gradient_norm,
        )

        minimum_batch_loss = min(
            minimum_batch_loss,
            loss_value,
        )

        maximum_batch_loss = max(
            maximum_batch_loss,
            loss_value,
        )

        if (
            progress_interval > 0
            and (
                batch_number
                % progress_interval == 0
                or batch_number == len(loader)
            )
        ):

            running_loss = (
                total_loss_numerator
                / total_valid_targets
            )

            print(
                f"Epoch {epoch_number:03d} | "
                f"Batch {batch_number:04d}"
                f"/{len(loader):04d} | "
                f"Loss: {loss_value:.6f} | "
                f"Running loss: {running_loss:.6f}"
            )

    synchronize(device)

    elapsed = (
        time.perf_counter() - started
    )

    if total_valid_targets == 0:

        raise RuntimeError(
            "Epoch contains no valid targets"
        )

    if optimizer_steps == 0:

        raise RuntimeError(
            "Epoch performed no optimizer updates"
        )

    observed_indices = np.concatenate(
        observed_indices
    )

    expected_indices = (
        loader.dataset.row_indices.numpy()
    )

    require(
        processed_windows == len(loader.dataset),
        "Complete training epoch coverage",
    )

    require(
        np.array_equal(
            np.sort(observed_indices),
            expected_indices,
        ),
        "Every training row processed exactly once",
    )

    require(
        optimizer_steps + skipped_batches
        == len(loader),
        "All training batches accounted for",
    )

    require(
        total_valid_targets
        + total_excluded_targets
        == processed_windows
        * len(PREDICTION_TARGETS),
        "All target elements accounted for",
    )

    require(
        int(
            positive_counts.sum().item()
            + negative_counts.sum().item()
        )
        == total_valid_targets,
        "Positive and negative target counts verified",
    )

    require(
        int(excluded_counts.sum().item())
        == total_excluded_targets,
        "Excluded target counts verified",
    )

    epoch_loss = (
        total_loss_numerator
        / total_valid_targets
    )

    require(
        math.isfinite(epoch_loss),
        "Epoch loss is finite",
    )

    target_statistics = {}

    for index, target in enumerate(
        PREDICTION_TARGETS
    ):

        target_statistics[target] = {
            "positive": int(
                positive_counts[index].item()
            ),
            "negative": int(
                negative_counts[index].item()
            ),
            "excluded": int(
                excluded_counts[index].item()
            ),
        }

    return {
        "epoch": epoch_number,
        "device": str(device),
        "training_loss": epoch_loss,
        "minimum_batch_loss": minimum_batch_loss,
        "maximum_batch_loss": maximum_batch_loss,
        "processed_windows": processed_windows,
        "valid_targets": total_valid_targets,
        "excluded_targets": total_excluded_targets,
        "optimizer_steps": optimizer_steps,
        "skipped_batches": skipped_batches,
        "mean_gradient_norm": (
            gradient_norm_sum
            / optimizer_steps
        ),
        "maximum_gradient_norm": (
            maximum_gradient_norm
        ),
        "target_statistics": target_statistics,
        "elapsed_seconds": elapsed,
        "windows_per_second": (
            processed_windows / elapsed
        ),
    }


@torch.inference_mode()
def evaluate_training_loss(
    model,
    loader,
    loss_function,
    device,
):
    """
    Evaluate the complete training partition
    without updating model parameters.

    This is a training diagnostic, not a measure
    of validation or test generalization.
    """

    if loader.dataset.partition != "train":

        raise ValueError(
            "This diagnostic requires training data"
        )

    previous_mode = model.training

    model.eval()

    total_numerator = 0.0

    total_valid_targets = 0

    processed_windows = 0

    try:

        for batch in loader:

            _, cpu_targets, _ = batch

            valid_count = int(
                (cpu_targets != -1)
                .sum()
                .item()
            )

            processed_windows += (
                cpu_targets.shape[0]
            )

            if valid_count == 0:

                continue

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

            loss = loss_function(
                logits,
                targets,
            )

            total_numerator += (
                loss.item() * valid_count
            )

            total_valid_targets += (
                valid_count
            )

    finally:

        model.train(previous_mode)

    if total_valid_targets == 0:

        raise RuntimeError(
            "No valid training targets"
        )

    require(
        processed_windows == len(loader.dataset),
        "Training loss diagnostic covered every window",
    )

    result = (
        total_numerator
        / total_valid_targets
    )

    require(
        math.isfinite(result),
        "Full training partition loss is finite",
    )

    return result


def run_device_experiment(
    dataset,
    weights,
    device,
    expected_statistics,
):

    print()
    print("=" * 65)

    print(
        f"ONE-EPOCH TRAINING EXPERIMENT: "
        f"{device.type.upper()}"
    )

    print("=" * 65)

    configure_reproducibility()

    model = create_model().to(device)

    loss_function = (
        MaskedWeightedBCELoss(weights)
        .to(device)
    )

    optimizer = create_optimizer(model)

    initial_parameters = {
        name: parameter.detach().clone()
        for name, parameter
        in model.named_parameters()
    }

    training_loader = create_data_loader(
        dataset,
        batch_size=BATCH_SIZE,
        seed=RANDOM_SEED,
        pin_memory=(
            device.type == "cuda"
        ),
    )

    diagnostic_loader = create_data_loader(
        dataset,
        batch_size=BATCH_SIZE,
        seed=RANDOM_SEED + 100,
        pin_memory=(
            device.type == "cuda"
        ),
    )

    print()
    print("INITIAL TRAINING LOSS")

    initial_loss = evaluate_training_loss(
        model,
        diagnostic_loader,
        loss_function,
        device,
    )

    print(
        f"Initial loss: {initial_loss:.6f}"
    )

    print()
    print("TRAINING EPOCH")
    print("-" * 65)

    if device.type == "cuda":

        torch.cuda.reset_peak_memory_stats(
            device
        )

    result = train_one_epoch(
        model=model,
        loader=training_loader,
        loss_function=loss_function,
        optimizer=optimizer,
        device=device,
        epoch_number=1,
    )

    if device.type == "cuda":

        result["peak_cuda_allocated_bytes"] = int(
            torch.cuda.max_memory_allocated(
                device
            )
        )

        result["peak_cuda_reserved_bytes"] = int(
            torch.cuda.max_memory_reserved(
                device
            )
        )

    print()
    print("FINAL TRAINING LOSS")

    final_loss = evaluate_training_loss(
        model,
        diagnostic_loader,
        loss_function,
        device,
    )

    changed_parameters = 0

    maximum_parameter_change = 0.0

    for name, parameter in (
        model.named_parameters()
    ):

        difference = (
            parameter.detach()
            - initial_parameters[name]
        ).abs()

        changed_parameters += int(
            torch.count_nonzero(
                difference
            ).item()
        )

        maximum_parameter_change = max(
            maximum_parameter_change,
            difference.max().item(),
        )

    require(
        changed_parameters > 0,
        "Training successfully updated model parameters",
    )

    require(
        result["optimizer_steps"]
        == len(training_loader),
        "Expected optimizer update count verified",
    )

    require(
        result["skipped_batches"] == 0,
        "No training batches skipped",
    )

    for target in PREDICTION_TARGETS:

        actual = result[
            "target_statistics"
        ][target]

        expected = expected_statistics[
            target
        ]

        require(
            all(
                actual[name] == expected[name]
                for name in (
                    "positive",
                    "negative",
                    "excluded",
                )
            ),
            f"{target}: epoch label counts verified",
        )

    constant_mask = torch.from_numpy(
        dataset.constant_feature_mask
    ).to(device)

    require(
        torch.equal(
            model.network[0].weight[
                :, constant_mask
            ].detach(),
            initial_parameters[
                "network.0.weight"
            ][:, constant_mask],
        ),
        "Masked feature connections remain unchanged",
    )

    require(
        final_loss < initial_loss,
        "Full training partition loss decreased",
    )

    loss_reduction_pct = (
        100.0
        * (initial_loss - final_loss)
        / initial_loss
    )

    result.update({
        "initial_training_evaluation_loss": (
            initial_loss
        ),
        "final_training_evaluation_loss": (
            final_loss
        ),
        "training_loss_reduction_pct": (
            loss_reduction_pct
        ),
        "changed_parameters": changed_parameters,
        "maximum_parameter_change": (
            maximum_parameter_change
        ),
        "checkpoint_saved": False,
    })

    print()
    print("EXPERIMENT SUMMARY")

    print(
        f"Initial evaluation loss: "
        f"{initial_loss:.6f}"
    )

    print(
        f"Final evaluation loss: "
        f"{final_loss:.6f}"
    )

    print(
        f"Loss reduction: "
        f"{loss_reduction_pct:.2f}%"
    )

    print(
        f"Changed parameters: "
        f"{changed_parameters:,}"
    )

    print(
        f"Optimizer updates: "
        f"{result['optimizer_steps']:,}"
    )

    print(
        f"Epoch duration: "
        f"{result['elapsed_seconds']:.3f}s"
    )

    print(
        f"Throughput: "
        f"{result['windows_per_second']:,.2f} windows/s"
    )

    print(
        f"Maximum gradient norm: "
        f"{result['maximum_gradient_norm']:.6f}"
    )

    # The model and optimizer are intentionally
    # discarded after the experiment.

    return result


def main():

    started = time.perf_counter()

    print("=" * 65)
    print("DRIVESENSE NEURAL NETWORK TRAINING ENGINE")
    print("=" * 65)

    dataset_hash, loader_report = (
        verify_training_inputs()
    )

    configure_reproducibility()

    print()
    print("PREPARING TRAINING DATA")
    print("-" * 65)

    data = load_normalized_arrays()

    training_dataset = DriveSenseDataset(
        data,
        "train",
    )

    require(
        training_dataset.constant_feature_mask.tolist()
        == loader_report["constant_feature_mask"],
        "Training constant mask matches validation",
    )

    del data

    weights, target_statistics, weight_hash = (
        load_training_class_weights()
    )

    require(
        weight_hash == dataset_hash,
        "Training class weights reference verified dataset",
    )

    require(
        training_dataset.partition == "train",
        "Training partition selected",
    )

    print()
    print("TRAINING CONFIGURATION")
    print("-" * 65)

    print(
        f"Training windows: "
        f"{len(training_dataset):,}"
    )

    print(f"Batch size: {BATCH_SIZE}")

    print(f"Learning rate: {LEARNING_RATE}")

    print("Optimizer: Adam")

    print(
        f"Configured maximum future epochs: "
        f"{MAX_EPOCHS}"
    )

    print(
        f"Configured future early stopping patience: "
        f"{EARLY_STOPPING_PATIENCE}"
    )

    print(
        f"CPU threads: "
        f"{torch.get_num_threads()}"
    )

    print(
        f"CUDA available: "
        f"{torch.cuda.is_available()}"
    )

    cpu_result = run_device_experiment(
        training_dataset,
        weights,
        torch.device("cpu"),
        target_statistics,
    )

    results = {
        "cpu": cpu_result,
    }

    if torch.cuda.is_available():

        cuda_result = run_device_experiment(
            training_dataset,
            weights,
            torch.device("cuda:0"),
            target_statistics,
        )

        results["cuda"] = cuda_result

    recommended_device = min(
        results,
        key=lambda name: (
            results[name]["elapsed_seconds"]
        ),
    )

    require(
        calculate_sha256(NORMALIZED_PATH)
        == dataset_hash,
        "Normalized dataset remains unchanged",
    )

    elapsed = time.perf_counter() - started

    total_optimizer_steps = sum(
        result["optimizer_steps"]
        for result in results.values()
    )

    report = {
        "validation_stage": "19.6.1",
        "training_engine_validation": "passed",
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
        "batch_size": BATCH_SIZE,
        "optimizer": "Adam",
        "learning_rate": LEARNING_RATE,
        "training_windows": len(training_dataset),
        "configured_max_epochs": MAX_EPOCHS,
        "configured_early_stopping_patience": (
            EARLY_STOPPING_PATIENCE
        ),
        "positive_weights": weights.tolist(),
        "prediction_targets": list(
            PREDICTION_TARGETS
        ),
        "constant_feature_mask": (
            training_dataset
            .constant_feature_mask
            .tolist()
        ),
        "epoch_loss_reduction": (
            "weighted_loss_sum_over_valid_targets"
        ),
        "device_experiments": results,
        "recommended_training_device": (
            recommended_device
        ),
        "device_selection_method": (
            "lowest_measured_complete_training_epoch_time"
        ),
        "disposable_optimizer_steps": (
            total_optimizer_steps
        ),
        "production_optimizer_steps": 0,
        "production_model_training_started": False,
        "production_checkpoint_saved": False,
        "validation_model_evaluation_performed": False,
        "test_model_evaluation_performed": False,
        "early_stopping_implemented": False,
        "checkpoint_management_implemented": False,
        "execution_time_seconds": round(
            elapsed,
            3,
        ),
        "limitations": [
            "Only one training epoch per device",
            "Disposable models are not saved",
            "Training loss reduction does not establish generalization",
            "Device selection is based on a single measured epoch",
            "Runtime gradient checks introduce synchronization overhead",
            "Exact cross-device training reproducibility is not guaranteed",
            "Early stopping not implemented yet",
            "Validation metrics not implemented yet",
            "Test predictions not evaluated",
            "Real vehicle validation not performed",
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
    print("=" * 65)
    print("TRAINING ENGINE VALIDATION SUMMARY")
    print("=" * 65)

    for name, result in results.items():

        print()
        print(name.upper())

        print(
            f"  Initial loss: "
            f"{result['initial_training_evaluation_loss']:.6f}"
        )

        print(
            f"  Final loss: "
            f"{result['final_training_evaluation_loss']:.6f}"
        )

        print(
            f"  Loss reduction: "
            f"{result['training_loss_reduction_pct']:.2f}%"
        )

        print(
            f"  Training windows: "
            f"{result['processed_windows']:,}"
        )

        print(
            f"  Optimizer updates: "
            f"{result['optimizer_steps']:,}"
        )

        print(
            f"  Epoch time: "
            f"{result['elapsed_seconds']:.3f}s"
        )

        print(
            f"  Throughput: "
            f"{result['windows_per_second']:,.2f} windows/s"
        )

    if "cuda" in results:

        ratio = (
            results["cuda"]["windows_per_second"]
            / results["cpu"]["windows_per_second"]
        )

        print()
        print(
            f"CUDA/CPU training throughput ratio: "
            f"{ratio:.3f}x"
        )

    print()
    print(
        f"Recommended training device: "
        f"{recommended_device.upper()}"
    )

    print(
        f"Disposable optimizer steps: "
        f"{total_optimizer_steps:,}"
    )

    print(
        f"Total execution time: "
        f"{elapsed:.2f}s"
    )

    print(
        f"Training engine report: "
        f"{REPORT_PATH}"
    )

    print()
    print("Complete training epoch: VERIFIED")
    print("Gradient validation: PASSED")
    print("Parameter updates: VERIFIED")
    print("Target accounting: VERIFIED")
    print("Training partition isolation: VERIFIED")
    print("Production optimizer steps: 0")
    print("Production model checkpoint: NOT SAVED")
    print("Validation predictions: NOT EVALUATED")
    print("Test predictions: NOT EVALUATED")
    print("Original dataset modifications: NONE")
    print("Production database writes: NONE")

    print()
    print("=" * 65)
    print("ALL TRAINING ENGINE TESTS PASSED")
    print("READY FOR STAGE 19.6.2")
    print("=" * 65)


if __name__ == "__main__":
    main()
