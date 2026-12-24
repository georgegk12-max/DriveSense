
"""
DriveSense V1
Stage 19.6.4 - Full Model Training

Implements:
    - Permanent neural network training
    - Validation after every epoch
    - Early stopping
    - Best and latest checkpoint preservation
    - Training history reporting
    - Final checkpoint restoration verification

The test partition remains reserved for Stage 19.7.
"""

import argparse
import json
import math
import time

import numpy as np
import torch

from ai.config import (
    RANDOM_SEED,
    BATCH_SIZE,
    LEARNING_RATE,
    MAX_EPOCHS,
    EARLY_STOPPING_PATIENCE,
    PREDICTION_TARGETS,
    REPORT_DIR,
)

from ai.normalize_features import (
    NORMALIZED_PATH,
)

from ai.model import (
    create_model,
    EXPECTED_PARAMETER_COUNT,
)

from ai.loss import (
    MaskedWeightedBCELoss,
    load_training_class_weights,
)

from ai.data_loader import (
    DriveSenseDataset,
    create_data_loader,
    load_normalized_arrays,
)

from ai.train import (
    configure_reproducibility,
    create_optimizer,
    train_one_epoch,
)

from ai.validation import (
    EarlyStopping,
    evaluate_validation,
    print_validation_metrics,
    DEFAULT_THRESHOLD,
    MINIMUM_IMPROVEMENT,
)

from ai.checkpoint import (
    expected_versions,
    verify_checkpoint_inputs,
    load_preprocessing_metadata,
    build_checkpoint,
    save_checkpoint,
    load_checkpoint,
    restore_model,
    restore_early_stopping,
    restore_random_states,
    checksum_path,
    BEST_CHECKPOINT_PATH,
    LATEST_CHECKPOINT_PATH,
    REPORT_PATH as CHECKPOINT_REPORT_PATH,
)

from ai.validate_dataset import (
    require,
    calculate_sha256,
)


FULL_TRAINING_VERSION = "1.0.0"

REPORT_PATH = (
    REPORT_DIR / "full_training_report.json"
)

PROGRESS_PATH = (
    REPORT_DIR / "full_training_progress.json"
)


def write_json_atomic(path, payload):

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary = path.with_suffix(".tmp")

    with temporary.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            payload,
            file,
            indent=4,
            allow_nan=False,
        )

    temporary.replace(path)


def parse_arguments():

    parser = argparse.ArgumentParser(
        description="Train the DriveSense predictor"
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=MAX_EPOCHS,
        help="Maximum total training epochs",
    )

    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from the latest checkpoint",
    )

    arguments = parser.parse_args()

    if not 1 <= arguments.epochs <= MAX_EPOCHS:

        parser.error(
            f"Epochs must be between 1 and {MAX_EPOCHS}"
        )

    return arguments


def verify_full_training_inputs():

    dataset_hash, loader_report, recommended_device = (
        verify_checkpoint_inputs()
    )

    require(
        CHECKPOINT_REPORT_PATH.exists(),
        "Checkpoint validation report exists",
    )

    with CHECKPOINT_REPORT_PATH.open(
        "r",
        encoding="utf-8",
    ) as file:

        report = json.load(file)

    require(
        report["checkpoint_validation"] == "passed",
        "Checkpoint management validation passed",
    )

    for name, expected in expected_versions().items():

        require(
            report[name] == expected,
            f"Verified {name}",
        )

    require(
        report["normalized_dataset_fingerprint"]
        == dataset_hash,
        "Checkpoint dataset fingerprint matches",
    )

    required_checks = (
        "checkpoint_round_trip_verified",
        "model_state_restoration_verified",
        "optimizer_state_restoration_verified",
        "preprocessing_restoration_verified",
        "early_stopping_restoration_verified",
        "prediction_parity_verified",
        "random_state_restoration_verified",
        "training_continuation_parity_verified",
        "checksum_verification_passed",
        "corruption_rejection_verified",
        "ready_for_full_training",
    )

    for name in required_checks:

        require(
            report[name] is True,
            f"Verified {name}",
        )

    require(
        report["test_model_evaluation_performed"]
        is False,
        "Test partition remains reserved",
    )

    return dataset_hash, loader_report


def protect_existing_checkpoints(resume):

    paths = (
        BEST_CHECKPOINT_PATH,
        checksum_path(BEST_CHECKPOINT_PATH),
        LATEST_CHECKPOINT_PATH,
        checksum_path(LATEST_CHECKPOINT_PATH),
    )

    existing = [
        path
        for path in paths
        if path.exists()
    ]

    if not resume and existing:

        raise FileExistsError(
            "Existing model files detected. "
            "Use --resume to continue training. "
            "Existing checkpoints will not be overwritten "
            "by a fresh training run."
        )

    if resume:

        if not (
            LATEST_CHECKPOINT_PATH.exists()
            and checksum_path(
                LATEST_CHECKPOINT_PATH
            ).exists()
        ):

            raise FileNotFoundError(
                "Resume requires a valid latest checkpoint"
            )


def prepare_datasets(loader_report):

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
        len(training_dataset) == 182154,
        "Expected training window count verified",
    )

    require(
        len(validation_dataset) == 37732,
        "Expected validation window count verified",
    )

    require(
        set(
            training_dataset.session_ids.tolist()
        ).isdisjoint(
            validation_dataset.session_ids.tolist()
        ),
        "Training and validation sessions are isolated",
    )

    require(
        set(
            training_dataset.row_indices.tolist()
        ).isdisjoint(
            validation_dataset.row_indices.tolist()
        ),
        "Training and validation rows are isolated",
    )

    require(
        training_dataset.constant_feature_mask.tolist()
        == loader_report["constant_feature_mask"]
        and validation_dataset.constant_feature_mask.tolist()
        == loader_report["constant_feature_mask"],
        "Constant feature masking verified",
    )

    return training_dataset, validation_dataset


def verify_checkpoint_pair(
    latest,
    best,
):

    require(
        best["epoch"]
        == latest["early_stopping"]["best_epoch"],
        "Best checkpoint epoch matches latest training state",
    )

    require(
        best["epoch"] <= latest["epoch"],
        "Best checkpoint precedes or equals latest checkpoint",
    )

    require(
        best["history"]
        == latest["history"][:best["epoch"]],
        "Best and latest training histories agree",
    )

    require(
        math.isclose(
            best["validation_metrics"]["validation_loss"],
            latest["early_stopping"]["best_loss"],
            rel_tol=0.0,
            abs_tol=1e-12,
        ),
        "Best checkpoint validation loss verified",
    )


def print_epoch_summary(
    epoch,
    maximum_epochs,
    training_result,
    validation_result,
    stopping_result,
    elapsed,
):

    metrics = validation_result["metrics"]["macro"]

    print()
    print("-" * 65)

    print(
        f"EPOCH {epoch}/{maximum_epochs} COMPLETE"
    )

    print(
        f"Training loss:       "
        f"{training_result['training_loss']:.6f}"
    )

    print(
        f"Validation loss:     "
        f"{validation_result['validation_loss']:.6f}"
    )

    print(
        f"Macro precision:     "
        f"{metrics['precision']:.4%}"
    )

    print(
        f"Macro recall:        "
        f"{metrics['recall']:.4%}"
    )

    print(
        f"Macro F1:            "
        f"{metrics['f1']:.4%}"
    )

    print(
        f"Average precision:   "
        f"{metrics['average_precision']:.4%}"
    )

    print(
        f"Macro ROC-AUC:       "
        f"{metrics['roc_auc']:.4%}"
    )

    print(
        f"Best epoch:          "
        f"{stopping_result['best_epoch']}"
    )

    print(
        f"Best loss:           "
        f"{stopping_result['best_loss']:.6f}"
    )

    print(
        f"Patience:            "
        f"{stopping_result['bad_epochs']}"
        f"/{EARLY_STOPPING_PATIENCE}"
    )

    print(
        f"Epoch duration:      "
        f"{elapsed:.2f}s"
    )

    if stopping_result["new_best"]:

        print(
            "NEW BEST MODEL SAVED"
        )

    print("-" * 65)


def main():

    started = time.perf_counter()

    arguments = parse_arguments()

    print("=" * 65)
    print("DRIVESENSE V1 - FULL MODEL TRAINING")
    print("=" * 65)

    protect_existing_checkpoints(
        arguments.resume
    )

    dataset_hash, loader_report = (
        verify_full_training_inputs()
    )

    configure_reproducibility()

    # CPU selected using Stage 19.6.1 benchmark.
    device = torch.device("cpu")

    training_dataset, validation_dataset = (
        prepare_datasets(loader_report)
    )

    preprocessing = load_preprocessing_metadata(
        dataset_hash,
        training_dataset.constant_feature_mask,
    )

    weights, weight_statistics, weight_hash = (
        load_training_class_weights()
    )

    require(
        weight_hash == dataset_hash,
        "Training-only class weights verified",
    )

    training_loader = create_data_loader(
        training_dataset,
        batch_size=BATCH_SIZE,
        seed=RANDOM_SEED,
    )

    validation_loader = create_data_loader(
        validation_dataset,
        batch_size=BATCH_SIZE,
        seed=RANDOM_SEED,
    )

    loss_function = MaskedWeightedBCELoss(
        weights
    ).to(device)

    history = []

    baseline = None

    start_epoch = 1

    if arguments.resume:

        print()
        print("RESTORING EXISTING TRAINING STATE")

        latest = load_checkpoint(
            LATEST_CHECKPOINT_PATH,
            dataset_hash,
        )

        best = load_checkpoint(
            BEST_CHECKPOINT_PATH,
            dataset_hash,
        )

        verify_checkpoint_pair(
            latest,
            best,
        )

        configuration = latest[
            "training_configuration"
        ]

        require(
            configuration["device"] == str(device),
            "Resume device matches checkpoint",
        )

        require(
            configuration["torch_version"]
            == str(torch.__version__),
            "Resume PyTorch version matches",
        )

        require(
            configuration["cpu_threads"]
            == torch.get_num_threads(),
            "Resume CPU thread configuration matches",
        )

        require(
            configuration["float32_matmul_precision"]
            == torch.get_float32_matmul_precision(),
            "Resume numerical precision matches",
        )

        model, optimizer = restore_model(
            latest,
            device=device,
        )

        stopper = restore_early_stopping(
            latest
        )

        history = latest["history"]

        start_epoch = latest["epoch"] + 1

        restore_random_states(
            latest["random_states"],
            training_loader,
        )

        print(
            f"Resuming from epoch {start_epoch}"
        )

    else:

        model = create_model().to(device)

        optimizer = create_optimizer(model)

        stopper = EarlyStopping(
            patience=EARLY_STOPPING_PATIENCE,
            min_delta=MINIMUM_IMPROVEMENT,
        )

        print()
        print("UNTRAINED MODEL BASELINE")

        baseline = evaluate_validation(
            model,
            validation_loader,
            loss_function,
            device,
        )

        print_validation_metrics(
            baseline
        )

    require(
        sum(
            parameter.numel()
            for parameter in model.parameters()
        ) == EXPECTED_PARAMETER_COUNT,
        "Model parameter count verified",
    )

    print()
    print("=" * 65)
    print("TRAINING CONFIGURATION")
    print("=" * 65)

    print(f"Device: {device}")
    print(f"Maximum epochs: {arguments.epochs}")
    print(f"Starting epoch: {start_epoch}")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Learning rate: {LEARNING_RATE}")
    print(f"Training windows: {len(training_dataset):,}")
    print(f"Validation windows: {len(validation_dataset):,}")
    print(f"Batches per epoch: {len(training_loader):,}")
    print(f"Early stopping patience: {EARLY_STOPPING_PATIENCE}")
    print(f"Minimum improvement: {MINIMUM_IMPROVEMENT}")
    print(f"Model parameters: {EXPECTED_PARAMETER_COUNT:,}")
    print(f"Diagnostic threshold: {DEFAULT_THRESHOLD}")
    print(f"Positive weights: {weights.tolist()}")
    print("Test model evaluation: DISABLED")

    stop_reason = "maximum_epochs_reached"

    try:

        if stopper.should_stop:

            stop_reason = "early_stopping"

            print(
                "Checkpoint has already reached early stopping."
            )

        else:

            for epoch in range(
                start_epoch,
                arguments.epochs + 1,
            ):

                epoch_started = time.perf_counter()

                print()
                print("=" * 65)

                print(
                    f"TRAINING EPOCH "
                    f"{epoch}/{arguments.epochs}"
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

                require(
                    training_result["optimizer_steps"]
                    == len(training_loader),
                    "Expected optimizer updates completed",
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

                history.append({
                    "epoch": epoch,
                    "training": training_result,
                    "validation": validation_result,
                    "early_stopping": stopping_result,
                })

                checkpoint = build_checkpoint(
                    model=model,
                    optimizer=optimizer,
                    epoch=epoch,
                    history=history,
                    early_stopping=stopper,
                    dataset_hash=dataset_hash,
                    preprocessing=preprocessing,
                    positive_weights=weights,
                    training_loader=training_loader,
                    experimental=False,
                )

                if stopping_result["new_best"]:

                    save_checkpoint(
                        BEST_CHECKPOINT_PATH,
                        checkpoint,
                    )

                save_checkpoint(
                    LATEST_CHECKPOINT_PATH,
                    checkpoint,
                )

                total_steps = sum(
                    entry["training"]["optimizer_steps"]
                    for entry in history
                )

                progress = {
                    "status": "training",
                    "full_training_version": (
                        FULL_TRAINING_VERSION
                    ),
                    **expected_versions(),
                    "normalized_dataset_fingerprint": (
                        dataset_hash
                    ),
                    "completed_epochs": epoch,
                    "maximum_epochs": arguments.epochs,
                    "best_epoch": stopper.best_epoch,
                    "best_validation_loss": stopper.best_loss,
                    "optimizer_steps": total_steps,
                    "early_stopping": stopper.state_dict(),
                    "history": history,
                    "test_model_evaluation_performed": False,
                }

                write_json_atomic(
                    PROGRESS_PATH,
                    progress,
                )

                print_epoch_summary(
                    epoch,
                    arguments.epochs,
                    training_result,
                    validation_result,
                    stopping_result,
                    time.perf_counter() - epoch_started,
                )

                if stopper.should_stop:

                    stop_reason = "early_stopping"

                    print()
                    print(
                        "EARLY STOPPING TRIGGERED"
                    )

                    break

    except KeyboardInterrupt:

        print()
        print("TRAINING INTERRUPTED")
        print(
            "Only fully saved epochs can be resumed."
        )
        print(
            "Resume verifies checkpoint integrity "
            "and consistency before training."
        )
        print(
            "Use --resume to continue."
        )

        raise SystemExit(130)

    require(
        len(history) > 0,
        "At least one training epoch completed",
    )

    print()
    print("=" * 65)
    print("FINAL CHECKPOINT VERIFICATION")
    print("=" * 65)

    latest = load_checkpoint(
        LATEST_CHECKPOINT_PATH,
        dataset_hash,
    )

    best = load_checkpoint(
        BEST_CHECKPOINT_PATH,
        dataset_hash,
    )

    verify_checkpoint_pair(
        latest,
        best,
    )

    require(
        latest["history"] == history,
        "Latest checkpoint contains complete training history",
    )

    require(
        best["experimental"] is False
        and latest["experimental"] is False,
        "Permanent model checkpoints verified",
    )

    best_model, _ = restore_model(
        best,
        device=device,
        restore_optimizer=False,
    )

    restored_validation = evaluate_validation(
        best_model,
        validation_loader,
        loss_function,
        device,
    )

    require(
        math.isclose(
            restored_validation["validation_loss"],
            best["validation_metrics"]["validation_loss"],
            rel_tol=1e-7,
            abs_tol=1e-8,
        ),
        "Saved best model reproduces validation loss",
    )

    require(
        restored_validation["metrics"]
        == best["validation_metrics"]["metrics"],
        "Saved best model reproduces validation metrics",
    )

    require(
        calculate_sha256(NORMALIZED_PATH)
        == dataset_hash,
        "Normalized dataset remains unchanged",
    )

    total_optimizer_steps = sum(
        entry["training"]["optimizer_steps"]
        for entry in history
    )

    require(
        total_optimizer_steps
        == len(history) * len(training_loader),
        "All permanent optimizer updates accounted for",
    )

    completed_epochs = len(history)

    elapsed = time.perf_counter() - started

    report = {
        "validation_stage": "19.6.4",
        "full_training_version": FULL_TRAINING_VERSION,
        "full_training_status": "completed",
        **expected_versions(),
        "normalized_dataset_fingerprint": dataset_hash,
        "device": str(device),
        "random_seed": RANDOM_SEED,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "maximum_epochs": arguments.epochs,
        "completed_epochs": completed_epochs,
        "stop_reason": stop_reason,
        "resumed_training": arguments.resume,
        "early_stopping": stopper.state_dict(),
        "training_windows": len(training_dataset),
        "validation_windows": len(validation_dataset),
        "training_sessions": len(
            set(training_dataset.session_ids.tolist())
        ),
        "validation_sessions": len(
            set(validation_dataset.session_ids.tolist())
        ),
        "model_parameters": EXPECTED_PARAMETER_COUNT,
        "prediction_targets": list(PREDICTION_TARGETS),
        "positive_weights": weights.tolist(),
        "training_target_statistics": weight_statistics,
        "diagnostic_threshold": DEFAULT_THRESHOLD,
        "checkpoint_selection": "minimum_validation_loss",
        "baseline": baseline,
        "history": history,
        "best_epoch": best["epoch"],
        "best_validation": restored_validation,
        "latest_epoch": latest["epoch"],
        "latest_validation": latest["validation_metrics"],
        "production_optimizer_steps": total_optimizer_steps,
        "training_window_exposures": (
            completed_epochs * len(training_dataset)
        ),
        "production_model_training_started": True,
        "production_checkpoint_saved": True,
        "checkpoint_restoration_verified": True,
        "validation_model_evaluation_performed": True,
        "test_model_evaluation_performed": False,
        "real_vehicle_validation_performed": False,
        "ready_for_model_evaluation": True,
        "checkpoints": {
            "best": {
                "filename": BEST_CHECKPOINT_PATH.name,
                "bytes": BEST_CHECKPOINT_PATH.stat().st_size,
                "sha256": calculate_sha256(
                    BEST_CHECKPOINT_PATH
                ),
            },
            "latest": {
                "filename": LATEST_CHECKPOINT_PATH.name,
                "bytes": LATEST_CHECKPOINT_PATH.stat().st_size,
                "sha256": calculate_sha256(
                    LATEST_CHECKPOINT_PATH
                ),
            },
        },
        "execution_time_seconds": round(elapsed, 3),
        "limitations": [
            "Training and validation datasets are synthetic",
            "Validation sessions share the generator family",
            "Overlapping observation windows are not independent",
            "Classification thresholds are not optimized",
            "Weighted sigmoid scores are not calibrated probabilities",
            "Checkpoint selection uses weighted validation loss",
            "False alarm rates per driving hour are unverified",
            "Independent test predictions remain unevaluated",
            "Real vehicle predictive performance is unknown",
            "Model is not approved for vehicle deployment",
            "Checkpoint and checksum replacements are separate",
            "Interrupted checkpoint replacement may require recovery",
            "Resume requires consistent best and latest checkpoints",
            "Untrained baseline is not retained when resuming",
            "Execution time measures the current invocation only",
        ],
    }

    write_json_atomic(
        REPORT_PATH,
        report,
    )

    write_json_atomic(
        PROGRESS_PATH,
        {
            "status": "completed",
            "completed_epochs": completed_epochs,
            "best_epoch": best["epoch"],
            "stop_reason": stop_reason,
            "report": REPORT_PATH.name,
        },
    )

    print()
    print("=" * 65)
    print("FULL TRAINING SUMMARY")
    print("=" * 65)

    print(f"Device: {device}")
    print(f"Completed epochs: {completed_epochs}")
    print(f"Best epoch: {best['epoch']}")
    print(f"Stop reason: {stop_reason}")

    print(
        f"Best validation loss: "
        f"{restored_validation['validation_loss']:.6f}"
    )

    print(
        f"Final training loss: "
        f"{history[-1]['training']['training_loss']:.6f}"
    )

    if baseline is not None:

        initial_loss = baseline["validation_loss"]

        reduction = (
            100.0
            * (
                initial_loss
                - restored_validation["validation_loss"]
            )
            / initial_loss
        )

        print(
            f"Initial validation loss: "
            f"{initial_loss:.6f}"
        )

        print(
            f"Validation loss reduction: "
            f"{reduction:.2f}%"
        )

    print_validation_metrics(
        restored_validation
    )

    print()
    print(
        f"Permanent optimizer updates: "
        f"{total_optimizer_steps:,}"
    )

    print(
        f"Training window exposures: "
        f"{completed_epochs * len(training_dataset):,}"
    )

    print(
        f"Best checkpoint size: "
        f"{BEST_CHECKPOINT_PATH.stat().st_size / 1024:.2f} KiB"
    )

    print(
        f"Latest checkpoint size: "
        f"{LATEST_CHECKPOINT_PATH.stat().st_size / 1024:.2f} KiB"
    )

    print(
        f"Execution time: {elapsed:.2f}s"
    )

    print()
    print(f"Best model: {BEST_CHECKPOINT_PATH}")
    print(f"Latest model: {LATEST_CHECKPOINT_PATH}")
    print(f"Training report: {REPORT_PATH}")

    print()
    print("Permanent model saved: YES")
    print("Checkpoint integrity: VERIFIED")
    print("Prediction restoration: VERIFIED")
    print("Test predictions evaluated: NO")
    print("Original dataset modifications: NONE")
    print("Production database writes: NONE")
    print("Real vehicle validation: NOT PERFORMED")

    print()
    print("=" * 65)
    print("DRIVESENSE FULL MODEL TRAINING COMPLETE")
    print("STAGE 19.6 COMPLETE")
    print("READY FOR STAGE 19.7 - MODEL EVALUATION")
    print("=" * 65)


if __name__ == "__main__":
    main()
