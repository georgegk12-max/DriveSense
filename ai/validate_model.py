
"""
DriveSense V1
Stage 19.5.4 - CPU and CUDA Integration Validation

Validates the complete model learning pipeline using
training-partition batches and disposable models.

No production model checkpoints are created.
No validation or test predictions are evaluated.
"""

import json
import time

import numpy as np
import torch

from ai.config import (
    DATASET_VERSION,
    MODEL_VERSION,
    RANDOM_SEED,
    BATCH_SIZE,
    LEARNING_RATE,
    PREDICTION_TARGETS,
    REPORT_DIR,
)

from ai.temporal_features import (
    FEATURE_VERSION,
    FEATURE_COUNT,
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
    verify_loader_inputs,
    move_batch_to_device,
    LOADER_VERSION,
    REPORT_PATH as LOADER_REPORT_PATH,
)

from ai.validate_dataset import (
    require,
    calculate_sha256,
)


VALIDATION_VERSION = "1.0.0"

REPORT_PATH = (
    REPORT_DIR / "model_integration_validation.json"
)

BENCHMARK_BATCHES = 32

PARITY_RTOL = 1e-4
PARITY_ATOL = 1e-5

SMOKE_OPTIMIZER_STEPS = 10


def synchronize(device):

    if device.type == "cuda":

        torch.cuda.synchronize(device)


def verify_integration_inputs():

    dataset_hash = verify_loader_inputs()

    require(
        LOADER_REPORT_PATH.exists(),
        "Data loader validation report exists",
    )

    with LOADER_REPORT_PATH.open(
        "r", encoding="utf-8"
    ) as file:

        report = json.load(file)

    require(
        report["data_loader_validation"] == "passed",
        "Data loader validation passed",
    )

    expected_versions = {
        "loader_version": LOADER_VERSION,
        "dataset_version": DATASET_VERSION,
        "feature_version": FEATURE_VERSION,
        "normalization_version": NORMALIZATION_VERSION,
        "model_version": MODEL_VERSION,
        "architecture_version": ARCHITECTURE_VERSION,
        "loss_version": LOSS_VERSION,
    }

    for name, expected in expected_versions.items():

        require(
            report[name] == expected,
            f"Verified {name}",
        )

    require(
        report["normalized_dataset_fingerprint"]
        == dataset_hash,
        "Data loader dataset fingerprint matches",
    )

    require(
        report["constant_feature_masking"] is True,
        "Constant feature masking enabled",
    )

    require(
        report["test_loader_included_by_default"]
        is False,
        "Test loader excluded from training",
    )

    require(
        report["cross_partition_session_overlap"]
        is False,
        "Session partitions remain isolated",
    )

    return dataset_hash, report


def inspect_cuda():

    print()
    print("CUDA ENVIRONMENT")
    print("-" * 65)

    require(
        torch.cuda.is_available(),
        "CUDA acceleration available",
    )

    require(
        torch.cuda.device_count() >= 1,
        "At least one CUDA device detected",
    )

    device = torch.device("cuda:0")

    properties = (
        torch.cuda.get_device_properties(device)
    )

    free_memory, total_memory = (
        torch.cuda.mem_get_info(device)
    )

    information = {
        "device_name": properties.name,
        "device_index": 0,
        "compute_capability": [
            properties.major,
            properties.minor,
        ],
        "total_memory_bytes": int(total_memory),
        "initial_free_memory_bytes": int(free_memory),
        "torch_version": str(torch.__version__),
        "torch_cuda_version": torch.version.cuda,
        "cuda_device_count": torch.cuda.device_count(),
    }

    print(f"GPU: {properties.name}")

    print(
        f"Compute capability: "
        f"{properties.major}.{properties.minor}"
    )

    print(
        f"Total VRAM: "
        f"{total_memory / 1024**3:.2f} GiB"
    )

    print(
        f"Available VRAM: "
        f"{free_memory / 1024**3:.2f} GiB"
    )

    print(
        f"PyTorch: {torch.__version__}"
    )

    print(
        f"PyTorch CUDA: {torch.version.cuda}"
    )

    # Explicitly use full float32 precision for parity tests.
    torch.set_float32_matmul_precision("highest")

    # Verify that a real CUDA operation succeeds.
    probe = torch.tensor(
        [1.0, 2.0, 3.0],
        device=device,
    )

    require(
        probe.device.type == "cuda",
        "CUDA tensor allocation successful",
    )

    require(
        torch.equal(
            (probe * 2).cpu(),
            torch.tensor([2.0, 4.0, 6.0]),
        ),
        "CUDA arithmetic verified",
    )

    return device, information


def validate_training_batch(
    dataset,
    constant_mask,
    cuda_device,
):

    print()
    print("PINNED MEMORY AND DEVICE TRANSFER")
    print("-" * 65)

    loader = create_data_loader(
        dataset,
        batch_size=BATCH_SIZE,
        seed=RANDOM_SEED,
        pin_memory=True,
    )

    batch = next(iter(loader))

    features, targets, indices = batch

    require(
        features.shape == (BATCH_SIZE, INPUT_SIZE),
        "Training batch feature dimensions verified",
    )

    require(
        targets.shape == (BATCH_SIZE, OUTPUT_SIZE),
        "Training batch target dimensions verified",
    )

    require(
        features.dtype == torch.float32,
        "Training features use float32",
    )

    require(
        targets.dtype == torch.int8,
        "Training targets use int8",
    )

    require(
        features.is_pinned(),
        "Feature tensor uses pinned CPU memory",
    )

    require(
        targets.is_pinned(),
        "Target tensor uses pinned CPU memory",
    )

    require(
        torch.all(
            features[:, constant_mask] == 0
        ).item(),
        "Constant features masked before GPU transfer",
    )

    gpu_batch = move_batch_to_device(
        batch,
        cuda_device,
        non_blocking=True,
    )

    synchronize(cuda_device)

    gpu_features, gpu_targets, gpu_indices = (
        gpu_batch
    )

    require(
        gpu_features.device == cuda_device,
        "Feature tensor transferred to CUDA",
    )

    require(
        gpu_targets.device == cuda_device,
        "Target tensor transferred to CUDA",
    )

    require(
        gpu_indices.device.type == "cpu",
        "Global row metadata remains on CPU",
    )

    require(
        gpu_indices is indices,
        "Original row metadata preserved",
    )

    require(
        torch.equal(
            features,
            gpu_features.cpu(),
        ),
        "CPU-to-GPU feature transfer is exact",
    )

    require(
        torch.equal(
            targets,
            gpu_targets.cpu(),
        ),
        "CPU-to-GPU target transfer is exact",
    )

    require(
        torch.all(
            gpu_features[
                :, constant_mask.to(cuda_device)
            ] == 0
        ).item(),
        "Constant features remain masked on CUDA",
    )

    return batch, gpu_batch


def validate_forward_backward_parity(
    cpu_batch,
    gpu_batch,
    weights,
    cuda_device,
):

    print()
    print("CPU AND CUDA NUMERICAL PARITY")
    print("-" * 65)

    cpu_model = create_model()

    gpu_model = create_model().to(
        cuda_device
    )

    cpu_loss_function = (
        MaskedWeightedBCELoss(weights)
    )

    gpu_loss_function = (
        MaskedWeightedBCELoss(weights)
        .to(cuda_device)
    )

    cpu_model.eval()
    gpu_model.eval()

    cpu_features, cpu_targets, _ = (
        cpu_batch
    )

    gpu_features, gpu_targets, _ = (
        gpu_batch
    )

    require(
        all(
            torch.equal(
                cpu_parameter,
                gpu_parameter.cpu(),
            )
            for cpu_parameter, gpu_parameter
            in zip(
                cpu_model.parameters(),
                gpu_model.parameters(),
            )
        ),
        "CPU and GPU models have identical initial weights",
    )

    require(
        gpu_loss_function.positive_weights.device
        == cuda_device,
        "Positive class weights transferred to CUDA",
    )

    # Evaluation mode disables dropout.
    # Gradients remain enabled for backward parity.

    cpu_logits = cpu_model(cpu_features)

    gpu_logits = gpu_model(gpu_features)

    require(
        torch.isfinite(cpu_logits).all().item()
        and torch.isfinite(gpu_logits).all().item(),
        "CPU and GPU logits are finite",
    )

    require(
        torch.allclose(
            cpu_logits,
            gpu_logits.cpu(),
            rtol=PARITY_RTOL,
            atol=PARITY_ATOL,
        ),
        "CPU and GPU forward outputs agree",
    )

    cpu_scores = cpu_model.predict_scores(
        cpu_features
    )

    gpu_scores = gpu_model.predict_scores(
        gpu_features
    )

    require(
        torch.allclose(
            cpu_scores,
            gpu_scores.cpu(),
            rtol=PARITY_RTOL,
            atol=PARITY_ATOL,
        ),
        "CPU and GPU sigmoid scores agree",
    )

    cpu_loss = cpu_loss_function(
        cpu_logits,
        cpu_targets,
    )

    gpu_loss = gpu_loss_function(
        gpu_logits,
        gpu_targets,
    )

    require(
        torch.allclose(
            cpu_loss,
            gpu_loss.cpu(),
            rtol=PARITY_RTOL,
            atol=PARITY_ATOL,
        ),
        "CPU and GPU weighted losses agree",
    )

    cpu_loss.backward()
    gpu_loss.backward()

    maximum_gradient_error = 0.0

    for (
        (cpu_name, cpu_parameter),
        (gpu_name, gpu_parameter),
    ) in zip(
        cpu_model.named_parameters(),
        gpu_model.named_parameters(),
    ):

        require(
            cpu_name == gpu_name,
            f"Parameter ordering verified: {cpu_name}",
        )

        require(
            cpu_parameter.grad is not None
            and gpu_parameter.grad is not None,
            f"Gradients available: {cpu_name}",
        )

        require(
            torch.isfinite(
                cpu_parameter.grad
            ).all().item()
            and torch.isfinite(
                gpu_parameter.grad
            ).all().item(),
            f"Finite CPU/GPU gradients: {cpu_name}",
        )

        cpu_gradient = cpu_parameter.grad

        gpu_gradient = (
            gpu_parameter.grad.cpu()
        )

        require(
            torch.allclose(
                cpu_gradient,
                gpu_gradient,
                rtol=PARITY_RTOL,
                atol=PARITY_ATOL,
            ),
            f"CPU/GPU gradient parity: {cpu_name}",
        )

        error = (
            cpu_gradient - gpu_gradient
        ).abs().max().item()

        maximum_gradient_error = max(
            maximum_gradient_error,
            error,
        )

    maximum_logit_error = (
        cpu_logits.detach()
        - gpu_logits.detach().cpu()
    ).abs().max().item()

    maximum_score_error = (
        cpu_scores
        - gpu_scores.cpu()
    ).abs().max().item()

    loss_error = abs(
        cpu_loss.item()
        - gpu_loss.item()
    )

    return {
        "forward_parity": True,
        "score_parity": True,
        "loss_parity": True,
        "gradient_parity": True,
        "cpu_loss": cpu_loss.item(),
        "gpu_loss": gpu_loss.item(),
        "maximum_logit_absolute_error": (
            maximum_logit_error
        ),
        "maximum_score_absolute_error": (
            maximum_score_error
        ),
        "maximum_gradient_absolute_error": (
            maximum_gradient_error
        ),
        "loss_absolute_error": loss_error,
        "relative_tolerance": PARITY_RTOL,
        "absolute_tolerance": PARITY_ATOL,
    }


def validate_cuda_masking(
    weights,
    cuda_device,
):

    print()
    print("CUDA LOSS MASKING VALIDATION")
    print("-" * 65)

    loss_function = (
        MaskedWeightedBCELoss(weights)
        .to(cuda_device)
    )

    logits = torch.tensor(
        [
            [0.5, -1.0, 2.0],
            [-0.5, 1.0, -2.0],
        ],
        dtype=torch.float32,
        device=cuda_device,
        requires_grad=True,
    )

    targets = torch.tensor(
        [
            [1, -1, 0],
            [-1, 1, -1],
        ],
        dtype=torch.int8,
        device=cuda_device,
    )

    valid_mask = targets != -1

    loss = loss_function(
        logits,
        targets,
    )

    loss.backward()

    require(
        torch.isfinite(loss).item(),
        "CUDA masked loss is finite",
    )

    require(
        torch.isfinite(logits.grad).all().item(),
        "CUDA masked gradients are finite",
    )

    require(
        torch.all(
            logits.grad[~valid_mask] == 0
        ).item(),
        "Excluded CUDA targets produce zero gradient",
    )

    require(
        torch.all(
            logits.grad[valid_mask] != 0
        ).item(),
        "Valid CUDA targets produce learning gradients",
    )

    return True


def validate_optimizer(
    dataset,
    weights,
    device,
    constant_mask,
):

    print()
    print(
        f"DISPOSABLE OPTIMIZER TEST: "
        f"{device.type.upper()}"
    )

    print("-" * 65)

    model = create_model().to(device)

    loss_function = (
        MaskedWeightedBCELoss(weights)
        .to(device)
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
    )

    initial_parameters = {
        name: parameter.detach().clone()
        for name, parameter
        in model.named_parameters()
    }

    loader = create_data_loader(
        dataset,
        batch_size=BATCH_SIZE,
        seed=RANDOM_SEED,
        pin_memory=(device.type == "cuda"),
    )

    # Use a fixed training batch for this smoke test.
    # Repeated exposure is intentional and does not
    # represent generalization or production training.

    batch = next(iter(loader))

    features, targets, _ = (
        move_batch_to_device(
            batch,
            device,
            non_blocking=(device.type == "cuda"),
        )
    )

    synchronize(device)

    model.eval()

    with torch.no_grad():

        initial_loss = loss_function(
            model(features),
            targets,
        ).item()

    training_losses = []

    model.train()

    for step in range(
        1,
        SMOKE_OPTIMIZER_STEPS + 1,
    ):

        optimizer.zero_grad(
            set_to_none=True
        )

        logits = model(features)

        loss = loss_function(
            logits,
            targets,
        )

        require(
            torch.isfinite(loss).item(),
            f"Step {step}: finite training loss",
        )

        loss.backward()

        require(
            all(
                parameter.grad is not None
                and torch.isfinite(
                    parameter.grad
                ).all().item()
                for parameter in model.parameters()
            ),
            f"Step {step}: finite model gradients",
        )

        optimizer.step()

        require(
            all(
                torch.isfinite(
                    parameter
                ).all().item()
                for parameter in model.parameters()
            ),
            f"Step {step}: finite updated parameters",
        )

        training_losses.append(
            loss.item()
        )

        print(
            f"  Optimizer step {step:02d} | "
            f"Loss: {loss.item():.6f}"
        )

    model.eval()

    with torch.no_grad():

        final_loss = loss_function(
            model(features),
            targets,
        ).item()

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
        "Optimizer successfully changed model parameters",
    )

    require(
        len(optimizer.state) > 0,
        "Adam optimizer state initialized",
    )

    # Constant features are always zero.
    # Their first-layer connections must not learn
    # from these masked observations.

    first_layer = model.network[0]

    initial_first_layer = (
        initial_parameters["network.0.weight"]
    )

    device_mask = constant_mask.to(device)

    require(
        torch.equal(
            first_layer.weight[
                :, device_mask
            ].detach(),
            initial_first_layer[
                :, device_mask
            ],
        ),
        "Masked feature connections remain unchanged",
    )

    # Compare evaluation-mode losses to avoid
    # comparing different dropout realizations.

    require(
        np.isfinite(initial_loss)
        and np.isfinite(final_loss),
        "Initial and final evaluation losses are finite",
    )

    require(
        final_loss < initial_loss,
        "Fixed-batch learning smoke test reduced loss",
    )

    print()
    print(
        f"Initial evaluation loss: "
        f"{initial_loss:.6f}"
    )

    print(
        f"Final evaluation loss: "
        f"{final_loss:.6f}"
    )

    print(
        f"Changed parameters: "
        f"{changed_parameters:,}"
    )

    print(
        f"Maximum parameter change: "
        f"{maximum_parameter_change:.8f}"
    )

    return {
        "device": str(device),
        "optimizer": "Adam",
        "learning_rate": LEARNING_RATE,
        "optimizer_steps": SMOKE_OPTIMIZER_STEPS,
        "initial_evaluation_loss": initial_loss,
        "final_evaluation_loss": final_loss,
        "training_losses": training_losses,
        "changed_parameters": changed_parameters,
        "maximum_parameter_change": (
            maximum_parameter_change
        ),
        "fixed_batch_loss_reduced": True,
        "constant_feature_connections_unchanged": True,
        "model_checkpoint_saved": False,
    }


def benchmark_device(
    dataset,
    weights,
    device,
):

    print()
    print(
        f"PIPELINE BENCHMARK: "
        f"{device.type.upper()}"
    )

    print("-" * 65)

    model = create_model().to(device)

    model.train()

    loss_function = (
        MaskedWeightedBCELoss(weights)
        .to(device)
    )

    loader = create_data_loader(
        dataset,
        batch_size=BATCH_SIZE,
        seed=RANDOM_SEED,
        pin_memory=(device.type == "cuda"),
    )

    iterator = iter(loader)

    # Warm up the execution environment.

    for _ in range(5):

        batch = next(iterator)

        features, targets, _ = (
            move_batch_to_device(
                batch,
                device,
                non_blocking=(device.type == "cuda"),
            )
        )

        model.zero_grad(
            set_to_none=True
        )

        loss = loss_function(
            model(features),
            targets,
        )

        loss.backward()

    synchronize(device)

    if device.type == "cuda":

        torch.cuda.reset_peak_memory_stats(
            device
        )

    processed_windows = 0

    started = time.perf_counter()

    for _ in range(BENCHMARK_BATCHES):

        batch = next(iterator)

        features, targets, _ = (
            move_batch_to_device(
                batch,
                device,
                non_blocking=(device.type == "cuda"),
            )
        )

        model.zero_grad(
            set_to_none=True
        )

        logits = model(features)

        loss = loss_function(
            logits,
            targets,
        )

        loss.backward()

        processed_windows += (
            features.shape[0]
        )

    synchronize(device)

    elapsed = (
        time.perf_counter() - started
    )

    require(
        processed_windows
        == BENCHMARK_BATCHES * BATCH_SIZE,
        "Expected benchmark sample count",
    )

    require(
        elapsed > 0,
        "Benchmark elapsed time is valid",
    )

    result = {
        "device": str(device),
        "batches": BENCHMARK_BATCHES,
        "windows": processed_windows,
        "elapsed_seconds": elapsed,
        "milliseconds_per_batch": (
            elapsed * 1000 / BENCHMARK_BATCHES
        ),
        "windows_per_second": (
            processed_windows / elapsed
        ),
        "optimizer_steps": 0,
        "includes_data_loading": True,
        "includes_device_transfer": True,
        "includes_forward_backward": True,
    }

    if device.type == "cuda":

        result["peak_allocated_bytes"] = int(
            torch.cuda.max_memory_allocated(
                device
            )
        )

        result["peak_reserved_bytes"] = int(
            torch.cuda.max_memory_reserved(
                device
            )
        )

    print(
        f"Processed windows: "
        f"{processed_windows:,}"
    )

    print(
        f"Elapsed: {elapsed:.4f}s"
    )

    print(
        f"Milliseconds per batch: "
        f"{result['milliseconds_per_batch']:.4f}"
    )

    print(
        f"Windows per second: "
        f"{result['windows_per_second']:,.2f}"
    )

    if device.type == "cuda":

        print(
            f"Peak allocated CUDA memory: "
            f"{result['peak_allocated_bytes'] / 1024**2:.2f} MiB"
        )

        print(
            f"Peak reserved CUDA memory: "
            f"{result['peak_reserved_bytes'] / 1024**2:.2f} MiB"
        )

    return result


def main():

    started = time.perf_counter()

    torch.manual_seed(RANDOM_SEED)

    print("=" * 65)
    print("DRIVESENSE CPU AND CUDA INTEGRATION VALIDATION")
    print("=" * 65)

    dataset_hash, loader_report = (
        verify_integration_inputs()
    )

    cuda_device, cuda_information = (
        inspect_cuda()
    )

    cpu_device = torch.device("cpu")

    print()
    print("LOADING TRAINING PARTITION")
    print("-" * 65)

    data = load_normalized_arrays()

    constant_mask = torch.from_numpy(
        data["constant_feature_mask"].copy()
    )

    require(
        constant_mask.shape == (FEATURE_COUNT,),
        "Constant feature mask dimensions verified",
    )

    require(
        constant_mask.tolist()
        == loader_report["constant_feature_mask"],
        "Constant feature mask matches loader validation",
    )

    training_dataset = DriveSenseDataset(
        data,
        "train",
    )

    require(
        training_dataset.partition == "train",
        "Only training dataset constructed",
    )

    # Release the original arrays after constructing
    # the training dataset.

    del data

    weights, target_statistics, weight_hash = (
        load_training_class_weights()
    )

    require(
        weight_hash == dataset_hash,
        "Class weights reference verified dataset",
    )

    cpu_batch, gpu_batch = (
        validate_training_batch(
            training_dataset,
            constant_mask,
            cuda_device,
        )
    )

    parity_results = (
        validate_forward_backward_parity(
            cpu_batch,
            gpu_batch,
            weights,
            cuda_device,
        )
    )

    cuda_masking_passed = (
        validate_cuda_masking(
            weights,
            cuda_device,
        )
    )

    cpu_optimizer_results = (
        validate_optimizer(
            training_dataset,
            weights,
            cpu_device,
            constant_mask,
        )
    )

    cuda_optimizer_results = (
        validate_optimizer(
            training_dataset,
            weights,
            cuda_device,
            constant_mask,
        )
    )

    cpu_benchmark = benchmark_device(
        training_dataset,
        weights,
        cpu_device,
    )

    cuda_benchmark = benchmark_device(
        training_dataset,
        weights,
        cuda_device,
    )

    speed_ratio = (
        cuda_benchmark["windows_per_second"]
        / cpu_benchmark["windows_per_second"]
    )

    require(
        calculate_sha256(NORMALIZED_PATH)
        == dataset_hash,
        "Normalized dataset remains unchanged",
    )

    elapsed = time.perf_counter() - started

    report = {
        "validation_stage": "19.5.4",
        "integration_validation": "passed",
        "ready_for_model_training": True,
        "validation_version": VALIDATION_VERSION,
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
        "prediction_targets": list(PREDICTION_TARGETS),
        "positive_weights": weights.tolist(),
        "training_target_statistics": target_statistics,
        "cuda_environment": cuda_information,
        "pinned_memory_validation": True,
        "cuda_transfer_validation": True,
        "constant_feature_masking": True,
        "cpu_cuda_parity": parity_results,
        "cuda_masked_loss_validation": cuda_masking_passed,
        "optimizer_validation": {
            "cpu": cpu_optimizer_results,
            "cuda": cuda_optimizer_results,
        },
        "benchmark": {
            "cpu": cpu_benchmark,
            "cuda": cuda_benchmark,
            "cuda_to_cpu_throughput_ratio": speed_ratio,
        },
        "disposable_optimizer_steps": (
            SMOKE_OPTIMIZER_STEPS * 2
        ),
        "production_optimizer_steps": 0,
        "production_model_training_started": False,
        "model_checkpoint_saved": False,
        "validation_model_evaluation_performed": False,
        "test_model_evaluation_performed": False,
        "execution_time_seconds": round(elapsed, 3),
        "limitations": [
            "Optimizer smoke tests use repeated training batches",
            "Fixed-batch loss reduction does not establish generalization",
            "CPU and GPU parity is tolerance-based",
            "Dropout disabled during numerical parity checks",
            "Benchmark includes data loading and runtime validation",
            "Benchmark excludes optimizer updates",
            "CUDA memory statistics exclude driver and context overhead",
            "GPU throughput is not guaranteed to exceed CPU throughput",
            "No production model checkpoint created",
            "Predictive performance not evaluated",
            "ESP32 deployment not validated",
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

    temporary_report.replace(
        REPORT_PATH
    )

    print()
    print("=" * 65)
    print("CPU AND CUDA INTEGRATION SUMMARY")
    print("=" * 65)

    print(
        f"GPU: "
        f"{cuda_information['device_name']}"
    )

    print(
        f"CUDA version: "
        f"{cuda_information['torch_cuda_version']}"
    )

    print()
    print("NUMERICAL PARITY")

    print(
        f"Maximum logit error: "
        f"{parity_results['maximum_logit_absolute_error']:.10f}"
    )

    print(
        f"Maximum score error: "
        f"{parity_results['maximum_score_absolute_error']:.10f}"
    )

    print(
        f"Maximum gradient error: "
        f"{parity_results['maximum_gradient_absolute_error']:.10f}"
    )

    print(
        f"Loss error: "
        f"{parity_results['loss_absolute_error']:.10f}"
    )

    print()
    print("DISPOSABLE OPTIMIZER VALIDATION")

    for name, result in (
        ("CPU", cpu_optimizer_results),
        ("CUDA", cuda_optimizer_results),
    ):

        print()
        print(name)

        print(
            f"  Initial loss: "
            f"{result['initial_evaluation_loss']:.6f}"
        )

        print(
            f"  Final loss: "
            f"{result['final_evaluation_loss']:.6f}"
        )

        print(
            f"  Changed parameters: "
            f"{result['changed_parameters']:,}"
        )

        print(
            f"  Optimizer steps: "
            f"{result['optimizer_steps']}"
        )

    print()
    print("PIPELINE PERFORMANCE")

    print(
        f"CPU throughput: "
        f"{cpu_benchmark['windows_per_second']:,.2f} windows/s"
    )

    print(
        f"CUDA throughput: "
        f"{cuda_benchmark['windows_per_second']:,.2f} windows/s"
    )

    print(
        f"CUDA/CPU throughput ratio: "
        f"{speed_ratio:.3f}x"
    )

    print(
        f"Peak allocated CUDA memory: "
        f"{cuda_benchmark['peak_allocated_bytes'] / 1024**2:.2f} MiB"
    )

    print(
        f"Peak reserved CUDA memory: "
        f"{cuda_benchmark['peak_reserved_bytes'] / 1024**2:.2f} MiB"
    )

    print()
    print(f"Execution time: {elapsed:.2f}s")
    print(f"Integration report: {REPORT_PATH}")

    print()
    print("Pinned memory: VERIFIED")
    print("CUDA tensor transfer: VERIFIED")
    print("CPU/CUDA forward parity: VERIFIED")
    print("CPU/CUDA gradient parity: VERIFIED")
    print("CUDA masked loss: VERIFIED")
    print("Adam optimizer: VERIFIED")
    print("Disposable optimizer steps: 20")
    print("Production optimizer steps: 0")
    print("Production model training: NOT STARTED")
    print("Model checkpoint saved: NO")
    print("Validation model evaluation: NOT PERFORMED")
    print("Test model evaluation: NOT PERFORMED")
    print("Original dataset modifications: NONE")
    print("Production database writes: NONE")
    print("Real vehicle validation: NOT PERFORMED")

    print()
    print("=" * 65)
    print("ALL CPU AND CUDA INTEGRATION TESTS PASSED")
    print("STAGE 19.5 COMPLETE")
    print("READY FOR STAGE 19.6 - MODEL TRAINING")
    print("=" * 65)


if __name__ == "__main__":
    main()
