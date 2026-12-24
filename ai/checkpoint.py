
"""
DriveSense V1
Stage 19.6.3 - Model Checkpoint Management

Implements:
    - Model and optimizer state preservation
    - Atomic checkpoint file replacement
    - SHA-256 integrity verification
    - Architecture and dataset compatibility checks
    - Normalization parameter preservation
    - Constant feature masking preservation
    - Training history preservation
    - Random generator state preservation
    - Safe checkpoint restoration
    - Prediction parity verification

Only temporary experimental checkpoints are created
during this validation stage.
"""

import copy
import json
import math
import os
import random
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

from ai.config import (
    DATASET_VERSION,
    MODEL_VERSION,
    RANDOM_SEED,
    BATCH_SIZE,
    LEARNING_RATE,
    PREDICTION_TARGETS,
    MODEL_DIR,
    REPORT_DIR,
)

from ai.temporal_features import (
    FEATURE_VERSION,
    FEATURE_NAMES,
    FEATURE_COUNT,
)

from ai.normalize_features import (
    NORMALIZED_PATH,
    PARAMETER_PATH,
    NORMALIZATION_VERSION,
)

from ai.model import (
    create_model,
    ARCHITECTURE_VERSION,
    EXPECTED_PARAMETER_COUNT,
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
    LOADER_VERSION,
)

from ai.train import (
    configure_reproducibility,
    create_optimizer,
    train_one_epoch,
    TRAINING_ENGINE_VERSION,
)

from ai.validation import (
    EarlyStopping,
    evaluate_validation,
    verify_validation_inputs,
    VALIDATION_ENGINE_VERSION,
    DEFAULT_THRESHOLD,
    REPORT_PATH as VALIDATION_REPORT_PATH,
)

from ai.validate_dataset import (
    require,
    calculate_sha256,
)


CHECKPOINT_VERSION = "1.0.0"

REPORT_PATH = (
    REPORT_DIR / "checkpoint_validation.json"
)

BEST_CHECKPOINT_PATH = (
    MODEL_DIR / "drivesense_best.pt"
)

LATEST_CHECKPOINT_PATH = (
    MODEL_DIR / "drivesense_latest.pt"
)


def expected_versions():

    return {
        "checkpoint_version": CHECKPOINT_VERSION,
        "dataset_version": DATASET_VERSION,
        "model_version": MODEL_VERSION,
        "feature_version": FEATURE_VERSION,
        "normalization_version": NORMALIZATION_VERSION,
        "architecture_version": ARCHITECTURE_VERSION,
        "loss_version": LOSS_VERSION,
        "loader_version": LOADER_VERSION,
        "training_engine_version": TRAINING_ENGINE_VERSION,
        "validation_engine_version": VALIDATION_ENGINE_VERSION,
    }


def verify_checkpoint_inputs():

    dataset_hash, loader_report, device = (
        verify_validation_inputs()
    )

    require(
        VALIDATION_REPORT_PATH.exists(),
        "Validation engine report exists",
    )

    with VALIDATION_REPORT_PATH.open(
        "r",
        encoding="utf-8",
    ) as file:

        report = json.load(file)

    require(
        report["validation_engine_validation"]
        == "passed",
        "Validation engine passed",
    )

    for name, expected in (
        expected_versions().items()
    ):

        if name == "checkpoint_version":
            continue

        require(
            report[name] == expected,
            f"Verified {name}",
        )

    require(
        report["normalized_dataset_fingerprint"]
        == dataset_hash,
        "Validation dataset fingerprint verified",
    )

    require(
        report["metric_unit_tests_passed"],
        "Classification metrics validated",
    )

    require(
        report["early_stopping_unit_tests_passed"],
        "Early stopping validated",
    )

    require(
        report["experiment"][
            "best_model_restoration_verified"
        ],
        "Best model restoration validated",
    )

    require(
        report["test_model_evaluation_performed"]
        is False,
        "Test predictions remain unevaluated",
    )

    require(
        report["production_optimizer_steps"] == 0,
        "Previous experiments were disposable",
    )

    return dataset_hash, loader_report, device


def clone_to_cpu(value):
    """
    Recursively copy tensors and supported containers.

    Checkpoints contain tensors and basic Python
    data structures rather than custom objects.
    """

    if isinstance(value, torch.Tensor):

        return value.detach().cpu().clone()

    if isinstance(value, dict):

        return {
            key: clone_to_cpu(item)
            for key, item in value.items()
        }

    if isinstance(value, list):

        return [
            clone_to_cpu(item)
            for item in value
        ]

    if isinstance(value, tuple):

        return tuple(
            clone_to_cpu(item)
            for item in value
        )

    return copy.deepcopy(value)


def assert_finite_tensors(value):

    if isinstance(value, torch.Tensor):

        if (
            value.is_floating_point()
            or value.is_complex()
        ):

            if not torch.isfinite(value).all().item():

                raise FloatingPointError(
                    "Checkpoint contains non-finite tensors"
                )

    elif isinstance(value, dict):

        for item in value.values():

            assert_finite_tensors(item)

    elif isinstance(value, (list, tuple)):

        for item in value:

            assert_finite_tensors(item)


def capture_random_states(loader=None):

    numpy_state = np.random.get_state()

    states = {
        "python": random.getstate(),
        "numpy": {
            "algorithm": numpy_state[0],
            "keys": torch.tensor(
                numpy_state[1].astype(np.int64),
                dtype=torch.int64,
            ),
            "position": int(numpy_state[2]),
            "has_gaussian": int(numpy_state[3]),
            "cached_gaussian": float(numpy_state[4]),
        },
        "torch_cpu": torch.get_rng_state().clone(),
        "torch_cuda": [],
        "loader_generator": None,
    }

    if torch.cuda.is_available():

        states["torch_cuda"] = [
            state.cpu().clone()
            for state in torch.cuda.get_rng_state_all()
        ]

    if loader is not None:

        if loader.generator is None:

            raise ValueError(
                "Training loader has no random generator"
            )

        states["loader_generator"] = (
            loader.generator.get_state().clone()
        )

    return states


def restore_random_states(
    states,
    loader=None,
    restore_cuda=False,
):

    random.setstate(
        states["python"]
    )

    numpy_state = states["numpy"]

    np.random.set_state((
        numpy_state["algorithm"],
        numpy_state["keys"].numpy().astype(np.uint32),
        numpy_state["position"],
        numpy_state["has_gaussian"],
        numpy_state["cached_gaussian"],
    ))

    torch.set_rng_state(
        states["torch_cpu"]
    )

    if restore_cuda:

        if not torch.cuda.is_available():

            raise RuntimeError(
                "CUDA state restoration requires CUDA"
            )

        cuda_states = states["torch_cuda"]

        if len(cuda_states) != torch.cuda.device_count():

            raise RuntimeError(
                "CUDA device count differs from checkpoint"
            )

        torch.cuda.set_rng_state_all(
            cuda_states
        )

    if loader is not None:

        state = states["loader_generator"]

        if state is None or loader.generator is None:

            raise ValueError(
                "Training loader random state unavailable"
            )

        loader.generator.set_state(state)


def load_preprocessing_metadata(
    dataset_hash,
    constant_mask,
):

    if calculate_sha256(NORMALIZED_PATH) != dataset_hash:

        raise ValueError(
            "Normalized dataset fingerprint mismatch"
        )

    with PARAMETER_PATH.open(
        "r",
        encoding="utf-8",
    ) as file:

        parameters = json.load(file)

    if (
        parameters["normalization_version"]
        != NORMALIZATION_VERSION
    ):

        raise ValueError(
            "Normalization version mismatch"
        )

    if parameters["dataset_version"] != DATASET_VERSION:

        raise ValueError(
            "Normalization dataset version mismatch"
        )

    if parameters["feature_version"] != FEATURE_VERSION:

        raise ValueError(
            "Normalization feature version mismatch"
        )

    if parameters["fitted_partition"] != "train":

        raise ValueError(
            "Normalization must use training data only"
        )

    if parameters["feature_names"] != list(FEATURE_NAMES):

        raise ValueError(
            "Normalization feature ordering mismatch"
        )

    means = np.asarray(
        parameters["means"],
        dtype=np.float64,
    )

    scales = np.asarray(
        parameters["scales"],
        dtype=np.float64,
    )

    mask = np.asarray(constant_mask)

    if (
        means.shape != (FEATURE_COUNT,)
        or scales.shape != (FEATURE_COUNT,)
        or mask.shape != (FEATURE_COUNT,)
        or mask.dtype != np.bool_
    ):

        raise ValueError(
            "Invalid preprocessing dimensions"
        )

    if (
        not np.isfinite(means).all()
        or not np.isfinite(scales).all()
        or np.any(scales <= 0)
    ):

        raise ValueError(
            "Invalid normalization parameters"
        )

    masked_names = [
        name
        for name, masked in zip(FEATURE_NAMES, mask)
        if masked
    ]

    if masked_names != parameters["constant_features"]:

        raise ValueError(
            "Constant feature names mismatch"
        )

    with np.load(
        NORMALIZED_PATH,
        allow_pickle=False,
    ) as archive:

        if not np.array_equal(
            means,
            archive["normalization_means"],
        ):

            raise ValueError(
                "Normalization means differ from dataset"
            )

        if not np.array_equal(
            scales,
            archive["normalization_scales"],
        ):

            raise ValueError(
                "Normalization scales differ from dataset"
            )

        if not np.array_equal(
            mask,
            archive["constant_feature_mask"],
        ):

            raise ValueError(
                "Constant mask differs from dataset"
            )

    return {
        "method": parameters["method"],
        "fitted_partition": "train",
        "feature_names": list(FEATURE_NAMES),
        "means": torch.from_numpy(means.copy()),
        "scales": torch.from_numpy(scales.copy()),
        "constant_feature_mask": torch.from_numpy(
            mask.copy()
        ),
        "constant_features": masked_names,
        "clipping_applied": False,
        "parameter_fingerprint": calculate_sha256(
            PARAMETER_PATH
        ),
    }


def build_checkpoint(
    model,
    optimizer,
    epoch,
    history,
    early_stopping,
    dataset_hash,
    preprocessing,
    positive_weights,
    training_loader,
    experimental=True,
):

    if not isinstance(epoch, int) or epoch < 1:

        raise ValueError(
            "Checkpoint epoch must be positive"
        )

    if not history or history[-1]["epoch"] != epoch:

        raise ValueError(
            "Checkpoint history does not match epoch"
        )

    if early_stopping.last_epoch != epoch:

        raise ValueError(
            "Early stopping state does not match epoch"
        )

    checkpoint = {
        "versions": expected_versions(),
        "experimental": bool(experimental),
        "epoch": epoch,
        "normalized_dataset_fingerprint": dataset_hash,
        "architecture": model.get_architecture(),
        "model_state": clone_to_cpu(
            model.state_dict()
        ),
        "optimizer_state": clone_to_cpu(
            optimizer.state_dict()
        ),
        "optimizer_name": "Adam",
        "preprocessing": clone_to_cpu(
            preprocessing
        ),
        "positive_weights": clone_to_cpu(
            positive_weights
        ),
        "prediction_targets": list(
            PREDICTION_TARGETS
        ),
        "validation_threshold": DEFAULT_THRESHOLD,
        "validation_metrics": copy.deepcopy(
            history[-1]["validation"]
        ),
        "history": copy.deepcopy(history),
        "early_stopping": early_stopping.state_dict(),
        "random_states": capture_random_states(
            training_loader
        ),
        "training_configuration": {
            "random_seed": RANDOM_SEED,
            "batch_size": BATCH_SIZE,
            "learning_rate": LEARNING_RATE,
            "device": str(
                next(model.parameters()).device
            ),
            "torch_version": str(torch.__version__),
            "cpu_threads": torch.get_num_threads(),
            "float32_matmul_precision": (
                torch.get_float32_matmul_precision()
            ),
        },
        "test_model_evaluation_performed": False,
        "real_vehicle_validation_performed": False,
    }

    assert_finite_tensors(
        checkpoint
    )

    return checkpoint


def checksum_path(path):

    path = Path(path)

    return path.with_suffix(
        path.suffix + ".sha256"
    )


def save_checkpoint(path, checkpoint):

    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    if checkpoint["experimental"]:

        if path.resolve() in {
            BEST_CHECKPOINT_PATH.resolve(),
            LATEST_CHECKPOINT_PATH.resolve(),
        }:

            raise ValueError(
                "Experimental checkpoint cannot replace production model"
            )

    assert_finite_tensors(checkpoint)

    temporary_path = None

    temporary_checksum = None

    try:

        with tempfile.NamedTemporaryFile(
            dir=path.parent,
            prefix=path.name + ".",
            suffix=".tmp",
            delete=False,
        ) as file:

            temporary_path = Path(file.name)

            torch.save(
                checkpoint,
                file,
            )

            file.flush()

            os.fsync(file.fileno())

        digest = calculate_sha256(
            temporary_path
        )

        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=path.name + ".sha256.",
            suffix=".tmp",
            delete=False,
        ) as file:

            temporary_checksum = Path(file.name)

            file.write(digest + "\n")

            file.flush()

            os.fsync(file.fileno())

        os.replace(
            temporary_path,
            path,
        )

        os.replace(
            temporary_checksum,
            checksum_path(path),
        )

        return digest

    finally:

        for temporary in (
            temporary_path,
            temporary_checksum,
        ):

            if temporary is not None:

                temporary.unlink(
                    missing_ok=True
                )


def validate_checkpoint(
    checkpoint,
    expected_dataset_hash,
    allow_experimental=False,
):

    if checkpoint["versions"] != expected_versions():

        raise ValueError(
            "Checkpoint version compatibility failure"
        )

    if (
        checkpoint["normalized_dataset_fingerprint"]
        != expected_dataset_hash
    ):

        raise ValueError(
            "Checkpoint dataset fingerprint mismatch"
        )

    if (
        checkpoint["experimental"]
        and not allow_experimental
    ):

        raise ValueError(
            "Experimental checkpoint not authorized"
        )

    if (
        checkpoint["prediction_targets"]
        != list(PREDICTION_TARGETS)
    ):

        raise ValueError(
            "Prediction target ordering mismatch"
        )

    if checkpoint["optimizer_name"] != "Adam":

        raise ValueError(
            "Unsupported checkpoint optimizer"
        )

    reference_model = create_model()

    if (
        checkpoint["architecture"]
        != reference_model.get_architecture()
    ):

        raise ValueError(
            "Checkpoint architecture mismatch"
        )

    expected_state = reference_model.state_dict()

    actual_state = checkpoint["model_state"]

    if set(actual_state) != set(expected_state):

        raise ValueError(
            "Checkpoint parameter names mismatch"
        )

    for name, expected in expected_state.items():

        actual = actual_state[name]

        if (
            actual.shape != expected.shape
            or actual.dtype != expected.dtype
        ):

            raise ValueError(
                f"Invalid parameter tensor: {name}"
            )

    parameter_count = sum(
        tensor.numel()
        for tensor in actual_state.values()
    )

    if parameter_count != EXPECTED_PARAMETER_COUNT:

        raise ValueError(
            "Checkpoint parameter count mismatch"
        )

    preprocessing = checkpoint["preprocessing"]

    if preprocessing["feature_names"] != list(FEATURE_NAMES):

        raise ValueError(
            "Checkpoint feature ordering mismatch"
        )

    if preprocessing["fitted_partition"] != "train":

        raise ValueError(
            "Checkpoint preprocessing leakage detected"
        )

    means = preprocessing["means"]

    scales = preprocessing["scales"]

    mask = preprocessing["constant_feature_mask"]

    if (
        means.shape != (FEATURE_COUNT,)
        or scales.shape != (FEATURE_COUNT,)
        or mask.shape != (FEATURE_COUNT,)
        or means.dtype != torch.float64
        or scales.dtype != torch.float64
        or mask.dtype != torch.bool
    ):

        raise ValueError(
            "Checkpoint preprocessing dimensions invalid"
        )

    if (scales <= 0).any().item():

        raise ValueError(
            "Checkpoint normalization scales invalid"
        )

    expected_preprocessing = (
        load_preprocessing_metadata(
            expected_dataset_hash,
            mask.numpy(),
        )
    )

    for name in (
        "means",
        "scales",
        "constant_feature_mask",
    ):

        if not torch.equal(
            preprocessing[name],
            expected_preprocessing[name],
        ):

            raise ValueError(
                f"Checkpoint preprocessing mismatch: {name}"
            )

    for name in (
        "method",
        "constant_features",
        "clipping_applied",
        "parameter_fingerprint",
    ):

        if (
            preprocessing[name]
            != expected_preprocessing[name]
        ):

            raise ValueError(
                f"Checkpoint preprocessing mismatch: {name}"
            )

    weights = checkpoint["positive_weights"]

    if (
        weights.shape != (len(PREDICTION_TARGETS),)
        or weights.dtype != torch.float32
        or (weights <= 0).any().item()
    ):

        raise ValueError(
            "Checkpoint class weights invalid"
        )

    expected_weights, _, weight_hash = (
        load_training_class_weights()
    )

    if (
        weight_hash != expected_dataset_hash
        or not torch.equal(weights, expected_weights)
    ):

        raise ValueError(
            "Checkpoint class weights mismatch"
        )

    epoch = checkpoint["epoch"]

    history = checkpoint["history"]

    if not isinstance(epoch, int) or epoch < 1:

        raise ValueError(
            "Invalid checkpoint epoch"
        )

    if len(history) != epoch:

        raise ValueError(
            "Checkpoint history length mismatch"
        )

    if [
        entry["epoch"]
        for entry in history
    ] != list(range(1, epoch + 1)):

        raise ValueError(
            "Checkpoint history ordering invalid"
        )

    for entry in history:

        loss = entry["validation"]["validation_loss"]

        if not math.isfinite(loss) or loss < 0:

            raise ValueError(
                "Invalid historical validation loss"
            )

    if (
        checkpoint["validation_metrics"]
        != history[-1]["validation"]
    ):

        raise ValueError(
            "Checkpoint validation metrics mismatch"
        )

    stopping = checkpoint["early_stopping"]

    if stopping["last_epoch"] != epoch:

        raise ValueError(
            "Checkpoint stopping state mismatch"
        )

    reconstructed_stopper = EarlyStopping(
        patience=stopping["patience"],
        min_delta=stopping["min_delta"],
    )

    for entry in history:

        reconstructed_stopper.update(
            entry["validation"]["validation_loss"],
            entry["epoch"],
        )

    if reconstructed_stopper.state_dict() != stopping:

        raise ValueError(
            "Early stopping history reconstruction failed"
        )

    configuration = checkpoint[
        "training_configuration"
    ]

    if (
        configuration["batch_size"] != BATCH_SIZE
        or configuration["learning_rate"] != LEARNING_RATE
        or configuration["random_seed"] != RANDOM_SEED
    ):

        raise ValueError(
            "Checkpoint training configuration mismatch"
        )

    if checkpoint["test_model_evaluation_performed"]:

        raise ValueError(
            "Unexpected test evaluation metadata"
        )

    assert_finite_tensors(checkpoint)

    return True


def load_checkpoint(
    path,
    expected_dataset_hash,
    allow_experimental=False,
):

    path = Path(path)

    if not path.exists():

        raise FileNotFoundError(path)

    digest_file = checksum_path(path)

    if not digest_file.exists():

        raise FileNotFoundError(digest_file)

    expected_digest = digest_file.read_text(
        encoding="utf-8"
    ).strip()

    actual_digest = calculate_sha256(path)

    if expected_digest != actual_digest:

        raise ValueError(
            "Checkpoint SHA-256 integrity verification failed"
        )

    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=True,
    )

    validate_checkpoint(
        checkpoint,
        expected_dataset_hash,
        allow_experimental=allow_experimental,
    )

    return checkpoint


def restore_model(
    checkpoint,
    device="cpu",
    restore_optimizer=True,
):

    device = torch.device(device)

    model = create_model()

    model.load_state_dict(
        checkpoint["model_state"],
        strict=True,
    )

    model.to(device)

    optimizer = None

    if restore_optimizer:

        optimizer = create_optimizer(model)

        optimizer.load_state_dict(
            checkpoint["optimizer_state"]
        )

        for parameter, state in optimizer.state.items():

            for name in (
                "exp_avg",
                "exp_avg_sq",
            ):

                if name not in state:

                    raise ValueError(
                        f"Missing optimizer state: {name}"
                    )

                if state[name].shape != parameter.shape:

                    raise ValueError(
                        "Optimizer tensor shape mismatch"
                    )

                if state[name].device != parameter.device:

                    raise ValueError(
                        "Optimizer tensor device mismatch"
                    )

            if (
                "step" not in state
                or state["step"].numel() != 1
                or state["step"].item() < 1
            ):

                raise ValueError(
                    "Invalid optimizer update counter"
                )

    model.eval()

    return model, optimizer


def restore_early_stopping(checkpoint):

    state = checkpoint["early_stopping"]

    stopper = EarlyStopping(
        patience=state["patience"],
        min_delta=state["min_delta"],
    )

    for entry in checkpoint["history"]:

        stopper.update(
            entry["validation"]["validation_loss"],
            entry["epoch"],
        )

    if stopper.state_dict() != state:

        raise ValueError(
            "Early stopping restoration mismatch"
        )

    return stopper


def compare_nested_states(first, second):

    if isinstance(first, torch.Tensor):

        return (
            isinstance(second, torch.Tensor)
            and first.dtype == second.dtype
            and torch.equal(
                first.cpu(),
                second.cpu(),
            )
        )

    if isinstance(first, dict):

        return (
            isinstance(second, dict)
            and set(first) == set(second)
            and all(
                compare_nested_states(
                    first[key],
                    second[key],
                )
                for key in first
            )
        )

    if isinstance(first, (list, tuple)):

        return (
            type(first) is type(second)
            and len(first) == len(second)
            and all(
                compare_nested_states(a, b)
                for a, b in zip(first, second)
            )
        )

    return first == second


def expect_rejection(function, description):

    rejected = False

    try:

        function()

    except (
        ValueError,
        FileNotFoundError,
        FloatingPointError,
    ):

        rejected = True

    require(
        rejected,
        description,
    )


def main():

    started = time.perf_counter()

    print("=" * 65)
    print("DRIVESENSE MODEL CHECKPOINT MANAGEMENT")
    print("=" * 65)

    dataset_hash, loader_report, _ = (
        verify_checkpoint_inputs()
    )

    configure_reproducibility()

    # CPU is deliberately used for exact restoration
    # and continuation comparisons in this stage.

    device = torch.device("cpu")

    production_files = (
        BEST_CHECKPOINT_PATH,
        checksum_path(BEST_CHECKPOINT_PATH),
        LATEST_CHECKPOINT_PATH,
        checksum_path(LATEST_CHECKPOINT_PATH),
    )

    production_before = {
        str(path): (
            calculate_sha256(path)
            if path.exists()
            else None
        )
        for path in production_files
    }

    print()
    print("PREPARING EXPERIMENTAL DATA")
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
        training_dataset.constant_feature_mask.tolist()
        == loader_report["constant_feature_mask"],
        "Constant feature mask matches loader report",
    )

    preprocessing = load_preprocessing_metadata(
        dataset_hash,
        training_dataset.constant_feature_mask,
    )

    weights, _, weight_hash = (
        load_training_class_weights()
    )

    require(
        weight_hash == dataset_hash,
        "Training class weights verified",
    )

    training_loader = create_data_loader(
        training_dataset,
        seed=RANDOM_SEED,
    )

    validation_loader = create_data_loader(
        validation_dataset,
        seed=RANDOM_SEED,
    )

    model = create_model().to(device)

    optimizer = create_optimizer(model)

    loss_function = MaskedWeightedBCELoss(
        weights
    ).to(device)

    stopper = EarlyStopping()

    print()
    print("DISPOSABLE CHECKPOINT TRAINING EPOCH")
    print("-" * 65)

    training_result = train_one_epoch(
        model=model,
        loader=training_loader,
        loss_function=loss_function,
        optimizer=optimizer,
        device=device,
        epoch_number=1,
        progress_interval=0,
    )

    validation_result = evaluate_validation(
        model,
        validation_loader,
        loss_function,
        device,
    )

    stopping_result = stopper.update(
        validation_result["validation_loss"],
        epoch=1,
    )

    history = [{
        "epoch": 1,
        "training": training_result,
        "validation": validation_result,
        "early_stopping": stopping_result,
    }]

    checkpoint = build_checkpoint(
        model=model,
        optimizer=optimizer,
        epoch=1,
        history=history,
        early_stopping=stopper,
        dataset_hash=dataset_hash,
        preprocessing=preprocessing,
        positive_weights=weights,
        training_loader=training_loader,
        experimental=True,
    )

    print()
    print("CHECKPOINT SERIALIZATION TESTS")
    print("-" * 65)

    with tempfile.TemporaryDirectory(
        prefix="drivesense_checkpoint_"
    ) as directory:

        path = (
            Path(directory) / "experimental.pt"
        )

        digest = save_checkpoint(
            path,
            checkpoint,
        )

        checkpoint_bytes = path.stat().st_size

        require(
            path.exists(),
            "Checkpoint file created",
        )

        require(
            checksum_path(path).exists(),
            "SHA-256 sidecar created",
        )

        require(
            calculate_sha256(path) == digest,
            "Saved checkpoint fingerprint verified",
        )

        restored = load_checkpoint(
            path,
            dataset_hash,
            allow_experimental=True,
        )

        require(
            compare_nested_states(
                checkpoint,
                restored,
            ),
            "Complete checkpoint round-trip verified",
        )

        restored_model, restored_optimizer = (
            restore_model(
                restored,
                device=device,
            )
        )

        require(
            compare_nested_states(
                model.state_dict(),
                restored_model.state_dict(),
            ),
            "Restored model weights match exactly",
        )

        require(
            compare_nested_states(
                optimizer.state_dict(),
                restored_optimizer.state_dict(),
            ),
            "Restored Adam optimizer state matches exactly",
        )

        restored_stopper = restore_early_stopping(
            restored
        )

        require(
            restored_stopper.state_dict()
            == stopper.state_dict(),
            "Early stopping state restored exactly",
        )

        require(
            restored["history"] == history,
            "Training history restored exactly",
        )

        print()
        print("PREDICTION PARITY TESTS")
        print("-" * 65)

        model.eval()

        features = validation_dataset.features[:256]

        with torch.inference_mode():

            original_logits = model(features)

            restored_logits = restored_model(
                features
            )

            original_scores = torch.sigmoid(
                original_logits
            )

            restored_scores = torch.sigmoid(
                restored_logits
            )

        require(
            torch.equal(
                original_logits,
                restored_logits,
            ),
            "Restored logits match exactly",
        )

        require(
            torch.equal(
                original_scores,
                restored_scores,
            ),
            "Restored prediction scores match exactly",
        )

        restored_validation = evaluate_validation(
            restored_model,
            validation_loader,
            loss_function,
            device,
        )

        require(
            math.isclose(
                restored_validation["validation_loss"],
                validation_result["validation_loss"],
                rel_tol=1e-7,
                abs_tol=1e-8,
            ),
            "Full validation loss reproduced",
        )

        require(
            restored_validation["metrics"]
            == validation_result["metrics"],
            "Full validation metrics reproduced",
        )

        print()
        print("RANDOM STATE RESTORATION TESTS")
        print("-" * 65)

        states = restored["random_states"]

        restore_random_states(
            states,
            training_loader,
        )

        first_python = random.random()

        first_numpy = np.random.random(8)

        first_torch = torch.rand(8)

        first_batch = next(
            iter(training_loader)
        )

        restore_random_states(
            states,
            training_loader,
        )

        require(
            random.random() == first_python,
            "Python random state restored",
        )

        require(
            np.array_equal(
                np.random.random(8),
                first_numpy,
            ),
            "NumPy random state restored",
        )

        require(
            torch.equal(
                torch.rand(8),
                first_torch,
            ),
            "PyTorch random state restored",
        )

        second_batch = next(
            iter(training_loader)
        )

        require(
            all(
                torch.equal(first, second)
                for first, second in zip(
                    first_batch,
                    second_batch,
                )
            ),
            "Training loader shuffle state restored",
        )

        print()
        print("TRAINING CONTINUATION PARITY")
        print("-" * 65)

        resumed_loader = create_data_loader(
            training_dataset,
            seed=RANDOM_SEED,
        )

        restore_random_states(
            states,
            training_loader,
        )

        original_continuation = train_one_epoch(
            model=model,
            loader=training_loader,
            loss_function=loss_function,
            optimizer=optimizer,
            device=device,
            epoch_number=2,
            progress_interval=0,
        )

        restore_random_states(
            states,
            resumed_loader,
        )

        restored_continuation = train_one_epoch(
            model=restored_model,
            loader=resumed_loader,
            loss_function=loss_function,
            optimizer=restored_optimizer,
            device=device,
            epoch_number=2,
            progress_interval=0,
        )

        require(
            compare_nested_states(
                model.state_dict(),
                restored_model.state_dict(),
            ),
            "Resumed training produces identical model weights",
        )

        require(
            compare_nested_states(
                optimizer.state_dict(),
                restored_optimizer.state_dict(),
            ),
            "Resumed training produces identical optimizer state",
        )

        require(
            original_continuation["training_loss"]
            == restored_continuation["training_loss"],
            "Resumed epoch reproduces training loss exactly",
        )

        print()
        print("CHECKPOINT REJECTION TESTS")
        print("-" * 65)

        expect_rejection(
            lambda: load_checkpoint(
                path,
                dataset_hash,
            ),
            "Experimental checkpoint rejected by default",
        )

        expect_rejection(
            lambda: load_checkpoint(
                path,
                "0" * 64,
                allow_experimental=True,
            ),
            "Incorrect dataset fingerprint rejected",
        )

        incompatible = copy.deepcopy(restored)

        incompatible["versions"][
            "architecture_version"
        ] = "invalid"

        expect_rejection(
            lambda: validate_checkpoint(
                incompatible,
                dataset_hash,
                allow_experimental=True,
            ),
            "Incompatible architecture version rejected",
        )

        invalid_weights = copy.deepcopy(restored)

        first_parameter = next(
            iter(invalid_weights["model_state"])
        )

        invalid_weights["model_state"][
            first_parameter
        ].view(-1)[0] = float("nan")

        expect_rejection(
            lambda: validate_checkpoint(
                invalid_weights,
                dataset_hash,
                allow_experimental=True,
            ),
            "Non-finite model weights rejected",
        )

        invalid_features = copy.deepcopy(restored)

        invalid_features["preprocessing"][
            "feature_names"
        ].reverse()

        expect_rejection(
            lambda: validate_checkpoint(
                invalid_features,
                dataset_hash,
                allow_experimental=True,
            ),
            "Incorrect feature ordering rejected",
        )

        invalid_normalization = copy.deepcopy(restored)

        invalid_normalization["preprocessing"][
            "scales"
        ][0] = 0.0

        expect_rejection(
            lambda: validate_checkpoint(
                invalid_normalization,
                dataset_hash,
                allow_experimental=True,
            ),
            "Invalid normalization scale rejected",
        )

        invalid_history = copy.deepcopy(restored)

        invalid_history["early_stopping"][
            "best_epoch"
        ] = 999

        expect_rejection(
            lambda: validate_checkpoint(
                invalid_history,
                dataset_hash,
                allow_experimental=True,
            ),
            "Inconsistent early stopping history rejected",
        )

        expect_rejection(
            lambda: save_checkpoint(
                BEST_CHECKPOINT_PATH,
                checkpoint,
            ),
            "Experimental production overwrite rejected",
        )

        checksum_path(path).unlink()

        expect_rejection(
            lambda: load_checkpoint(
                path,
                dataset_hash,
                allow_experimental=True,
            ),
            "Missing checksum rejected",
        )

        save_checkpoint(
            path,
            checkpoint,
        )

        with path.open("ab") as file:

            file.write(b"CORRUPTED")

        expect_rejection(
            lambda: load_checkpoint(
                path,
                dataset_hash,
                allow_experimental=True,
            ),
            "Corrupted checkpoint rejected",
        )

        save_checkpoint(
            path,
            checkpoint,
        )

        recovered = load_checkpoint(
            path,
            dataset_hash,
            allow_experimental=True,
        )

        require(
            compare_nested_states(
                recovered,
                checkpoint,
            ),
            "Checkpoint replacement and recovery verified",
        )

    require(
        not path.exists(),
        "Temporary experimental checkpoint removed",
    )

    require(
        calculate_sha256(NORMALIZED_PATH)
        == dataset_hash,
        "Normalized dataset remains unchanged",
    )

    production_after = {
        str(path): (
            calculate_sha256(path)
            if path.exists()
            else None
        )
        for path in production_files
    }

    require(
        production_before == production_after,
        "Production checkpoint files remain unchanged",
    )

    total_optimizer_steps = (
        training_result["optimizer_steps"]
        + original_continuation["optimizer_steps"]
        + restored_continuation["optimizer_steps"]
    )

    elapsed = time.perf_counter() - started

    report = {
        "validation_stage": "19.6.3",
        "checkpoint_validation": "passed",
        **expected_versions(),
        "normalized_dataset_fingerprint": dataset_hash,
        "checkpoint_bytes": checkpoint_bytes,
        "parameter_count": EXPECTED_PARAMETER_COUNT,
        "checkpoint_epoch": 1,
        "experimental_validation_loss": (
            validation_result["validation_loss"]
        ),
        "continuation_training_loss": (
            original_continuation["training_loss"]
        ),
        "checkpoint_round_trip_verified": True,
        "model_state_restoration_verified": True,
        "optimizer_state_restoration_verified": True,
        "preprocessing_restoration_verified": True,
        "early_stopping_restoration_verified": True,
        "training_history_restoration_verified": True,
        "prediction_parity_verified": True,
        "validation_metric_parity_verified": True,
        "random_state_restoration_verified": True,
        "training_continuation_parity_verified": True,
        "checksum_verification_passed": True,
        "corruption_rejection_verified": True,
        "compatibility_rejection_verified": True,
        "experimental_checkpoint_removed": True,
        "production_checkpoint_files_unchanged": True,
        "disposable_optimizer_steps": total_optimizer_steps,
        "production_optimizer_steps": 0,
        "production_model_training_started": False,
        "production_checkpoint_saved": False,
        "test_model_evaluation_performed": False,
        "ready_for_full_training": True,
        "execution_time_seconds": round(elapsed, 3),
        "limitations": [
            "Continuation parity verified on CPU only",
            "Exact reproducibility across environments is not guaranteed",
            "Checkpoint and checksum are replaced separately",
            "Interrupted writes may require checkpoint recovery",
            "SHA-256 detects corruption but does not authenticate origin",
            "Only trusted local checkpoints should be loaded",
            "Checkpoint validation requires original dataset artifacts",
            "Inference-only export will be implemented separately",
            "Production model not trained",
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
    print("CHECKPOINT VALIDATION SUMMARY")
    print("=" * 65)

    print(
        f"Checkpoint size: "
        f"{checkpoint_bytes:,} bytes"
    )

    print(
        f"Checkpoint size: "
        f"{checkpoint_bytes / 1024:.2f} KiB"
    )

    print(
        f"Model parameters: "
        f"{EXPECTED_PARAMETER_COUNT:,}"
    )

    print(
        f"Saved epoch: "
        f"{checkpoint['epoch']}"
    )

    print(
        f"Restored validation loss: "
        f"{restored_validation['validation_loss']:.6f}"
    )

    print(
        f"Continuation training loss: "
        f"{original_continuation['training_loss']:.6f}"
    )

    print(
        f"Disposable optimizer steps: "
        f"{total_optimizer_steps:,}"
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
    print("Model weight restoration: EXACT")
    print("Optimizer restoration: EXACT")
    print("Prediction parity: EXACT")
    print("Training continuation parity: EXACT")
    print("Normalization compatibility: VERIFIED")
    print("Random state restoration: VERIFIED")
    print("SHA-256 integrity: VERIFIED")
    print("Corrupted checkpoint rejection: PASSED")
    print("Temporary checkpoint cleanup: COMPLETE")
    print("Production checkpoint modifications: NONE")
    print("Production optimizer steps: 0")
    print("Test predictions evaluated: NO")
    print("Original dataset modifications: NONE")
    print("Production database writes: NONE")

    print()
    print("=" * 65)
    print("ALL CHECKPOINT TESTS PASSED")
    print("READY FOR STAGE 19.6.4 - FULL MODEL TRAINING")
    print("=" * 65)


if __name__ == "__main__":
    main()
