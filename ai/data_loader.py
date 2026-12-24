
"""
DriveSense V1
Stage 19.5.3 - Training Data Loader

Validated partition-aware PyTorch data loading.

Features:
    - Strict session partition isolation
    - Deterministic training shuffling
    - Complete batch coverage
    - Constant feature masking
    - CPU tensor storage
    - Optional pinned memory for CUDA transfers

No model training or optimizer updates.
"""

import json
import math
import time

import numpy as np
import torch

from torch.utils.data import (
    Dataset,
    DataLoader,
    RandomSampler,
    SequentialSampler,
)

from ai.config import (
    DATASET_VERSION,
    MODEL_VERSION,
    RANDOM_SEED,
    BATCH_SIZE,
    PREDICTION_TARGETS,
    REPORT_DIR,
)

from ai.temporal_features import (
    FEATURE_VERSION,
    FEATURE_COUNT,
    FEATURE_NAMES,
)

from ai.build_features import (
    PARTITIONS,
    PARTITION_CODES,
    EXPECTED_COUNTS,
    EXPECTED_SESSION_COUNTS,
)

from ai.normalize_features import (
    NORMALIZED_PATH,
    NORMALIZATION_VERSION,
)

from ai.model import (
    INPUT_SIZE,
    OUTPUT_SIZE,
    ARCHITECTURE_VERSION,
    REPORT_PATH as ARCHITECTURE_REPORT_PATH,
)

from ai.loss import (
    LOSS_VERSION,
    REPORT_PATH as LOSS_REPORT_PATH,
)

from ai.validate_dataset import (
    require,
    calculate_sha256,
)


LOADER_VERSION = "1.0.0"

AUDIT_REPORT_PATH = (
    REPORT_DIR / "final_feature_audit.json"
)

REPORT_PATH = (
    REPORT_DIR / "data_loader_validation.json"
)


def read_json(path):

    with path.open(
        "r", encoding="utf-8"
    ) as file:

        return json.load(file)


def verify_loader_inputs():
    """Verify upstream validation and artifact identity."""

    for path in (
        AUDIT_REPORT_PATH,
        ARCHITECTURE_REPORT_PATH,
        LOSS_REPORT_PATH,
        NORMALIZED_PATH,
    ):

        require(
            path.exists(),
            f"Required artifact exists: {path.name}",
        )

    audit = read_json(
        AUDIT_REPORT_PATH
    )

    architecture = read_json(
        ARCHITECTURE_REPORT_PATH
    )

    loss = read_json(
        LOSS_REPORT_PATH
    )

    require(
        audit["feature_audit"] == "passed"
        and audit["ready_for_model_development"],
        "Final feature audit passed",
    )

    require(
        architecture["architecture_validation"]
        == "passed",
        "Model architecture validation passed",
    )

    require(
        loss["loss_validation"] == "passed",
        "Masked weighted loss validation passed",
    )

    require(
        audit["dataset_version"] == DATASET_VERSION
        and audit["feature_version"] == FEATURE_VERSION
        and audit["normalization_version"]
        == NORMALIZATION_VERSION,
        "Feature artifact versions match",
    )

    require(
        architecture["model_version"] == MODEL_VERSION
        and architecture["architecture_version"]
        == ARCHITECTURE_VERSION,
        "Architecture versions match",
    )

    require(
        loss["loss_version"] == LOSS_VERSION
        and loss["model_version"] == MODEL_VERSION
        and loss["architecture_version"]
        == ARCHITECTURE_VERSION
        and loss["dataset_version"] == DATASET_VERSION
        and loss["feature_version"] == FEATURE_VERSION
        and loss["normalization_version"]
        == NORMALIZATION_VERSION,
        "Loss artifact versions match",
    )

    require(
        loss["weighting_partition"] == "train",
        "Class weighting uses training partition only",
    )

    dataset_hash = calculate_sha256(
        NORMALIZED_PATH
    )

    require(
        dataset_hash
        == audit["fingerprints"]["normalized_fingerprint"],
        "Normalized dataset matches final feature audit",
    )

    require(
        dataset_hash
        == loss["normalized_dataset_fingerprint"],
        "Normalized dataset matches loss validation",
    )

    return dataset_hash


def load_normalized_arrays():
    """Load and validate normalized feature arrays."""

    with np.load(
        NORMALIZED_PATH,
        allow_pickle=False,
    ) as archive:

        data = {
            name: archive[name]
            for name in archive.files
        }

    total_windows = sum(
        EXPECTED_COUNTS.values()
    )

    require(
        data["X"].shape
        == (total_windows, INPUT_SIZE),
        "Normalized feature dimensions verified",
    )

    require(
        data["y"].shape
        == (total_windows, OUTPUT_SIZE),
        "Target dimensions verified",
    )

    require(
        data["X"].dtype == np.float32,
        "Features use float32",
    )

    require(
        data["y"].dtype == np.int8,
        "Targets use int8",
    )

    require(
        np.isfinite(data["X"]).all(),
        "Normalized features are finite",
    )

    require(
        np.isin(
            data["y"], [-1, 0, 1]
        ).all(),
        "Target labels are valid",
    )

    require(
        np.any(
            data["y"] != -1,
            axis=1,
        ).all(),
        "Every observation has a valid target",
    )

    require(
        tuple(data["feature_names"])
        == FEATURE_NAMES,
        "Feature ordering verified",
    )

    require(
        tuple(data["target_names"])
        == PREDICTION_TARGETS,
        "Prediction target ordering verified",
    )

    require(
        tuple(data["partition_names"])
        == PARTITIONS,
        "Partition ordering verified",
    )

    require(
        str(data["dataset_version"].item())
        == DATASET_VERSION
        and str(data["feature_version"].item())
        == FEATURE_VERSION
        and str(data["normalization_version"].item())
        == NORMALIZATION_VERSION,
        "Stored dataset versions verified",
    )

    for name in (
        "session_ids",
        "window_starts",
        "window_ends",
        "partition_codes",
    ):

        require(
            data[name].shape == (total_windows,),
            f"Metadata dimensions verified: {name}",
        )

    require(
        np.isin(
            data["partition_codes"],
            list(PARTITION_CODES.values()),
        ).all(),
        "Partition codes are valid",
    )

    constant_mask = data[
        "constant_feature_mask"
    ]

    require(
        constant_mask.shape == (FEATURE_COUNT,),
        "Constant feature mask dimensions verified",
    )

    require(
        constant_mask.dtype == np.bool_,
        "Constant feature mask uses boolean dtype",
    )

    require(
        np.any(~constant_mask),
        "Nonconstant model inputs available",
    )

    training_mask = (
        data["partition_codes"]
        == PARTITION_CODES["train"]
    )

    training_constants = data["X"][
        training_mask
    ][:, constant_mask]

    require(
        np.allclose(
            training_constants,
            0.0,
            rtol=0.0,
            atol=1e-7,
        ),
        "Constant training features are effectively zero",
    )

    return data


def apply_constant_feature_mask(
    features,
    constant_mask,
):
    """
    Return a float32 copy with constant training
    features forced to zero.

    This preprocessing must also be used at inference.
    """

    features = np.asarray(features)

    constant_mask = np.asarray(
        constant_mask
    )

    if features.ndim != 2:
        raise ValueError(
            "Expected a two-dimensional feature matrix"
        )

    if features.shape[1] != FEATURE_COUNT:
        raise ValueError(
            "Incorrect feature count"
        )

    if constant_mask.shape != (FEATURE_COUNT,):
        raise ValueError(
            "Incorrect constant feature mask shape"
        )

    if constant_mask.dtype != np.bool_:
        raise ValueError(
            "Constant feature mask must be boolean"
        )

    if not np.isfinite(features).all():
        raise ValueError(
            "Features contain non-finite values"
        )

    result = np.array(
        features,
        dtype=np.float32,
        order="C",
        copy=True,
    )

    result[:, constant_mask] = 0.0

    if not np.isfinite(result).all():
        raise ValueError(
            "Float32 conversion produced non-finite values"
        )

    return result


class DriveSenseDataset(Dataset):
    """
    Partition-specific CPU dataset.

    Each sample returns:
        features: float32 tensor, shape (108,)
        targets: int8 tensor, shape (3,)
        row_index: original global dataset row index

    Row indices are metadata, not neural network inputs.
    """

    def __init__(
        self,
        data,
        partition,
    ):

        if partition not in PARTITIONS:
            raise ValueError(
                f"Unknown partition: {partition}"
            )

        self.partition = partition

        self.partition_code = (
            PARTITION_CODES[partition]
        )

        indices = np.flatnonzero(
            data["partition_codes"]
            == self.partition_code
        )

        self.row_indices = torch.from_numpy(
            indices.astype(
                np.int64,
                copy=True,
            )
        )

        self.session_ids = (
            data["session_ids"][indices].copy()
        )

        self.window_starts = (
            data["window_starts"][indices].copy()
        )

        self.window_ends = (
            data["window_ends"][indices].copy()
        )

        self.constant_feature_mask = (
            data["constant_feature_mask"].copy()
        )

        features = apply_constant_feature_mask(
            data["X"][indices],
            self.constant_feature_mask,
        )

        targets = np.array(
            data["y"][indices],
            dtype=np.int8,
            order="C",
            copy=True,
        )

        self.features = torch.from_numpy(
            features
        )

        self.targets = torch.from_numpy(
            targets
        )

        if len(self.features) != EXPECTED_COUNTS[
            partition
        ]:

            raise ValueError(
                f"Unexpected {partition} window count"
            )

    def __len__(self):

        return self.features.shape[0]

    def __getitem__(self, index):

        return (
            self.features[index],
            self.targets[index],
            self.row_indices[index],
        )


def create_datasets(data):
    """Create isolated datasets for each partition."""

    datasets = {
        partition: DriveSenseDataset(
            data,
            partition,
        )
        for partition in PARTITIONS
    }

    return datasets


def create_data_loader(
    dataset,
    batch_size=BATCH_SIZE,
    seed=RANDOM_SEED,
    pin_memory=False,
):
    """
    Create a partition-aware PyTorch DataLoader.

    Training is shuffled.
    Validation and test retain original row order.

    A persistent generator advances across epochs.
    Recreating the loader with the same seed
    reproduces the same sequence of epochs.
    """

    if not isinstance(batch_size, int):
        raise ValueError(
            "Batch size must be an integer"
        )

    if batch_size <= 0:
        raise ValueError(
            "Batch size must be positive"
        )

    generator = torch.Generator()

    generator.manual_seed(seed)

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=(
            dataset.partition == "train"
        ),
        drop_last=False,
        num_workers=0,
        pin_memory=pin_memory,
        generator=generator,
    )


def create_data_loaders(
    datasets,
    batch_size=BATCH_SIZE,
    seed=RANDOM_SEED,
    pin_memory=False,
    include_test=False,
):
    """
    Create training and validation loaders.

    The test loader is excluded by default
    to prevent accidental use during training.
    """

    partitions = (
        PARTITIONS
        if include_test
        else ("train", "validation")
    )

    return {
        partition: create_data_loader(
            datasets[partition],
            batch_size=batch_size,
            seed=seed,
            pin_memory=pin_memory,
        )
        for partition in partitions
    }


def move_batch_to_device(
    batch,
    device,
    non_blocking=False,
):
    """
    Transfer only model inputs and targets.

    Global row indices remain on CPU.
    """

    features, targets, row_indices = batch

    return (
        features.to(
            device,
            non_blocking=non_blocking,
        ),
        targets.to(
            device,
            non_blocking=non_blocking,
        ),
        row_indices,
    )


def audit_datasets(data, datasets):

    print()
    print("PARTITION DATASET VALIDATION")
    print("-" * 65)

    session_sets = {}
    index_sets = {}

    constant_mask = data[
        "constant_feature_mask"
    ]

    for partition in PARTITIONS:

        dataset = datasets[partition]

        require(
            len(dataset)
            == EXPECTED_COUNTS[partition],
            f"{partition}: expected window count",
        )

        sessions = set(
            dataset.session_ids.tolist()
        )

        indices = set(
            dataset.row_indices.tolist()
        )

        session_sets[partition] = sessions
        index_sets[partition] = indices

        require(
            len(sessions)
            == EXPECTED_SESSION_COUNTS[partition],
            f"{partition}: expected session count",
        )

        require(
            len(indices) == len(dataset),
            f"{partition}: unique global row indices",
        )

        require(
            dataset.features.shape
            == (len(dataset), INPUT_SIZE),
            f"{partition}: feature tensor dimensions",
        )

        require(
            dataset.targets.shape
            == (len(dataset), OUTPUT_SIZE),
            f"{partition}: target tensor dimensions",
        )

        require(
            dataset.features.dtype
            == torch.float32,
            f"{partition}: float32 feature tensors",
        )

        require(
            dataset.targets.dtype
            == torch.int8,
            f"{partition}: int8 target tensors",
        )

        require(
            dataset.row_indices.dtype
            == torch.int64,
            f"{partition}: int64 row indices",
        )

        require(
            dataset.features.device.type == "cpu"
            and dataset.targets.device.type == "cpu",
            f"{partition}: tensors stored on CPU",
        )

        require(
            dataset.features.is_contiguous()
            and dataset.targets.is_contiguous(),
            f"{partition}: contiguous tensor storage",
        )

        global_indices = (
            dataset.row_indices.numpy()
        )

        require(
            np.all(
                data["partition_codes"][
                    global_indices
                ]
                == PARTITION_CODES[partition]
            ),
            f"{partition}: original partition preserved",
        )

        require(
            np.array_equal(
                dataset.targets.numpy(),
                data["y"][global_indices],
            ),
            f"{partition}: original labels preserved",
        )

        require(
            np.array_equal(
                dataset.session_ids,
                data["session_ids"][global_indices],
            ),
            f"{partition}: session metadata preserved",
        )

        require(
            np.array_equal(
                dataset.window_starts,
                data["window_starts"][global_indices],
            )
            and np.array_equal(
                dataset.window_ends,
                data["window_ends"][global_indices],
            ),
            f"{partition}: observation metadata preserved",
        )

        require(
            np.array_equal(
                dataset.features.numpy()[
                    :, ~constant_mask
                ],
                data["X"][global_indices][
                    :, ~constant_mask
                ],
            ),
            f"{partition}: nonconstant features unchanged",
        )

        require(
            np.all(
                dataset.features.numpy()[
                    :, constant_mask
                ] == 0.0
            ),
            f"{partition}: constant features masked",
        )

        features, targets, row_index = (
            dataset[0]
        )

        require(
            features.shape == (INPUT_SIZE,)
            and targets.shape == (OUTPUT_SIZE,)
            and row_index.ndim == 0,
            f"{partition}: individual sample dimensions",
        )

    for index, first in enumerate(
        PARTITIONS
    ):

        for second in PARTITIONS[
            index + 1:
        ]:

            require(
                session_sets[first].isdisjoint(
                    session_sets[second]
                ),
                f"{first}/{second}: no session overlap",
            )

            require(
                index_sets[first].isdisjoint(
                    index_sets[second]
                ),
                f"{first}/{second}: no row overlap",
            )

    combined_indices = set().union(
        *index_sets.values()
    )

    require(
        combined_indices
        == set(range(len(data["X"]))),
        "All original dataset rows assigned exactly once",
    )


def audit_batch_coverage(
    dataset,
    loader,
):
    """Verify every sample appears exactly once."""

    observed_indices = []

    observed_batches = 0

    maximum_batch_size = 0

    final_batch_size = 0

    all_shapes_valid = True

    all_dtypes_valid = True

    all_values_valid = True

    all_rows_aligned = True

    all_batches_have_targets = True

    global_indices = (
        dataset.row_indices.numpy()
    )

    # Global indices are sorted within each partition.
    # Searchsorted maps each shuffled row back to
    # its original partition-local position.

    for batch in loader:

        features, targets, row_indices = batch

        batch_size = features.shape[0]

        observed_batches += 1

        maximum_batch_size = max(
            maximum_batch_size,
            batch_size,
        )

        final_batch_size = batch_size

        all_shapes_valid &= (
            features.shape
            == (batch_size, INPUT_SIZE)
            and targets.shape
            == (batch_size, OUTPUT_SIZE)
            and row_indices.shape
            == (batch_size,)
        )

        all_dtypes_valid &= (
            features.dtype == torch.float32
            and targets.dtype == torch.int8
            and row_indices.dtype == torch.int64
        )

        all_values_valid &= bool(
            torch.isfinite(features).all().item()
            and (
                (targets == -1)
                | (targets == 0)
                | (targets == 1)
            ).all().item()
        )

        all_batches_have_targets &= bool(
            (targets != -1).any().item()
        )

        indices = row_indices.numpy()

        local_indices = np.searchsorted(
            global_indices,
            indices,
        )

        if (
            np.any(
                local_indices >= len(dataset)
            )
            or not np.array_equal(
                global_indices[local_indices],
                indices,
            )
        ):

            raise AssertionError(
                "Batch contains rows outside its partition"
            )

        all_rows_aligned &= bool(
            torch.equal(
                features,
                dataset.features[local_indices],
            )
            and torch.equal(
                targets,
                dataset.targets[local_indices],
            )
        )

        observed_indices.append(
            indices.copy()
        )

    observed_indices = np.concatenate(
        observed_indices
    )

    expected_batches = math.ceil(
        len(dataset) / loader.batch_size
    )

    expected_final_batch = (
        len(dataset) % loader.batch_size
        or loader.batch_size
    )

    partition = dataset.partition

    require(
        observed_batches == expected_batches,
        f"{partition}: expected batch count",
    )

    require(
        len(observed_indices) == len(dataset),
        f"{partition}: complete sample coverage",
    )

    require(
        len(np.unique(observed_indices))
        == len(dataset),
        f"{partition}: no duplicate samples",
    )

    require(
        np.array_equal(
            np.sort(observed_indices),
            global_indices,
        ),
        f"{partition}: exact original row coverage",
    )

    require(
        maximum_batch_size <= loader.batch_size,
        f"{partition}: maximum batch size respected",
    )

    require(
        final_batch_size == expected_final_batch,
        f"{partition}: final partial batch preserved",
    )

    require(
        all_shapes_valid,
        f"{partition}: all batch dimensions valid",
    )

    require(
        all_dtypes_valid,
        f"{partition}: all batch dtypes valid",
    )

    require(
        all_values_valid,
        f"{partition}: all batch values valid",
    )

    require(
        all_rows_aligned,
        f"{partition}: batch features and targets aligned",
    )

    require(
        all_batches_have_targets,
        f"{partition}: every batch has valid targets",
    )

    if partition == "train":

        require(
            not np.array_equal(
                observed_indices,
                global_indices,
            ),
            "Training sample order is shuffled",
        )

    else:

        require(
            np.array_equal(
                observed_indices,
                global_indices,
            ),
            f"{partition}: original sample order preserved",
        )

    return observed_indices, {
        "windows": len(dataset),
        "sessions": len(
            np.unique(dataset.session_ids)
        ),
        "batches": observed_batches,
        "batch_size": loader.batch_size,
        "final_batch_size": final_batch_size,
        "shuffled": partition == "train",
        "complete_coverage": True,
        "duplicate_samples": 0,
    }


def collect_loader_order(loader):
    """Collect global row indices without model inference."""

    return np.concatenate(
        [
            row_indices.numpy().copy()
            for _, _, row_indices in loader
        ]
    )


def audit_reproducibility(
    datasets,
    original_training_order,
    training_loader,
):

    print()
    print("SHUFFLING REPRODUCIBILITY")
    print("-" * 65)

    repeated_loader = create_data_loader(
        datasets["train"],
        seed=RANDOM_SEED,
    )

    repeated_order = collect_loader_order(
        repeated_loader
    )

    require(
        np.array_equal(
            original_training_order,
            repeated_order,
        ),
        "Same seed reproduces first training epoch",
    )

    second_epoch_order = collect_loader_order(
        training_loader
    )

    require(
        not np.array_equal(
            original_training_order,
            second_epoch_order,
        ),
        "Training order changes between epochs",
    )

    repeated_second_epoch = (
        collect_loader_order(
            repeated_loader
        )
    )

    require(
        np.array_equal(
            second_epoch_order,
            repeated_second_epoch,
        ),
        "Same seed reproduces second training epoch",
    )

    require(
        np.array_equal(
            np.sort(second_epoch_order),
            datasets["train"].row_indices.numpy(),
        ),
        "Second epoch preserves complete sample coverage",
    )

    alternate_loader = create_data_loader(
        datasets["train"],
        seed=RANDOM_SEED + 1,
    )

    alternate_order = collect_loader_order(
        alternate_loader
    )

    require(
        not np.array_equal(
            original_training_order,
            alternate_order,
        ),
        "Different seed changes training order",
    )

    require(
        np.array_equal(
            np.sort(alternate_order),
            datasets["train"].row_indices.numpy(),
        ),
        "Different seed preserves complete sample coverage",
    )


def run_masking_tests(constant_mask):

    print()
    print("CONSTANT FEATURE MASKING TESTS")
    print("-" * 65)

    original = np.ones(
        (2, INPUT_SIZE),
        dtype=np.float32,
    )

    original[:, constant_mask] = 999.0

    original_copy = original.copy()

    masked = apply_constant_feature_mask(
        original,
        constant_mask,
    )

    require(
        np.all(
            masked[:, constant_mask] == 0.0
        ),
        "Previously constant feature variation suppressed",
    )

    require(
        np.array_equal(
            masked[:, ~constant_mask],
            original[:, ~constant_mask],
        ),
        "Nonconstant features preserved",
    )

    require(
        np.array_equal(
            original,
            original_copy,
        ),
        "Masking does not modify source arrays",
    )

    require(
        masked.dtype == np.float32,
        "Masked features retain float32 dtype",
    )


def main():

    started = time.perf_counter()

    print("=" * 65)
    print("DRIVESENSE PARTITION-AWARE DATA LOADER")
    print("=" * 65)

    dataset_hash = verify_loader_inputs()

    print()
    print("LOADING NORMALIZED FEATURES")
    print("-" * 65)

    data = load_normalized_arrays()

    run_masking_tests(
        data["constant_feature_mask"]
    )

    datasets = create_datasets(data)

    audit_datasets(
        data,
        datasets,
    )

    default_loaders = create_data_loaders(
        datasets
    )

    require(
        set(default_loaders)
        == {"train", "validation"},
        "Test loader excluded from default training pipeline",
    )

    # Explicitly include the test loader for structural
    # verification only. No model evaluation is performed.

    loaders = create_data_loaders(
        datasets,
        include_test=True,
    )

    require(
        isinstance(
            loaders["train"].sampler,
            RandomSampler,
        ),
        "Training uses randomized sampling",
    )

    for partition in (
        "validation",
        "test",
    ):

        require(
            isinstance(
                loaders[partition].sampler,
                SequentialSampler,
            ),
            f"{partition}: sequential sampling",
        )

    print()
    print("COMPLETE BATCH COVERAGE AUDIT")
    print("-" * 65)

    statistics = {}

    training_order = None

    for partition in PARTITIONS:

        order, partition_stats = (
            audit_batch_coverage(
                datasets[partition],
                loaders[partition],
            )
        )

        statistics[partition] = (
            partition_stats
        )

        if partition == "train":

            training_order = order

    audit_reproducibility(
        datasets,
        training_order,
        loaders["train"],
    )

    print()
    print("DEVICE TRANSFER INTERFACE")
    print("-" * 65)

    batch = next(
        iter(default_loaders["train"])
    )

    moved = move_batch_to_device(
        batch,
        torch.device("cpu"),
    )

    require(
        all(
            tensor.device.type == "cpu"
            for tensor in moved
        ),
        "CPU batch transfer interface verified",
    )

    require(
        all(
            torch.equal(first, second)
            for first, second in zip(
                batch,
                moved,
            )
        ),
        "Device transfer preserves batch contents",
    )

    require(
        moved[2] is batch[2],
        "Row metadata remains on CPU",
    )

    require(
        calculate_sha256(NORMALIZED_PATH)
        == dataset_hash,
        "Normalized dataset remains unchanged",
    )

    constant_features = [
        name
        for name, constant in zip(
            FEATURE_NAMES,
            data["constant_feature_mask"],
        )
        if constant
    ]

    tensor_storage_bytes = sum(
        tensor.numel()
        * tensor.element_size()
        for dataset in datasets.values()
        for tensor in (
            dataset.features,
            dataset.targets,
            dataset.row_indices,
        )
    )

    elapsed = time.perf_counter() - started

    report = {
        "validation_stage": "19.5.3",
        "data_loader_validation": "passed",
        "loader_version": LOADER_VERSION,
        "dataset_version": DATASET_VERSION,
        "feature_version": FEATURE_VERSION,
        "normalization_version": NORMALIZATION_VERSION,
        "model_version": MODEL_VERSION,
        "architecture_version": ARCHITECTURE_VERSION,
        "loss_version": LOSS_VERSION,
        "normalized_dataset_fingerprint": dataset_hash,
        "random_seed": RANDOM_SEED,
        "batch_size": BATCH_SIZE,
        "num_workers": 0,
        "drop_last": False,
        "input_size": INPUT_SIZE,
        "output_size": OUTPUT_SIZE,
        "feature_dtype": "float32",
        "target_dtype": "int8",
        "row_index_dtype": "int64",
        "constant_feature_masking": True,
        "constant_features": constant_features,
        "constant_feature_mask": (
            data["constant_feature_mask"].tolist()
        ),
        "partitions": statistics,
        "training_shuffle_reproducible": True,
        "training_order_changes_each_epoch": True,
        "cross_partition_session_overlap": False,
        "cross_partition_row_overlap": False,
        "test_loader_included_by_default": False,
        "test_model_evaluation_performed": False,
        "tensor_storage_bytes": tensor_storage_bytes,
        "validation_device": "cpu",
        "cuda_available": torch.cuda.is_available(),
        "cuda_transfer_validated": False,
        "model_training_started": False,
        "optimizer_steps": 0,
        "execution_time_seconds": round(elapsed, 3),
        "limitations": [
            "Constant feature masking must also be applied during inference",
            "Dataset tensors are held in CPU memory",
            "Tensor storage excludes metadata and temporary allocations",
            "Single-process data loading selected for Windows compatibility",
            "Pinned memory and CUDA transfer not validated yet",
            "Test partition accessed for structural validation only",
            "No predictive performance established",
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
    print("DATA LOADER SUMMARY")
    print("=" * 65)

    for partition in PARTITIONS:

        stats = statistics[partition]

        print()
        print(partition.upper())

        print(
            f"  Sessions: "
            f"{stats['sessions']:,}"
        )

        print(
            f"  Windows: "
            f"{stats['windows']:,}"
        )

        print(
            f"  Batches: "
            f"{stats['batches']:,}"
        )

        print(
            f"  Batch size: "
            f"{stats['batch_size']}"
        )

        print(
            f"  Final batch: "
            f"{stats['final_batch_size']}"
        )

        print(
            f"  Shuffled: "
            f"{stats['shuffled']}"
        )

    print()
    print("MASKED CONSTANT FEATURES")

    for name in constant_features:

        print(f"  {name}")

    print()
    print(
        f"Tensor storage: "
        f"{tensor_storage_bytes / 1024**2:.2f} MiB"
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
    print("Complete batch coverage: VERIFIED")
    print("Deterministic shuffling: VERIFIED")
    print("Cross-partition session overlap: NONE")
    print("Cross-partition row overlap: NONE")
    print("Dropped samples: NONE")
    print("Duplicate samples: NONE")
    print("Test loader included by default: NO")
    print("Test model evaluation: NOT PERFORMED")
    print("CUDA transfer validation: NOT PERFORMED")
    print("Optimizer steps: 0")
    print("Model training: NOT STARTED")
    print("Original dataset modifications: NONE")
    print("Production database writes: NONE")

    print()
    print("=" * 65)
    print("ALL DATA LOADER TESTS PASSED")
    print("=" * 65)


if __name__ == "__main__":
    main()
