
"""
DriveSense V1
Stage 19.10.1 - Embedded Neural Network Export

Exports the frozen predictive model into native C++.
No retraining, quantization, or threshold optimization.
"""

import json
import time

import numpy as np
import torch
from torch import nn

from ai.config import (
    AI_DIR,
    REPORT_DIR,
    MODEL_VERSION,
    PREDICTION_TARGETS,
    OBSERVATION_WINDOW_SECONDS,
    PREDICTION_HORIZON_SECONDS,
    WINDOW_STRIDE_SECONDS,
    MIN_VALID_SENSOR_RATIO,
)

from ai.checkpoint import (
    BEST_CHECKPOINT_PATH,
    load_checkpoint,
    restore_model,
)

from ai.normalize_features import NORMALIZED_PATH

from ai.temporal_features import (
    FEATURE_NAMES,
    FEATURE_COUNT,
)

from ai.data_loader import (
    load_normalized_arrays,
    DriveSenseDataset,
)

from ai.validate_dataset import (
    calculate_sha256,
    require,
)


EXPORT_VERSION = "1.0.0"

EXPORT_DIR = AI_DIR / "embedded"

HEADER_PATH = (
    EXPORT_DIR / "drivesense_model_data.h"
)

MANIFEST_PATH = (
    EXPORT_DIR / "embedded_model_manifest.json"
)

VECTORS_PATH = (
    EXPORT_DIR / "embedded_test_vectors.npz"
)

REPORT_PATH = (
    REPORT_DIR / "embedded_export_report.json"
)

CONFIG_PATH = (
    REPORT_DIR / "frozen_prediction_configuration.json"
)

EVALUATION_PATH = (
    REPORT_DIR / "independent_test_evaluation.json"
)

EXPECTED_SIZES = (108, 64, 32, 16, 3)

EXPECTED_PARAMETERS = 9635

PARITY_SAMPLES = 1024

SCORE_ATOL = 1e-5

LOGIT_ATOL = 1e-4


def read_json(path):

    with path.open(
        "r",
        encoding="utf-8",
    ) as file:

        return json.load(file)


def write_json(path, payload):

    temporary = path.with_suffix(
        path.suffix + ".tmp"
    )

    temporary.write_text(
        json.dumps(
            payload,
            indent=4,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    temporary.replace(path)


def verify_frozen_inputs():

    protected_paths = (
        BEST_CHECKPOINT_PATH,
        NORMALIZED_PATH,
        CONFIG_PATH,
        EVALUATION_PATH,
    )

    fingerprints = {}

    for path in protected_paths:

        require(
            path.exists(),
            f"Required artifact exists: {path.name}",
        )

        fingerprints[path] = calculate_sha256(path)

    configuration = read_json(CONFIG_PATH)

    evaluation = read_json(EVALUATION_PATH)

    dataset_hash = fingerprints[NORMALIZED_PATH]

    checkpoint_hash = fingerprints[
        BEST_CHECKPOINT_PATH
    ]

    config_hash = fingerprints[CONFIG_PATH]

    require(
        configuration["configuration_status"]
        == "frozen_experimental",
        "Experimental configuration is frozen",
    )

    require(
        configuration["dataset_fingerprint"]
        == dataset_hash,
        "Configuration dataset fingerprint verified",
    )

    require(
        configuration["checkpoint_fingerprint"]
        == checkpoint_hash,
        "Configuration checkpoint fingerprint verified",
    )

    require(
        evaluation["configuration_fingerprint"]
        == config_hash,
        "Independent evaluation configuration verified",
    )

    require(
        evaluation["checkpoint_fingerprint"]
        == checkpoint_hash,
        "Independent evaluation checkpoint verified",
    )

    require(
        evaluation["normalized_dataset_fingerprint"]
        == dataset_hash,
        "Independent evaluation dataset verified",
    )

    require(
        evaluation["configuration_frozen_before_test"]
        and not evaluation[
            "configuration_modified_after_test"
        ],
        "Frozen configuration integrity verified",
    )

    require(
        evaluation["ready_for_experimental_integration"],
        "Model approved for experimental integration",
    )

    require(
        configuration["prediction_horizon_seconds"]
        == PREDICTION_HORIZON_SECONDS,
        "Prediction horizon verified",
    )

    require(
        configuration["prediction_stride_seconds"]
        == WINDOW_STRIDE_SECONDS,
        "Prediction interval verified",
    )

    require(
        not configuration["real_vehicle_approved"],
        "Real vehicle deployment remains disabled",
    )

    return (
        configuration,
        fingerprints,
        dataset_hash,
    )


def extract_layers(model):

    modules = list(model.network)

    expected_types = (
        nn.Linear,
        nn.ReLU,
        nn.Dropout,
        nn.Linear,
        nn.ReLU,
        nn.Dropout,
        nn.Linear,
        nn.ReLU,
        nn.Dropout,
        nn.Linear,
    )

    require(
        tuple(type(m) for m in modules)
        == expected_types,
        "Exact neural network structure verified",
    )

    require(
        not model.training,
        "Model is in evaluation mode",
    )

    layers = []

    for module in modules:

        if not isinstance(module, nn.Linear):
            continue

        require(
            module.weight.dtype == torch.float32
            and module.bias.dtype == torch.float32,
            "Layer parameters use float32",
        )

        weights = (
            module.weight.detach()
            .cpu()
            .numpy()
            .copy()
        )

        biases = (
            module.bias.detach()
            .cpu()
            .numpy()
            .copy()
        )

        require(
            np.isfinite(weights).all()
            and np.isfinite(biases).all(),
            "Layer parameters are finite",
        )

        layers.append({
            "input_size": module.in_features,
            "output_size": module.out_features,
            "weights": weights,
            "biases": biases,
        })

    sizes = (
        layers[0]["input_size"],
        *[
            layer["output_size"]
            for layer in layers
        ],
    )

    require(
        sizes == EXPECTED_SIZES,
        "Embedded architecture dimensions verified",
    )

    for first, second in zip(
        layers,
        layers[1:],
    ):

        require(
            first["output_size"]
            == second["input_size"],
            "Adjacent layer dimensions verified",
        )

    parameter_count = sum(
        layer["weights"].size
        + layer["biases"].size
        for layer in layers
    )

    require(
        parameter_count == EXPECTED_PARAMETERS,
        "All 9,635 trained parameters extracted",
    )

    return layers


def extract_preprocessing(checkpoint):

    preprocessing = checkpoint["preprocessing"]

    require(
        tuple(preprocessing["feature_names"])
        == tuple(FEATURE_NAMES),
        "Exact feature ordering verified",
    )

    require(
        preprocessing["fitted_partition"] == "train",
        "Normalization fitted on training data only",
    )

    means = (
        preprocessing["means"]
        .cpu()
        .numpy()
        .astype(np.float64)
    )

    scales = (
        preprocessing["scales"]
        .cpu()
        .numpy()
        .astype(np.float64)
    )

    mask = (
        preprocessing["constant_feature_mask"]
        .cpu()
        .numpy()
        .astype(bool)
    )

    require(
        means.shape
        == scales.shape
        == mask.shape
        == (FEATURE_COUNT,),
        "Normalization dimensions verified",
    )

    require(
        np.isfinite(means).all()
        and np.isfinite(scales).all()
        and np.all(scales > 0),
        "Normalization parameters verified",
    )

    return means, scales, mask


def extract_configuration(configuration):

    thresholds = []

    persistence = []

    for target in PREDICTION_TARGETS:

        settings = configuration["targets"][target]

        require(
            settings["method"] == "hybrid_and",
            f"{target}: frozen hybrid method verified",
        )

        require(
            settings["physical_margin_threshold"] == 0,
            f"{target}: physical threshold verified",
        )

        threshold = float(
            settings["ai_threshold"]
        )

        windows = int(
            settings["persistence_windows"]
        )

        require(
            0 <= threshold <= 1
            and windows >= 1,
            f"{target}: operational settings verified",
        )

        thresholds.append(threshold)

        persistence.append(windows)

    return (
        np.asarray(thresholds, dtype=np.float64),
        np.asarray(persistence, dtype=np.int32),
    )


def float_literal(value):

    return f"{float(value):.9e}f"


def double_literal(value):

    return f"{float(value):.17e}"


def cpp_array(
    name,
    values,
    cpp_type,
    formatter,
):

    values = np.asarray(values).reshape(-1)

    formatted = [
        formatter(value)
        for value in values
    ]

    lines = []

    for start in range(
        0,
        len(formatted),
        6,
    ):

        lines.append(
            "    "
            + ", ".join(
                formatted[start:start + 6]
            )
            + ","
        )

    return (
        f"static const {cpp_type} "
        f"{name}[{len(formatted)}] = {{\n"
        + "\n".join(lines)
        + "\n};\n"
    )


def verify_literal_roundtrip(
    layers,
    means,
    scales,
    thresholds,
):

    for layer in layers:

        for key in ("weights", "biases"):

            original = layer[key].reshape(-1)

            restored = np.asarray(
                [
                    float(float_literal(v)[:-1])
                    for v in original
                ],
                dtype=np.float32,
            )

            require(
                np.array_equal(original, restored),
                f"Float32 {key} serialization exact",
            )

    for name, original in (
        ("means", means),
        ("scales", scales),
        ("thresholds", thresholds),
    ):

        restored = np.asarray(
            [
                float(double_literal(v))
                for v in original
            ],
            dtype=np.float64,
        )

        require(
            np.array_equal(original, restored),
            f"Double precision {name} serialization exact",
        )


def generate_header(
    layers,
    means,
    scales,
    mask,
    thresholds,
    persistence,
    fingerprints,
):

    sections = [
        "// DriveSense V1",
        "// Automatically generated. Do not edit.",
        "// Experimental bench model only.",
        "// Not validated for real vehicle deployment.",
        "#pragma once",
        "#include <stdint.h>",
        "",
        "namespace drivesense_model {",
        "",
        f'static const char MODEL_VERSION[] = "{MODEL_VERSION}";',
        f'static const char EXPORT_VERSION[] = "{EXPORT_VERSION}";',
        (
            'static const char CHECKPOINT_SHA256[] = "'
            + fingerprints[BEST_CHECKPOINT_PATH]
            + '";'
        ),
        (
            'static const char CONFIGURATION_SHA256[] = "'
            + fingerprints[CONFIG_PATH]
            + '";'
        ),
        "",
        "static constexpr int INPUT_SIZE = 108;",
        "static constexpr int HIDDEN_1_SIZE = 64;",
        "static constexpr int HIDDEN_2_SIZE = 32;",
        "static constexpr int HIDDEN_3_SIZE = 16;",
        "static constexpr int OUTPUT_SIZE = 3;",
        "static constexpr int PARAMETER_COUNT = 9635;",
        (
            "static constexpr int OBSERVATION_SECONDS = "
            f"{OBSERVATION_WINDOW_SECONDS};"
        ),
        (
            "static constexpr int PREDICTION_HORIZON = "
            f"{PREDICTION_HORIZON_SECONDS};"
        ),
        (
            "static constexpr int PREDICTION_INTERVAL = "
            f"{WINDOW_STRIDE_SECONDS};"
        ),
        (
            "static constexpr double MIN_VALID_RATIO = "
            f"{double_literal(MIN_VALID_SENSOR_RATIO)};"
        ),
        "static constexpr bool REAL_VEHICLE_APPROVED = false;",
        "",
    ]

    for index, layer in enumerate(
        layers,
        start=1,
    ):

        sections.append(
            cpp_array(
                f"LAYER_{index}_WEIGHTS",
                layer["weights"],
                "float",
                float_literal,
            )
        )

        sections.append(
            cpp_array(
                f"LAYER_{index}_BIASES",
                layer["biases"],
                "float",
                float_literal,
            )
        )

    sections.extend([
        cpp_array(
            "NORMALIZATION_MEANS",
            means,
            "double",
            double_literal,
        ),
        cpp_array(
            "NORMALIZATION_SCALES",
            scales,
            "double",
            double_literal,
        ),
        cpp_array(
            "CONSTANT_FEATURE_MASK",
            mask,
            "uint8_t",
            lambda value: str(int(value)),
        ),
        cpp_array(
            "AI_THRESHOLDS",
            thresholds,
            "double",
            double_literal,
        ),
        cpp_array(
            "PERSISTENCE_WINDOWS",
            persistence,
            "uint8_t",
            lambda value: str(int(value)),
        ),
    ])

    sections.append(
        "static const char* const FEATURE_NAMES[108] = {"
    )

    for name in FEATURE_NAMES:

        sections.append(
            f'    "{name}",'
        )

    sections.append("};")

    sections.append(
        "static const char* const TARGET_NAMES[3] = {"
    )

    for target in PREDICTION_TARGETS:

        sections.append(
            f'    "{target}",'
        )

    sections.append("};")

    sections.append(
        "} // namespace drivesense_model"
    )

    return "\n".join(sections) + "\n"


def embedded_reference_forward(
    features,
    layers,
):

    # Explicit float32 accumulation approximates
    # the future native C++ implementation.

    activation = np.asarray(
        features,
        dtype=np.float32,
    )

    for index, layer in enumerate(layers):

        weights = layer["weights"]

        biases = layer["biases"]

        output = np.broadcast_to(
            biases,
            (
                len(activation),
                len(biases),
            ),
        ).copy()

        for column in range(
            layer["input_size"]
        ):

            output += (
                activation[:, column, None]
                * weights[None, :, column]
            )

        if index < len(layers) - 1:

            output = np.maximum(
                output,
                np.float32(0),
            )

        activation = output

    logits = activation

    scores = np.empty_like(logits)

    positive = logits >= 0

    scores[positive] = (
        1.0
        / (
            1.0
            + np.exp(-logits[positive])
        )
    )

    negative_exp = np.exp(
        logits[~positive]
    )

    scores[~positive] = (
        negative_exp
        / (1.0 + negative_exp)
    )

    return logits, scores


def run_parity_tests(
    model,
    layers,
    thresholds,
    means,
    scales,
    mask,
):

    data = load_normalized_arrays()

    validation = DriveSenseDataset(
        data,
        "validation",
    )

    del data

    indices = np.linspace(
        0,
        len(validation) - 1,
        min(
            PARITY_SAMPLES,
            len(validation),
        ),
        dtype=np.int64,
    )

    features = (
        validation.features[indices]
        .cpu()
        .numpy()
        .copy()
    )

    require(
        features.shape[1] == FEATURE_COUNT,
        "Validation feature dimensions verified",
    )

    require(
        np.isfinite(features).all(),
        "Validation features are finite",
    )

    require(
        np.all(features[:, mask] == 0),
        "Constant features correctly masked",
    )

    # Reconstruct raw feature vectors for
    # future embedded normalization tests.
    # These are not raw telemetry recordings.

    raw_features = (
        features.astype(np.float64)
        * scales
        + means
    )

    reconstructed = (
        (raw_features - means)
        / scales
    ).astype(np.float32)

    reconstructed[:, mask] = 0

    require(
        np.allclose(
            features,
            reconstructed,
            rtol=1e-6,
            atol=1e-6,
        ),
        "Normalization round-trip verified",
    )

    with torch.inference_mode():

        reference_logits = model(
            torch.from_numpy(features)
        ).cpu().numpy()

        reference_scores = torch.sigmoid(
            torch.from_numpy(reference_logits)
        ).numpy()

    embedded_logits, embedded_scores = (
        embedded_reference_forward(
            reconstructed,
            layers,
        )
    )

    logit_error = np.abs(
        reference_logits - embedded_logits
    )

    score_error = np.abs(
        reference_scores - embedded_scores
    )

    require(
        np.isfinite(embedded_logits).all()
        and np.isfinite(embedded_scores).all(),
        "Embedded reference outputs are finite",
    )

    require(
        np.allclose(
            reference_logits,
            embedded_logits,
            rtol=1e-5,
            atol=LOGIT_ATOL,
        ),
        "Embedded reference logit parity passed",
    )

    require(
        np.allclose(
            reference_scores,
            embedded_scores,
            rtol=1e-5,
            atol=SCORE_ATOL,
        ),
        "Embedded reference score parity passed",
    )

    reference_decisions = (
        reference_scores.astype(np.float64)
        >= thresholds
    )

    embedded_decisions = (
        embedded_scores.astype(np.float64)
        >= thresholds
    )

    mismatches = int(
        np.count_nonzero(
            reference_decisions
            != embedded_decisions
        )
    )

    require(
        mismatches == 0,
        "Frozen AI threshold decisions match",
    )

    vectors = {
        "raw_features": raw_features,
        "normalized_features": features,
        "reference_logits": reference_logits,
        "reference_scores": reference_scores,
        "embedded_reference_logits": embedded_logits,
        "embedded_reference_scores": embedded_scores,
        "reference_ai_decisions": reference_decisions,
        "validation_indices": indices,
        "feature_names": np.asarray(FEATURE_NAMES),
        "target_names": np.asarray(PREDICTION_TARGETS),
        "partition": np.asarray("validation"),
    }

    statistics = {
        "validation_samples": len(features),
        "output_scores_compared": int(
            reference_scores.size
        ),
        "maximum_logit_error": float(
            logit_error.max()
        ),
        "mean_logit_error": float(
            logit_error.mean()
        ),
        "maximum_score_error": float(
            score_error.max()
        ),
        "mean_score_error": float(
            score_error.mean()
        ),
        "ai_threshold_decision_mismatches": mismatches,
        "logit_absolute_tolerance": LOGIT_ATOL,
        "score_absolute_tolerance": SCORE_ATOL,
    }

    return vectors, statistics


def main():

    started = time.perf_counter()

    print("=" * 80)
    print("DRIVESENSE EMBEDDED MODEL EXPORT")
    print("=" * 80)

    (
        configuration,
        fingerprints,
        dataset_hash,
    ) = verify_frozen_inputs()

    checkpoint = load_checkpoint(
        BEST_CHECKPOINT_PATH,
        dataset_hash,
    )

    model, optimizer = restore_model(
        checkpoint,
        device="cpu",
        restore_optimizer=False,
    )

    require(
        optimizer is None,
        "Inference-only model restored",
    )

    layers = extract_layers(model)

    means, scales, mask = (
        extract_preprocessing(checkpoint)
    )

    thresholds, persistence = (
        extract_configuration(configuration)
    )

    require(
        np.all(persistence <= 255),
        "Persistence fits embedded uint8 storage",
    )

    verify_literal_roundtrip(
        layers,
        means,
        scales,
        thresholds,
    )

    print()
    print("NUMERICAL PARITY TESTS")
    print("-" * 80)

    vectors, statistics = run_parity_tests(
        model,
        layers,
        thresholds,
        means,
        scales,
        mask,
    )

    header = generate_header(
        layers,
        means,
        scales,
        mask,
        thresholds,
        persistence,
        fingerprints,
    )

    for path, fingerprint in fingerprints.items():

        require(
            calculate_sha256(path) == fingerprint,
            f"Original artifact unchanged: {path.name}",
        )

    EXPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_header = HEADER_PATH.with_suffix(
        ".h.tmp"
    )

    temporary_header.write_text(
        header,
        encoding="utf-8",
    )

    temporary_header.replace(HEADER_PATH)

    temporary_vectors = VECTORS_PATH.with_suffix(
        ".tmp.npz"
    )

    np.savez_compressed(
        temporary_vectors,
        **vectors,
    )

    temporary_vectors.replace(VECTORS_PATH)

    parameter_bytes = sum(
        layer["weights"].nbytes
        + layer["biases"].nbytes
        for layer in layers
    )

    normalization_bytes = (
        means.nbytes
        + scales.nbytes
        + mask.astype(np.uint8).nbytes
    )

    configuration_bytes = (
        thresholds.nbytes
        + persistence.astype(np.uint8).nbytes
    )

    numeric_payload_bytes = (
        parameter_bytes
        + normalization_bytes
        + configuration_bytes
    )

    manifest = {
        "export_version": EXPORT_VERSION,
        "model_version": MODEL_VERSION,
        "export_status": "completed",
        "architecture": list(EXPECTED_SIZES),
        "parameter_count": EXPECTED_PARAMETERS,
        "parameter_dtype": "float32",
        "normalization_dtype": "float64",
        "threshold_dtype": "float64",
        "parameter_bytes": parameter_bytes,
        "normalization_bytes": normalization_bytes,
        "configuration_bytes": configuration_bytes,
        "numeric_payload_bytes": numeric_payload_bytes,
        "feature_names": list(FEATURE_NAMES),
        "prediction_targets": list(PREDICTION_TARGETS),
        "ai_thresholds": thresholds.tolist(),
        "persistence_windows": persistence.tolist(),
        "observation_seconds": OBSERVATION_WINDOW_SECONDS,
        "prediction_horizon_seconds": (
            PREDICTION_HORIZON_SECONDS
        ),
        "prediction_stride_seconds": WINDOW_STRIDE_SECONDS,
        "minimum_valid_sensor_ratio": MIN_VALID_SENSOR_RATIO,
        "constant_feature_mask": mask.tolist(),
        "checkpoint_fingerprint": fingerprints[
            BEST_CHECKPOINT_PATH
        ],
        "configuration_fingerprint": fingerprints[
            CONFIG_PATH
        ],
        "dataset_fingerprint": dataset_hash,
        "header_fingerprint": calculate_sha256(
            HEADER_PATH
        ),
        "test_vectors_fingerprint": calculate_sha256(
            VECTORS_PATH
        ),
        "quantization_applied": False,
        "model_retrained": False,
        "thresholds_modified": False,
        "real_vehicle_approved": False,
    }

    write_json(
        MANIFEST_PATH,
        manifest,
    )

    elapsed = time.perf_counter() - started

    report = {
        "validation_stage": "19.10.1",
        "embedded_export_status": "passed",
        **manifest,
        "parity_statistics": statistics,
        "float_serialization_verified": True,
        "normalization_roundtrip_verified": True,
        "python_reference_parity_verified": True,
        "native_cpp_execution_verified": False,
        "embedded_feature_extraction_verified": False,
        "embedded_hybrid_decisions_verified": False,
        "esp32_inference_verified": False,
        "original_artifacts_unchanged": True,
        "independent_test_re_evaluated": False,
        "ready_for_native_cpp_implementation": True,
        "execution_time_seconds": round(elapsed, 3),
        "limitations": [
            "Numerical parity tested using Python reference",
            "Native C++ execution not yet tested",
            "ESP32 memory and execution time not measured",
            "Numeric payload excludes metadata and runtime buffers",
            "Full hybrid warning parity not yet tested",
            "Scores are not calibrated probabilities",
            "Real vehicle validation not performed",
        ],
    }

    write_json(
        REPORT_PATH,
        report,
    )

    print()
    print("=" * 80)
    print("EMBEDDED EXPORT SUMMARY")
    print("=" * 80)

    print(
        "Architecture: "
        + " -> ".join(
            str(size)
            for size in EXPECTED_SIZES
        )
    )

    print(
        f"Parameters: {EXPECTED_PARAMETERS:,}"
    )

    print(
        f"Parameter storage: "
        f"{parameter_bytes:,} bytes"
    )

    print(
        f"Normalization storage: "
        f"{normalization_bytes:,} bytes"
    )

    print(
        f"Numeric payload: "
        f"{numeric_payload_bytes:,} bytes"
    )

    print(
        f"Numeric payload: "
        f"{numeric_payload_bytes / 1024:.2f} KiB"
    )

    print(
        f"Validation samples: "
        f"{statistics['validation_samples']:,}"
    )

    print(
        f"Output scores compared: "
        f"{statistics['output_scores_compared']:,}"
    )

    print(
        f"Maximum logit error: "
        f"{statistics['maximum_logit_error']:.10f}"
    )

    print(
        f"Maximum score error: "
        f"{statistics['maximum_score_error']:.10f}"
    )

    print(
        f"Threshold decision mismatches: "
        f"{statistics['ai_threshold_decision_mismatches']}"
    )

    print()
    print(f"Generated header: {HEADER_PATH}")
    print(f"Export manifest: {MANIFEST_PATH}")
    print(f"Test vectors: {VECTORS_PATH}")
    print(f"Export report: {REPORT_PATH}")

    print()
    print("Model retrained: NO")
    print("Thresholds modified: NO")
    print("Quantization applied: NO")
    print("Independent test re-evaluated: NO")
    print("Original artifacts modified: NO")
    print("Python reference parity: PASSED")
    print("Native C++ execution: NOT YET TESTED")
    print("ESP32 execution: NOT YET TESTED")

    print(
        f"Execution time: {elapsed:.2f}s"
    )

    print()
    print("=" * 80)
    print("STAGE 19.10.1 EXPORT COMPLETE")
    print("READY FOR NATIVE C++ IMPLEMENTATION")
    print("=" * 80)


if __name__ == "__main__":
    main()
