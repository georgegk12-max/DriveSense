
"""
DriveSense V1
Stage 19.10.4 - Native C++ Inference Validation

Validates the compiled C++ inference engine against
the frozen PyTorch validation reference vectors.

No retraining or threshold optimization.
"""

import json
import re
import struct
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np

from ai.config import (
    AI_DIR,
    REPORT_DIR,
    MODEL_VERSION,
    PREDICTION_TARGETS,
)

from ai.temporal_features import (
    FEATURE_NAMES,
    FEATURE_COUNT,
)

from ai.checkpoint import BEST_CHECKPOINT_PATH

from ai.normalize_features import NORMALIZED_PATH

from ai.validate_dataset import (
    calculate_sha256,
    require,
)


VALIDATION_VERSION = "1.0.0"

EMBEDDED_DIR = AI_DIR / "embedded"

HEADER_PATH = (
    EMBEDDED_DIR / "drivesense_model_data.h"
)

ENGINE_PATH = (
    EMBEDDED_DIR / "drivesense_inference.h"
)

SOURCE_PATH = (
    EMBEDDED_DIR / "test_inference.cpp"
)

EXECUTABLE_PATH = (
    EMBEDDED_DIR / "test_inference.exe"
)

MANIFEST_PATH = (
    EMBEDDED_DIR / "embedded_model_manifest.json"
)

VECTORS_PATH = (
    EMBEDDED_DIR / "embedded_test_vectors.npz"
)

CONFIG_PATH = (
    REPORT_DIR / "frozen_prediction_configuration.json"
)

EXPORT_REPORT_PATH = (
    REPORT_DIR / "embedded_export_report.json"
)

EVALUATION_PATH = (
    REPORT_DIR / "independent_test_evaluation.json"
)

REPORT_PATH = (
    REPORT_DIR / "native_inference_validation.json"
)

INPUT_MAGIC = b"DSAI0001"

OUTPUT_MAGIC = b"DSAO0001"

OUTPUT_SIZE = 3

FEATURE_ATOL = 1e-6

LOGIT_ATOL = 1e-4

SCORE_ATOL = 1e-5

RELATIVE_TOLERANCE = 1e-5


def read_json(path):

    return json.loads(
        path.read_text(encoding="utf-8")
    )


def write_json_atomic(path, payload):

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


def verify_inputs():

    paths = (
        HEADER_PATH,
        ENGINE_PATH,
        SOURCE_PATH,
        EXECUTABLE_PATH,
        MANIFEST_PATH,
        VECTORS_PATH,
        CONFIG_PATH,
        EXPORT_REPORT_PATH,
        EVALUATION_PATH,
        BEST_CHECKPOINT_PATH,
        NORMALIZED_PATH,
    )

    fingerprints = {}

    for path in paths:

        require(
            path.exists(),
            f"Required artifact exists: {path.name}",
        )

        fingerprints[path] = calculate_sha256(path)

    manifest = read_json(MANIFEST_PATH)

    export_report = read_json(EXPORT_REPORT_PATH)

    evaluation = read_json(EVALUATION_PATH)

    require(
        manifest["export_status"] == "completed",
        "Embedded export completed",
    )

    require(
        export_report["embedded_export_status"]
        == "passed",
        "Embedded export validation passed",
    )

    require(
        export_report["python_reference_parity_verified"],
        "Python reference parity established",
    )

    require(
        manifest["model_version"] == MODEL_VERSION,
        "Model version verified",
    )

    require(
        manifest["architecture"]
        == [108, 64, 32, 16, 3],
        "Embedded architecture verified",
    )

    require(
        manifest["parameter_count"] == 9635,
        "Embedded parameter count verified",
    )

    require(
        manifest["header_fingerprint"]
        == fingerprints[HEADER_PATH],
        "Generated model header fingerprint verified",
    )

    require(
        manifest["test_vectors_fingerprint"]
        == fingerprints[VECTORS_PATH],
        "Validation vector fingerprint verified",
    )

    require(
        manifest["checkpoint_fingerprint"]
        == fingerprints[BEST_CHECKPOINT_PATH],
        "Original checkpoint fingerprint verified",
    )

    require(
        manifest["dataset_fingerprint"]
        == fingerprints[NORMALIZED_PATH],
        "Original dataset fingerprint verified",
    )

    require(
        manifest["configuration_fingerprint"]
        == fingerprints[CONFIG_PATH],
        "Frozen configuration fingerprint verified",
    )

    require(
        evaluation["configuration_fingerprint"]
        == fingerprints[CONFIG_PATH],
        "Independent evaluation configuration verified",
    )

    require(
        evaluation["checkpoint_fingerprint"]
        == fingerprints[BEST_CHECKPOINT_PATH],
        "Independent evaluation checkpoint verified",
    )

    require(
        evaluation["normalized_dataset_fingerprint"]
        == fingerprints[NORMALIZED_PATH],
        "Independent evaluation dataset verified",
    )

    require(
        manifest["feature_names"]
        == list(FEATURE_NAMES),
        "Feature ordering verified",
    )

    require(
        manifest["prediction_targets"]
        == list(PREDICTION_TARGETS),
        "Prediction target ordering verified",
    )

    require(
        not manifest["model_retrained"]
        and not manifest["thresholds_modified"]
        and not manifest["quantization_applied"],
        "Original model configuration preserved",
    )

    require(
        not manifest["real_vehicle_approved"],
        "Real vehicle deployment remains disabled",
    )

    latest_source_time = max(
        path.stat().st_mtime_ns
        for path in (
            HEADER_PATH,
            ENGINE_PATH,
            SOURCE_PATH,
        )
    )

    require(
        EXECUTABLE_PATH.stat().st_mtime_ns
        >= latest_source_time,
        "Executable is not older than source files",
    )

    return manifest, fingerprints


def load_vectors(manifest):

    with np.load(
        VECTORS_PATH,
        allow_pickle=False,
    ) as archive:

        vectors = {
            name: archive[name].copy()
            for name in archive.files
        }

    require(
        vectors["partition"].item()
        == "validation",
        "Only validation vectors selected",
    )

    require(
        vectors["feature_names"].tolist()
        == list(FEATURE_NAMES),
        "Validation feature ordering verified",
    )

    require(
        vectors["target_names"].tolist()
        == list(PREDICTION_TARGETS),
        "Validation target ordering verified",
    )

    raw = vectors["raw_features"]

    normalized = vectors["normalized_features"]

    logits = vectors["reference_logits"]

    scores = vectors["reference_scores"]

    decisions = vectors["reference_ai_decisions"]

    count = len(raw)

    require(
        count == 1024,
        "Expected 1,024 validation observations",
    )

    require(
        raw.shape
        == normalized.shape
        == (count, FEATURE_COUNT),
        "Input vector dimensions verified",
    )

    require(
        logits.shape
        == scores.shape
        == decisions.shape
        == (count, OUTPUT_SIZE),
        "Reference output dimensions verified",
    )

    require(
        raw.dtype == np.float64,
        "Raw features use float64",
    )

    require(
        normalized.dtype == np.float32
        and logits.dtype == np.float32
        and scores.dtype == np.float32,
        "Reference arrays use float32",
    )

    require(
        decisions.dtype == np.bool_,
        "Reference decisions use boolean values",
    )

    require(
        all(
            np.isfinite(array).all()
            for array in (
                raw,
                normalized,
                logits,
                scores,
            )
        ),
        "All reference vectors are finite",
    )

    require(
        np.all(
            (scores >= 0)
            & (scores <= 1)
        ),
        "Reference scores are bounded",
    )

    thresholds = np.asarray(
        manifest["ai_thresholds"],
        dtype=np.float64,
    )

    require(
        np.array_equal(
            scores.astype(np.float64)
            >= thresholds,
            decisions,
        ),
        "Frozen reference decisions reproduced",
    )

    return vectors


def write_binary_input(path, raw_features):

    raw = np.ascontiguousarray(
        raw_features,
        dtype="<f8",
    )

    sample_count, feature_count = raw.shape

    with path.open("wb") as file:

        file.write(
            struct.pack(
                "<8sII",
                INPUT_MAGIC,
                sample_count,
                feature_count,
            )
        )

        file.write(
            raw.tobytes(order="C")
        )

    expected_bytes = (
        16
        + sample_count
        * feature_count
        * 8
    )

    require(
        path.stat().st_size == expected_bytes,
        "Binary input size verified",
    )


def execute_native(input_path, output_path):

    command = [
        str(EXECUTABLE_PATH),
        str(input_path),
        str(output_path),
    ]

    print()
    print("EXECUTING NATIVE C++ MODEL")
    print("-" * 80)

    process = subprocess.run(
        command,
        cwd=str(EMBEDDED_DIR),
        capture_output=True,
        text=True,
        errors="replace",
        timeout=120,
        check=False,
    )

    print(process.stdout)

    if process.stderr:

        print(process.stderr)

    require(
        process.returncode == 0,
        "Native executable completed successfully",
    )

    require(
        "[FAIL]" not in process.stdout,
        "No native unit test failures",
    )

    require(
        "Native unit tests: PASSED"
        in process.stdout,
        "Native unit tests passed",
    )

    require(
        "Native execution: PASSED"
        in process.stdout,
        "Native model execution passed",
    )

    require(
        output_path.exists(),
        "Native output file generated",
    )

    return process.stdout


def read_binary_output(path, expected_count):

    content = path.read_bytes()

    require(
        len(content) >= 16,
        "Native output header available",
    )

    magic, count, outputs = struct.unpack_from(
        "<8sII",
        content,
        0,
    )

    require(
        magic == OUTPUT_MAGIC,
        "Native output signature verified",
    )

    require(
        count == expected_count,
        "Native sample count verified",
    )

    require(
        outputs == OUTPUT_SIZE,
        "Native output count verified",
    )

    record_dtype = np.dtype([
        (
            "normalized",
            "<f4",
            (FEATURE_COUNT,),
        ),
        (
            "logits",
            "<f4",
            (OUTPUT_SIZE,),
        ),
        (
            "scores",
            "<f4",
            (OUTPUT_SIZE,),
        ),
        (
            "decisions",
            "u1",
            (OUTPUT_SIZE,),
        ),
    ], align=False)

    expected_bytes = (
        16
        + count * record_dtype.itemsize
    )

    require(
        len(content) == expected_bytes,
        "Native binary output size verified",
    )

    records = np.frombuffer(
        content,
        dtype=record_dtype,
        count=count,
        offset=16,
    ).copy()

    require(
        np.all(
            (records["decisions"] == 0)
            | (records["decisions"] == 1)
        ),
        "Native decision encoding verified",
    )

    return {
        "normalized": records["normalized"],
        "logits": records["logits"],
        "scores": records["scores"],
        "decisions": records[
            "decisions"
        ].astype(bool),
    }


def compare_array(
    name,
    reference,
    actual,
    absolute_tolerance,
):

    require(
        reference.shape == actual.shape,
        f"{name}: dimensions match",
    )

    require(
        np.isfinite(actual).all(),
        f"{name}: native outputs are finite",
    )

    error = np.abs(
        reference.astype(np.float64)
        - actual.astype(np.float64)
    )

    maximum_error = float(error.max())

    mean_error = float(error.mean())

    worst_index = np.unravel_index(
        np.argmax(error),
        error.shape,
    )

    print(
        f"{name}: maximum absolute error "
        f"{maximum_error:.10f}"
    )

    require(
        np.allclose(
            reference,
            actual,
            rtol=RELATIVE_TOLERANCE,
            atol=absolute_tolerance,
        ),
        f"{name}: numerical parity passed",
    )

    return {
        "values_compared": int(reference.size),
        "maximum_absolute_error": maximum_error,
        "mean_absolute_error": mean_error,
        "absolute_tolerance": absolute_tolerance,
        "relative_tolerance": RELATIVE_TOLERANCE,
        "exact_matches": int(
            np.count_nonzero(reference == actual)
        ),
        "worst_sample_index": int(worst_index[0]),
        "worst_column_index": int(worst_index[1]),
    }


def compare_predictions(
    vectors,
    native,
    manifest,
):

    print()
    print("NUMERICAL PARITY COMPARISON")
    print("-" * 80)

    normalization = compare_array(
        "Normalization",
        vectors["normalized_features"],
        native["normalized"],
        FEATURE_ATOL,
    )

    logits = compare_array(
        "Logits",
        vectors["reference_logits"],
        native["logits"],
        LOGIT_ATOL,
    )

    scores = compare_array(
        "Prediction scores",
        vectors["reference_scores"],
        native["scores"],
        SCORE_ATOL,
    )

    require(
        np.all(
            (native["scores"] >= 0)
            & (native["scores"] <= 1)
        ),
        "Native prediction scores are bounded",
    )

    mask = np.asarray(
        manifest["constant_feature_mask"],
        dtype=bool,
    )

    require(
        np.all(
            native["normalized"][:, mask] == 0
        ),
        "Native constant feature masking verified",
    )

    thresholds = np.asarray(
        manifest["ai_thresholds"],
        dtype=np.float64,
    )

    recomputed = (
        native["scores"].astype(np.float64)
        >= thresholds
    )

    require(
        np.array_equal(
            recomputed,
            native["decisions"],
        ),
        "Native threshold implementation verified",
    )

    mismatch_mask = (
        vectors["reference_ai_decisions"]
        != native["decisions"]
    )

    mismatch_count = int(
        np.count_nonzero(mismatch_mask)
    )

    require(
        mismatch_count == 0,
        "All frozen AI threshold decisions match",
    )

    per_target = {}

    for index, target in enumerate(
        PREDICTION_TARGETS
    ):

        reference = vectors[
            "reference_scores"
        ][:, index]

        actual = native[
            "scores"
        ][:, index]

        error = np.abs(
            reference.astype(np.float64)
            - actual.astype(np.float64)
        )

        per_target[target] = {
            "scores_compared": len(reference),
            "maximum_score_error": float(
                error.max()
            ),
            "mean_score_error": float(
                error.mean()
            ),
            "ai_threshold": float(
                thresholds[index]
            ),
            "reference_positive_decisions": int(
                vectors[
                    "reference_ai_decisions"
                ][:, index].sum()
            ),
            "native_positive_decisions": int(
                native[
                    "decisions"
                ][:, index].sum()
            ),
            "decision_mismatches": int(
                mismatch_mask[:, index].sum()
            ),
        }

        print(
            f"{target}: "
            f"maximum score error "
            f"{error.max():.10f}"
        )

    return {
        "normalization": normalization,
        "logits": logits,
        "scores": scores,
        "threshold_decisions_compared": int(
            native["decisions"].size
        ),
        "threshold_decision_mismatches": (
            mismatch_count
        ),
        "per_target": per_target,
    }


def parse_timing(stdout):

    patterns = {
        "mean_inference_us": (
            r"Mean inference time:\s+"
            r"([0-9.]+)\s+us"
        ),
        "minimum_inference_us": (
            r"Minimum inference time:\s+"
            r"([0-9.]+)\s+us"
        ),
        "maximum_inference_us": (
            r"Maximum inference time:\s+"
            r"([0-9.]+)\s+us"
        ),
        "total_inference_ms": (
            r"Total inference time:\s+"
            r"([0-9.]+)\s+ms"
        ),
    }

    timing = {}

    for name, pattern in patterns.items():

        match = re.search(
            pattern,
            stdout,
        )

        require(
            match is not None,
            f"Timing measurement available: {name}",
        )

        timing[name] = float(
            match.group(1)
        )

    require(
        timing["mean_inference_us"] > 0
        and timing["minimum_inference_us"] >= 0
        and timing["minimum_inference_us"]
        <= timing["mean_inference_us"]
        <= timing["maximum_inference_us"],
        "Desktop timing measurements are consistent",
    )

    timing["estimated_inferences_per_second"] = (
        1_000_000
        / timing["mean_inference_us"]
    )

    timing["platform"] = "Windows x64"

    timing["includes_normalization"] = True

    timing["includes_file_io"] = False

    timing["esp32_performance_measured"] = False

    return timing


def main():

    started = time.perf_counter()

    print("=" * 80)
    print("DRIVESENSE NATIVE INFERENCE VALIDATION")
    print("=" * 80)

    manifest, fingerprints = verify_inputs()

    vectors = load_vectors(manifest)

    sample_count = len(
        vectors["raw_features"]
    )

    with tempfile.TemporaryDirectory(
        prefix="drivesense_native_"
    ) as directory:

        directory = Path(directory)

        input_path = (
            directory / "input.bin"
        )

        output_path = (
            directory / "output.bin"
        )

        write_binary_input(
            input_path,
            vectors["raw_features"],
        )

        stdout = execute_native(
            input_path,
            output_path,
        )

        native = read_binary_output(
            output_path,
            sample_count,
        )

        parity = compare_predictions(
            vectors,
            native,
            manifest,
        )

        timing = parse_timing(stdout)

    require(
        not directory.exists(),
        "Temporary binary files removed",
    )

    print()
    print("ARTIFACT INTEGRITY VERIFICATION")
    print("-" * 80)

    for path, original in fingerprints.items():

        require(
            calculate_sha256(path) == original,
            f"Artifact unchanged: {path.name}",
        )

    elapsed = time.perf_counter() - started

    report = {
        "validation_stage": "19.10.4",
        "validation_version": VALIDATION_VERSION,
        "native_inference_validation": "passed",
        "model_version": MODEL_VERSION,
        "architecture": manifest["architecture"],
        "parameter_count": manifest["parameter_count"],
        "numeric_payload_bytes": (
            manifest["numeric_payload_bytes"]
        ),
        "desktop_executable_bytes": (
            EXECUTABLE_PATH.stat().st_size
        ),
        "validation_samples": sample_count,
        "validation_partition": "validation",
        "parity": parity,
        "desktop_timing": timing,
        "native_unit_tests_passed": True,
        "native_cpp_execution_verified": True,
        "native_normalization_parity_verified": True,
        "native_logit_parity_verified": True,
        "native_score_parity_verified": True,
        "native_ai_threshold_parity_verified": True,
        "original_artifacts_unchanged": True,
        "model_retrained": False,
        "thresholds_modified": False,
        "independent_test_re_evaluated": False,
        "embedded_feature_extraction_verified": False,
        "embedded_hybrid_decisions_verified": False,
        "esp32_inference_verified": False,
        "real_vehicle_approved": False,
        "ready_for_embedded_feature_extraction": True,
        "artifact_fingerprints": {
            path.name: digest
            for path, digest
            in fingerprints.items()
        },
        "execution_time_seconds": round(
            elapsed,
            3,
        ),
        "limitations": [
            "Native execution verified on Windows x64 only",
            "Parity evaluated on sampled validation vectors",
            "Executable freshness checked using timestamps",
            "Compiler-specific floating point differences remain possible",
            "Desktop timing is not representative of ESP32 timing",
            "Raw feature vectors reconstructed from normalized features",
            "Temporal feature extraction not yet implemented in C++",
            "Hybrid warning logic not yet implemented in C++",
            "Real vehicle validation not performed",
        ],
    }

    write_json_atomic(
        REPORT_PATH,
        report,
    )

    print()
    print("=" * 80)
    print("NATIVE INFERENCE VALIDATION SUMMARY")
    print("=" * 80)

    print(
        f"Validation samples: "
        f"{sample_count:,}"
    )

    print(
        f"Normalized features compared: "
        f"{parity['normalization']['values_compared']:,}"
    )

    print(
        f"Logits compared: "
        f"{parity['logits']['values_compared']:,}"
    )

    print(
        f"Prediction scores compared: "
        f"{parity['scores']['values_compared']:,}"
    )

    print(
        f"Maximum normalization error: "
        f"{parity['normalization']['maximum_absolute_error']:.10f}"
    )

    print(
        f"Maximum logit error: "
        f"{parity['logits']['maximum_absolute_error']:.10f}"
    )

    print(
        f"Maximum score error: "
        f"{parity['scores']['maximum_absolute_error']:.10f}"
    )

    print(
        f"Threshold decision mismatches: "
        f"{parity['threshold_decision_mismatches']}"
    )

    print()
    print("DESKTOP PERFORMANCE")

    print(
        f"Mean inference time: "
        f"{timing['mean_inference_us']:.3f} us"
    )

    print(
        f"Minimum inference time: "
        f"{timing['minimum_inference_us']:.3f} us"
    )

    print(
        f"Maximum inference time: "
        f"{timing['maximum_inference_us']:.3f} us"
    )

    print(
        f"Estimated inference throughput: "
        f"{timing['estimated_inferences_per_second']:,.0f}/s"
    )

    print()
    print("Native C++ execution: VERIFIED")
    print("Native normalization parity: PASSED")
    print("Native logit parity: PASSED")
    print("Native score parity: PASSED")
    print("Native AI threshold parity: PASSED")
    print("Model retrained: NO")
    print("Thresholds modified: NO")
    print("Original artifacts modified: NO")
    print("Independent test re-evaluated: NO")
    print("ESP32 execution: NOT YET TESTED")

    print()
    print(f"Validation report: {REPORT_PATH}")

    print(
        f"Execution time: {elapsed:.2f}s"
    )

    print()
    print("=" * 80)
    print("STAGE 19.10.4 VALIDATION COMPLETE")
    print("READY FOR EMBEDDED TEMPORAL FEATURE EXTRACTION")
    print("=" * 80)


if __name__ == "__main__":
    main()
