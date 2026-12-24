
/*
 * DriveSense V1
 * Stage 19.10.3 - Native C++ Inference Validation
 *
 * Desktop validation harness.
 * Not part of production ESP32 firmware.
 */

#include <iostream>
#include <fstream>
#include <iomanip>
#include <chrono>
#include <limits>
#include <cmath>
#include <cstdint>
#include <cstring>

#include "drivesense_inference.h"

using namespace drivesense_ai;

constexpr uint32_t MAX_TEST_SAMPLES = 100000;


bool check(
    bool condition,
    const char* description
) {

    std::cout
        << (condition ? "[PASS] " : "[FAIL] ")
        << description
        << '\n';

    return condition;

}


bool resultIsInvalid(
    const PredictionResult& result
) {

    if (result.status == InferenceStatus::Success) {
        return false;
    }

    for (int i = 0; i < OUTPUT_SIZE; ++i) {

        if (
            !std::isnan(result.logits[i]) ||
            !std::isnan(result.scores[i]) ||
            result.aiThresholdExceeded[i]
        ) {
            return false;
        }

    }

    return true;

}


bool runUnitTests() {

    bool passed = true;

    PredictionResult result{};

    double raw[INPUT_SIZE];

    float normalized[INPUT_SIZE]{};

    for (int i = 0; i < INPUT_SIZE; ++i) {

        raw[i] = NORMALIZATION_MEANS[i];

    }

    passed &= check(
        normalizeFeatures(raw, normalized),
        "Valid normalization accepted"
    );

    bool allZero = true;

    for (int i = 0; i < INPUT_SIZE; ++i) {

        if (normalized[i] != 0.0f) {
            allZero = false;
        }

    }

    passed &= check(
        allZero,
        "Training means normalize to zero"
    );

    passed &= check(
        predictRaw(raw, result)
            == InferenceStatus::Success,
        "Valid raw inference accepted"
    );

    bool scoresValid = true;

    for (int i = 0; i < OUTPUT_SIZE; ++i) {

        if (
            !std::isfinite(result.logits[i]) ||
            !std::isfinite(result.scores[i]) ||
            result.scores[i] < 0.0f ||
            result.scores[i] > 1.0f
        ) {
            scoresValid = false;
        }

    }

    passed &= check(
        scoresValid,
        "Prediction scores are finite and bounded"
    );

    PredictionResult repeated{};

    predictRaw(raw, repeated);

    bool identical = true;

    for (int i = 0; i < OUTPUT_SIZE; ++i) {

        if (
            result.logits[i] != repeated.logits[i] ||
            result.scores[i] != repeated.scores[i] ||
            result.aiThresholdExceeded[i]
                != repeated.aiThresholdExceeded[i]
        ) {
            identical = false;
        }

    }

    passed &= check(
        identical,
        "Repeated inference is deterministic"
    );

    passed &= check(
        predictRaw(nullptr, result)
            == InferenceStatus::InvalidInput
            && resultIsInvalid(result),
        "Null raw input rejected"
    );

    passed &= check(
        predictNormalized(nullptr, result)
            == InferenceStatus::InvalidInput
            && resultIsInvalid(result),
        "Null normalized input rejected"
    );

    raw[0] =
        std::numeric_limits<double>::quiet_NaN();

    passed &= check(
        predictRaw(raw, result)
            == InferenceStatus::InvalidNormalization
            && resultIsInvalid(result),
        "NaN raw input rejected"
    );

    raw[0] =
        std::numeric_limits<double>::infinity();

    passed &= check(
        predictRaw(raw, result)
            == InferenceStatus::InvalidNormalization
            && resultIsInvalid(result),
        "Infinite raw input rejected"
    );

    raw[0] = NORMALIZATION_MEANS[0];

    normalized[0] =
        std::numeric_limits<float>::quiet_NaN();

    passed &= check(
        predictNormalized(normalized, result)
            == InferenceStatus::InvalidInput
            && resultIsInvalid(result),
        "NaN normalized input rejected"
    );

    normalized[0] =
        std::numeric_limits<float>::infinity();

    passed &= check(
        predictNormalized(normalized, result)
            == InferenceStatus::InvalidInput
            && resultIsInvalid(result),
        "Infinite normalized input rejected"
    );

    normalized[0] = 0.0f;

    int maskedIndex = -1;

    for (int i = 0; i < INPUT_SIZE; ++i) {

        if (CONSTANT_FEATURE_MASK[i]) {

            maskedIndex = i;

            break;

        }

    }

    passed &= check(
        maskedIndex >= 0,
        "Constant feature mask available"
    );

    if (maskedIndex >= 0) {

        normalized[maskedIndex] = 1.0f;

        passed &= check(
            predictNormalized(normalized, result)
                == InferenceStatus::InvalidInput
                && resultIsInvalid(result),
            "Nonzero masked feature rejected"
        );

        normalized[maskedIndex] = 0.0f;

        raw[maskedIndex] =
            NORMALIZATION_MEANS[maskedIndex] + 100.0;

        passed &= check(
            normalizeFeatures(raw, normalized)
                && normalized[maskedIndex] == 0.0f,
            "Constant raw feature forced to zero"
        );

    }

    passed &= check(
        sigmoid(0.0f) == 0.5f,
        "Sigmoid midpoint verified"
    );

    passed &= check(
        sigmoid(1000.0f) == 1.0f,
        "Large positive sigmoid is stable"
    );

    passed &= check(
        sigmoid(-1000.0f) == 0.0f,
        "Large negative sigmoid is stable"
    );

    passed &= check(
        relu(-5.0f) == 0.0f &&
        relu(5.0f) == 5.0f,
        "ReLU behavior verified"
    );

    passed &= check(
        !normalizeFeatures(nullptr, normalized),
        "Null normalization input rejected"
    );

    passed &= check(
        !normalizeFeatures(raw, nullptr),
        "Null normalization output rejected"
    );

    passed &= check(
        predictRaw(raw, result)
            == InferenceStatus::Success,
        "Inference recovers after invalid inputs"
    );

    return passed;

}


template <typename T>
bool readValue(
    std::ifstream& file,
    T& value
) {

    return static_cast<bool>(
        file.read(
            reinterpret_cast<char*>(&value),
            sizeof(T)
        )
    );

}


template <typename T>
bool writeValue(
    std::ofstream& file,
    const T& value
) {

    return static_cast<bool>(
        file.write(
            reinterpret_cast<const char*>(&value),
            sizeof(T)
        )
    );

}


int main(int argc, char* argv[]) {

    std::cout
        << "========================================\n"
        << "DRIVESENSE NATIVE C++ INFERENCE TEST\n"
        << "========================================\n";

    if (argc != 3) {

        std::cerr
            << "Usage: test_inference.exe "
            << "<input.bin> <output.bin>\n";

        return 1;

    }

    const uint32_t endianProbe = 1;

    if (
        *reinterpret_cast<const uint8_t*>(
            &endianProbe
        ) != 1
    ) {

        std::cerr
            << "Little-endian platform required\n";

        return 2;

    }

    std::cout << "\nUNIT TESTS\n";

    if (!runUnitTests()) {

        std::cerr << "Unit tests failed\n";

        return 3;

    }

    std::ifstream input(
        argv[1],
        std::ios::binary
    );

    if (!input) {

        std::cerr
            << "Unable to open input vectors\n";

        return 4;

    }

    char magic[8]{};

    if (
        !input.read(magic, sizeof(magic)) ||
        std::memcmp(magic, "DSAI0001", 8) != 0
    ) {

        std::cerr
            << "Invalid input file signature\n";

        return 5;

    }

    uint32_t sampleCount = 0;

    uint32_t featureCount = 0;

    if (
        !readValue(input, sampleCount) ||
        !readValue(input, featureCount)
    ) {

        std::cerr
            << "Invalid input header\n";

        return 6;

    }

    if (
        sampleCount == 0 ||
        sampleCount > MAX_TEST_SAMPLES ||
        featureCount != INPUT_SIZE
    ) {

        std::cerr
            << "Invalid input dimensions\n";

        return 7;

    }

    std::ofstream output(
        argv[2],
        std::ios::binary | std::ios::trunc
    );

    if (!output) {

        std::cerr
            << "Unable to create output file\n";

        return 8;

    }

    const uint32_t outputCount = OUTPUT_SIZE;

    if (
        !output.write("DSAO0001", 8) ||
        !writeValue(output, sampleCount) ||
        !writeValue(output, outputCount)
    ) {

        std::cerr
            << "Unable to write output header\n";

        return 9;

    }

    double totalMicroseconds = 0.0;

    double maximumMicroseconds = 0.0;

    double minimumMicroseconds =
        std::numeric_limits<double>::infinity();

    std::cout
        << "\nPROCESSING VALIDATION VECTORS\n";

    for (
        uint32_t sample = 0;
        sample < sampleCount;
        ++sample
    ) {

        double raw[INPUT_SIZE];

        float normalized[INPUT_SIZE];

        PredictionResult result{};

        if (
            !input.read(
                reinterpret_cast<char*>(raw),
                sizeof(raw)
            )
        ) {

            std::cerr
                << "Incomplete input at sample "
                << sample
                << '\n';

            return 10;

        }

        // Capture normalized features separately
        // for preprocessing parity verification.

        if (
            !normalizeFeatures(raw, normalized)
        ) {

            std::cerr
                << "Normalization failed at sample "
                << sample
                << '\n';

            return 11;

        }

        // Measure normalization plus inference.
        // File input/output is excluded.

        const auto started =
            std::chrono::steady_clock::now();

        const InferenceStatus status =
            predictRaw(raw, result);

        const auto finished =
            std::chrono::steady_clock::now();

        const double microseconds =
            std::chrono::duration<
                double,
                std::micro
            >(finished - started).count();

        totalMicroseconds += microseconds;

        if (
            microseconds > maximumMicroseconds
        ) {
            maximumMicroseconds = microseconds;
        }

        if (
            microseconds < minimumMicroseconds
        ) {
            minimumMicroseconds = microseconds;
        }

        if (status != InferenceStatus::Success) {

            std::cerr
                << "Inference failed at sample "
                << sample
                << ": "
                << statusName(status)
                << '\n';

            return 12;

        }

        // Explicit binary layout:
        // 108 float32 normalized features
        // 3 float32 logits
        // 3 float32 scores
        // 3 uint8 threshold decisions

        if (
            !output.write(
                reinterpret_cast<const char*>(
                    normalized
                ),
                sizeof(normalized)
            ) ||
            !output.write(
                reinterpret_cast<const char*>(
                    result.logits
                ),
                sizeof(result.logits)
            ) ||
            !output.write(
                reinterpret_cast<const char*>(
                    result.scores
                ),
                sizeof(result.scores)
            )
        ) {

            std::cerr
                << "Output write failed\n";

            return 13;

        }

        for (int i = 0; i < OUTPUT_SIZE; ++i) {

            const uint8_t decision =
                result.aiThresholdExceeded[i]
                    ? 1
                    : 0;

            if (!writeValue(output, decision)) {

                std::cerr
                    << "Decision write failed\n";

                return 14;

            }

        }

    }

    if (
        input.peek()
            != std::char_traits<char>::eof()
        || input.bad()
    ) {

        std::cerr
            << "Unexpected trailing input or read error\n";

        return 15;

    }

    output.flush();

    if (!output) {

        std::cerr
            << "Output flush failed\n";

        return 16;

    }

    output.close();

    if (output.fail()) {

        std::cerr
            << "Output close failed\n";

        return 17;

    }

    std::cout
        << std::fixed
        << std::setprecision(3);

    std::cout
        << "\n========================================\n"
        << "NATIVE EXECUTION SUMMARY\n"
        << "========================================\n";

    std::cout
        << "Model version: "
        << MODEL_VERSION
        << '\n';

    std::cout
        << "Samples processed: "
        << sampleCount
        << '\n';

    std::cout
        << "Output scores generated: "
        << sampleCount * OUTPUT_SIZE
        << '\n';

    std::cout
        << "Mean inference time: "
        << totalMicroseconds / sampleCount
        << " us\n";

    std::cout
        << "Minimum inference time: "
        << minimumMicroseconds
        << " us\n";

    std::cout
        << "Maximum inference time: "
        << maximumMicroseconds
        << " us\n";

    std::cout
        << "Total inference time: "
        << totalMicroseconds / 1000.0
        << " ms\n";

    std::cout
        << "Native unit tests: PASSED\n"
        << "Native execution: PASSED\n"
        << "PyTorch parity: PENDING COMPARISON\n"
        << "ESP32 execution: NOT TESTED\n";

    std::cout
        << "========================================\n";

    return 0;

}
