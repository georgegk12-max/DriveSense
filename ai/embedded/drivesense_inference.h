
#pragma once

/*
 * DriveSense V1
 * Stage 19.10.2 - Native C++ Neural Network Inference
 *
 * Portable implementation for desktop and ESP32.
 * Experimental bench model only.
 */

#include <cmath>
#include <cstddef>
#include <cstdint>

#include "drivesense_model_data.h"

namespace drivesense_ai {

using namespace drivesense_model;

static_assert(sizeof(float) == 4,
              "Float32 support required");

static_assert(sizeof(double) == 8,
              "Float64 support required");

static_assert(INPUT_SIZE == 108,
              "Unexpected input size");

static_assert(OUTPUT_SIZE == 3,
              "Unexpected output size");

static_assert(!REAL_VEHICLE_APPROVED,
              "Real vehicle deployment is not approved");


enum class InferenceStatus : uint8_t {

    Success = 0,
    InvalidInput,
    InvalidNormalization,
    InvalidOutput

};


struct PredictionResult {

    float logits[OUTPUT_SIZE];

    float scores[OUTPUT_SIZE];

    bool aiThresholdExceeded[OUTPUT_SIZE];

    InferenceStatus status;

};


inline void resetResult(
    PredictionResult& result
) {

    for (int i = 0; i < OUTPUT_SIZE; ++i) {

        result.logits[i] = NAN;

        result.scores[i] = NAN;

        result.aiThresholdExceeded[i] = false;

    }

    result.status = InferenceStatus::InvalidInput;

}


inline float relu(float value) {

    return value > 0.0f ? value : 0.0f;

}


inline float sigmoid(float value) {

    // Numerically stable sigmoid.

    if (value >= 0.0f) {

        return 1.0f /
            (1.0f + std::exp(-value));

    }

    const float exponential = std::exp(value);

    return exponential /
        (1.0f + exponential);

}


inline bool normalizeFeatures(

    const double* rawFeatures,

    float* normalizedFeatures

) {

    if (
        rawFeatures == nullptr ||
        normalizedFeatures == nullptr
    ) {

        return false;

    }

    for (int i = 0; i < INPUT_SIZE; ++i) {

        const double raw = rawFeatures[i];

        if (!std::isfinite(raw)) {

            return false;

        }

        if (CONSTANT_FEATURE_MASK[i]) {

            normalizedFeatures[i] = 0.0f;

            continue;

        }

        const double mean =
            NORMALIZATION_MEANS[i];

        const double scale =
            NORMALIZATION_SCALES[i];

        if (
            !std::isfinite(mean) ||
            !std::isfinite(scale) ||
            scale <= 0.0
        ) {

            return false;

        }

        const double normalized =
            (raw - mean) / scale;

        const float converted =
            static_cast<float>(normalized);

        if (!std::isfinite(converted)) {

            return false;

        }

        normalizedFeatures[i] = converted;

    }

    return true;

}


template <size_t Inputs, size_t Outputs>
inline bool denseLayer(

    const float* input,

    const float (&weights)[Inputs * Outputs],

    const float (&biases)[Outputs],

    float* output,

    bool applyRelu

) {

    for (
        size_t neuron = 0;
        neuron < Outputs;
        ++neuron
    ) {

        float accumulator = biases[neuron];

        const size_t offset = neuron * Inputs;

        for (
            size_t feature = 0;
            feature < Inputs;
            ++feature
        ) {

            accumulator +=

                input[feature] *

                weights[offset + feature];

        }

        if (!std::isfinite(accumulator)) {

            return false;

        }

        output[neuron] = applyRelu

            ? relu(accumulator)

            : accumulator;

    }

    return true;

}


inline InferenceStatus predictNormalized(

    const float* features,

    PredictionResult& result

) {

    resetResult(result);

    if (features == nullptr) {

        return result.status;

    }

    for (int i = 0; i < INPUT_SIZE; ++i) {

        if (!std::isfinite(features[i])) {

            return result.status;

        }

        if (
            CONSTANT_FEATURE_MASK[i] &&
            features[i] != 0.0f
        ) {

            return result.status;

        }

    }

    // Fixed-size working buffers.
    // No dynamic memory allocation.

    float hidden1[HIDDEN_1_SIZE];

    float hidden2[HIDDEN_2_SIZE];

    float hidden3[HIDDEN_3_SIZE];

    float logits[OUTPUT_SIZE];

    const bool success =

        denseLayer<INPUT_SIZE, HIDDEN_1_SIZE>(

            features,

            LAYER_1_WEIGHTS,

            LAYER_1_BIASES,

            hidden1,

            true

        )

        &&

        denseLayer<HIDDEN_1_SIZE, HIDDEN_2_SIZE>(

            hidden1,

            LAYER_2_WEIGHTS,

            LAYER_2_BIASES,

            hidden2,

            true

        )

        &&

        denseLayer<HIDDEN_2_SIZE, HIDDEN_3_SIZE>(

            hidden2,

            LAYER_3_WEIGHTS,

            LAYER_3_BIASES,

            hidden3,

            true

        )

        &&

        denseLayer<HIDDEN_3_SIZE, OUTPUT_SIZE>(

            hidden3,

            LAYER_4_WEIGHTS,

            LAYER_4_BIASES,

            logits,

            false

        );

    if (!success) {

        result.status =
            InferenceStatus::InvalidOutput;

        return result.status;

    }

    for (int i = 0; i < OUTPUT_SIZE; ++i) {

        const float score = sigmoid(logits[i]);

        if (
            !std::isfinite(score) ||
            score < 0.0f ||
            score > 1.0f
        ) {

            resetResult(result);

            result.status =
                InferenceStatus::InvalidOutput;

            return result.status;

        }

        result.logits[i] = logits[i];

        result.scores[i] = score;

        result.aiThresholdExceeded[i] =

            static_cast<double>(score)

            >= AI_THRESHOLDS[i];

    }

    result.status = InferenceStatus::Success;

    return result.status;

}


inline InferenceStatus predictRaw(

    const double* rawFeatures,

    PredictionResult& result

) {

    resetResult(result);

    if (rawFeatures == nullptr) {

        return result.status;

    }

    float normalized[INPUT_SIZE];

    if (!normalizeFeatures(

        rawFeatures,

        normalized

    )) {

        result.status =
            InferenceStatus::InvalidNormalization;

        return result.status;

    }

    return predictNormalized(

        normalized,

        result

    );

}


inline const char* statusName(
    InferenceStatus status
) {

    switch (status) {

        case InferenceStatus::Success:

            return "Success";

        case InferenceStatus::InvalidInput:

            return "InvalidInput";

        case InferenceStatus::InvalidNormalization:

            return "InvalidNormalization";

        case InferenceStatus::InvalidOutput:

            return "InvalidOutput";

        default:

            return "Unknown";

    }

}

} // namespace drivesense_ai
