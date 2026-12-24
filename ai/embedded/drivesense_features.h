
#pragma once

/*
 * DriveSense V1
 * Stage 19.10.5 - Embedded Temporal Feature Extraction
 *
 * Portable C++ implementation of temporal_features.py.
 *
 * No dynamic memory allocation.
 * No Arduino-specific dependencies.
 * Experimental development only.
 */

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

#include "drivesense_model_data.h"

namespace drivesense_features {

constexpr char FEATURE_VERSION[] = "1.0.0";

constexpr std::size_t WINDOW_SIZE =
    drivesense_model::OBSERVATION_SECONDS;

constexpr std::size_t SENSOR_COUNT = 12;

constexpr std::size_t STATISTIC_COUNT = 9;

constexpr std::size_t FEATURE_COUNT =
    SENSOR_COUNT * STATISTIC_COUNT;

constexpr double MIN_VALID_RATIO =
    drivesense_model::MIN_VALID_RATIO;

static_assert(
    WINDOW_SIZE == 30,
    "Unexpected observation window size"
);

static_assert(
    FEATURE_COUNT == drivesense_model::INPUT_SIZE,
    "Feature count must match model input size"
);

static_assert(
    sizeof(float) == 4,
    "Float32 representation required"
);

static_assert(
    sizeof(double) == 8,
    "Float64 representation required"
);


// --------------------------------------------------
// Sensor ordering
// --------------------------------------------------

enum class SensorIndex : std::size_t {

    SpeedMph = 0,
    EngineRpm,
    EngineLoadPct,
    ThrottlePositionPct,
    EngineRuntimeSec,
    CoolantTempF,
    IntakeAirTempF,
    AmbientTempF,
    AdapterVoltage,
    ControlModuleVoltage,
    ManifoldPressureKpa,
    MassAirflowGps

};


static constexpr const char* SENSOR_NAMES[
    SENSOR_COUNT
] = {

    "speed_mph",
    "engine_rpm",
    "engine_load_pct",
    "throttle_position_pct",
    "engine_runtime_sec",
    "coolant_temp_f",
    "intake_air_temp_f",
    "ambient_temp_f",
    "adapter_voltage",
    "control_module_voltage",
    "manifold_pressure_kpa",
    "mass_airflow_gps"

};


// --------------------------------------------------
// Statistic ordering
// --------------------------------------------------

enum class StatisticIndex : std::size_t {

    Latest = 0,
    Mean,
    Minimum,
    Maximum,
    StandardDeviation,
    Change,
    Slope,
    Availability,
    ReadingAge

};


static constexpr const char* STATISTIC_NAMES[
    STATISTIC_COUNT
] = {

    "latest",
    "mean",
    "minimum",
    "maximum",
    "std",
    "change",
    "slope",
    "availability",
    "reading_age"

};


constexpr std::size_t featureIndex(
    SensorIndex sensor,
    StatisticIndex statistic
) {

    return
        static_cast<std::size_t>(sensor)
        * STATISTIC_COUNT
        + static_cast<std::size_t>(statistic);

}


// --------------------------------------------------
// Extraction status
// --------------------------------------------------

enum class FeatureStatus : uint8_t {

    Success = 0,
    InvalidInput,
    InvalidWindowLength,
    InvalidTimestamp,
    InsufficientAvailability,
    NonFiniteFeature

};


inline const char* statusName(
    FeatureStatus status
) {

    switch (status) {

        case FeatureStatus::Success:
            return "Success";

        case FeatureStatus::InvalidInput:
            return "InvalidInput";

        case FeatureStatus::InvalidWindowLength:
            return "InvalidWindowLength";

        case FeatureStatus::InvalidTimestamp:
            return "InvalidTimestamp";

        case FeatureStatus::InsufficientAvailability:
            return "InsufficientAvailability";

        case FeatureStatus::NonFiniteFeature:
            return "NonFiniteFeature";

        default:
            return "Unknown";

    }

}


// --------------------------------------------------
// Feature extraction result
// --------------------------------------------------

struct FeatureResult {

    float features[FEATURE_COUNT];

    float availability[SENSOR_COUNT];

    std::size_t failedSensor;

    FeatureStatus status;

};


inline void resetResult(
    FeatureResult& result
) {

    const float missing =
        std::numeric_limits<float>::quiet_NaN();

    for (
        std::size_t i = 0;
        i < FEATURE_COUNT;
        ++i
    ) {

        result.features[i] = missing;

    }

    for (
        std::size_t i = 0;
        i < SENSOR_COUNT;
        ++i
    ) {

        result.availability[i] = missing;

    }

    result.failedSensor = SENSOR_COUNT;

    result.status = FeatureStatus::InvalidInput;

}


// --------------------------------------------------
// Timestamp validation
// --------------------------------------------------

inline FeatureStatus validateTimestamps(
    const double* timestamps,
    std::size_t count
) {

    if (timestamps == nullptr) {

        return FeatureStatus::InvalidInput;

    }

    if (count != WINDOW_SIZE) {

        return FeatureStatus::InvalidWindowLength;

    }

    for (
        std::size_t i = 0;
        i < count;
        ++i
    ) {

        if (!std::isfinite(timestamps[i])) {

            return FeatureStatus::InvalidTimestamp;

        }

        if (i > 0) {

            const double difference =
                timestamps[i]
                - timestamps[i - 1];

            if (difference != 1.0) {

                return FeatureStatus::InvalidTimestamp;

            }

        }

    }

    return FeatureStatus::Success;

}


// --------------------------------------------------
// Single sensor feature extraction
// --------------------------------------------------

inline FeatureStatus extractSensorFeatures(
    const double* values,
    const double* timestamps,
    std::size_t count,
    float* output
) {

    if (output == nullptr) {

        return FeatureStatus::InvalidInput;

    }

    const float missing =
        std::numeric_limits<float>::quiet_NaN();

    for (
        std::size_t i = 0;
        i < STATISTIC_COUNT;
        ++i
    ) {

        output[i] = missing;

    }

    if (values == nullptr) {

        return FeatureStatus::InvalidInput;

    }

    const FeatureStatus timestampStatus =
        validateTimestamps(
            timestamps,
            count
        );

    if (
        timestampStatus
        != FeatureStatus::Success
    ) {

        return timestampStatus;

    }

    std::size_t validCount = 0;

    double valueSum = 0.0;

    double timeSum = 0.0;

    double firstValue = 0.0;

    double latestValue = 0.0;

    double latestTime = 0.0;

    double minimum =
        std::numeric_limits<double>::infinity();

    double maximum =
        -std::numeric_limits<double>::infinity();


    // First pass:
    // Count valid readings and calculate sums,
    // minimum, maximum, first and latest readings.

    for (
        std::size_t i = 0;
        i < count;
        ++i
    ) {

        const double value = values[i];

        if (!std::isfinite(value)) {

            continue;

        }

        if (validCount == 0) {

            firstValue = value;

        }

        ++validCount;

        valueSum += value;

        timeSum += timestamps[i];

        latestValue = value;

        latestTime = timestamps[i];

        if (value < minimum) {

            minimum = value;

        }

        if (value > maximum) {

            maximum = value;

        }

    }

    const double availability =
        static_cast<double>(validCount)
        / static_cast<double>(count);

    if (
        validCount == 0
        || availability < MIN_VALID_RATIO
    ) {

        return FeatureStatus::InsufficientAvailability;

    }

    const double mean =
        valueSum
        / static_cast<double>(validCount);

    const double meanTime =
        timeSum
        / static_cast<double>(validCount);

    double squaredDeviationSum = 0.0;

    double slopeNumerator = 0.0;

    double slopeDenominator = 0.0;


    // Second pass:
    // Population variance and least-squares slope.
    //
    // Missing readings retain their original
    // timestamp positions.

    for (
        std::size_t i = 0;
        i < count;
        ++i
    ) {

        const double value = values[i];

        if (!std::isfinite(value)) {

            continue;

        }

        const double centeredValue =
            value - mean;

        const double centeredTime =
            timestamps[i] - meanTime;

        squaredDeviationSum +=
            centeredValue * centeredValue;

        slopeNumerator +=
            centeredTime * centeredValue;

        slopeDenominator +=
            centeredTime * centeredTime;

    }


    // Population standard deviation: ddof = 0.

    const double variance =
        squaredDeviationSum
        / static_cast<double>(validCount);

    const double standardDeviation =
        std::sqrt(variance);

    const double change =
        latestValue - firstValue;

    const double slope =
        slopeDenominator > 0.0
            ? slopeNumerator / slopeDenominator
            : 0.0;

    const double readingAge =
        timestamps[count - 1] - latestTime;


    // Exact original Python statistic ordering.

    const double statistics[
        STATISTIC_COUNT
    ] = {

        latestValue,
        mean,
        minimum,
        maximum,
        standardDeviation,
        change,
        slope,
        availability,
        readingAge

    };


    // Python returns float32 features.
    // Preserve that conversion before normalization.

    float converted[STATISTIC_COUNT];

    const double floatLimit =
        static_cast<double>(
            std::numeric_limits<float>::max()
        );

    for (
        std::size_t i = 0;
        i < STATISTIC_COUNT;
        ++i
    ) {

        if (
            !std::isfinite(statistics[i])
            || statistics[i] > floatLimit
            || statistics[i] < -floatLimit
        ) {

            return FeatureStatus::NonFiniteFeature;

        }

        converted[i] =
            static_cast<float>(statistics[i]);

        if (!std::isfinite(converted[i])) {

            return FeatureStatus::NonFiniteFeature;

        }

    }

    for (
        std::size_t i = 0;
        i < STATISTIC_COUNT;
        ++i
    ) {

        output[i] = converted[i];

    }

    return FeatureStatus::Success;

}


// --------------------------------------------------
// Complete multi-sensor window extraction
// --------------------------------------------------

inline FeatureStatus extractWindowFeatures(
    const double* window,
    const double* timestamps,
    std::size_t rowCount,
    std::size_t columnCount,
    FeatureResult& result
) {

    resetResult(result);

    if (
        window == nullptr
        || timestamps == nullptr
    ) {

        result.status =
            FeatureStatus::InvalidInput;

        return result.status;

    }

    if (
        rowCount != WINDOW_SIZE
        || columnCount != SENSOR_COUNT
    ) {

        result.status =
            FeatureStatus::InvalidWindowLength;

        return result.status;

    }

    const FeatureStatus timestampStatus =
        validateTimestamps(
            timestamps,
            rowCount
        );

    if (
        timestampStatus
        != FeatureStatus::Success
    ) {

        result.status = timestampStatus;

        return result.status;

    }


    // Input layout:
    //
    // Row 0: 12 sensor readings
    // Row 1: 12 sensor readings
    // ...
    // Row 29: 12 sensor readings
    //
    // Row-major indexing matches NumPy C-order.

    double sensorValues[WINDOW_SIZE];

    float extracted[FEATURE_COUNT];


    // Calculate coverage for every sensor first.
    // Preserve coverage information even if
    // one sensor causes the window to be rejected.

    for (
        std::size_t sensor = 0;
        sensor < SENSOR_COUNT;
        ++sensor
    ) {

        std::size_t validCount = 0;

        for (
            std::size_t row = 0;
            row < WINDOW_SIZE;
            ++row
        ) {

            const double value =
                window[
                    row * SENSOR_COUNT
                    + sensor
                ];

            if (std::isfinite(value)) {

                ++validCount;

            }

        }

        result.availability[sensor] =
            static_cast<float>(
                static_cast<double>(validCount)
                / static_cast<double>(WINDOW_SIZE)
            );

    }


    // Extract each sensor's nine statistics.

    for (
        std::size_t sensor = 0;
        sensor < SENSOR_COUNT;
        ++sensor
    ) {

        for (
            std::size_t row = 0;
            row < WINDOW_SIZE;
            ++row
        ) {

            sensorValues[row] =
                window[
                    row * SENSOR_COUNT
                    + sensor
                ];

        }

        const FeatureStatus status =
            extractSensorFeatures(
                sensorValues,
                timestamps,
                WINDOW_SIZE,
                &extracted[
                    sensor * STATISTIC_COUNT
                ]
            );

        if (
            status != FeatureStatus::Success
        ) {

            result.failedSensor = sensor;

            result.status = status;

            return result.status;

        }

    }


    // Publish features only after the entire
    // observation window passes validation.

    for (
        std::size_t i = 0;
        i < FEATURE_COUNT;
        ++i
    ) {

        if (!std::isfinite(extracted[i])) {

            result.status =
                FeatureStatus::NonFiniteFeature;

            return result.status;

        }

    }

    for (
        std::size_t i = 0;
        i < FEATURE_COUNT;
        ++i
    ) {

        result.features[i] = extracted[i];

    }

    result.status = FeatureStatus::Success;

    return result.status;

}


// --------------------------------------------------
// Prepare features for the native inference engine
// --------------------------------------------------

inline bool prepareInferenceInput(
    const FeatureResult& result,
    double* output
) {

    if (
        output == nullptr
        || result.status != FeatureStatus::Success
    ) {

        return false;

    }

    for (
        std::size_t i = 0;
        i < FEATURE_COUNT;
        ++i
    ) {

        if (!std::isfinite(result.features[i])) {

            return false;

        }

    }

    for (
        std::size_t i = 0;
        i < FEATURE_COUNT;
        ++i
    ) {

        // Widen the original float32 feature
        // without changing its numerical value.

        output[i] =
            static_cast<double>(
                result.features[i]
            );

    }

    return true;

}

} // namespace drivesense_features
