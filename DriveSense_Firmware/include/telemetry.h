
#pragma once

#include <stdint.h>
#include <math.h>

// Identifies the origin of telemetry.
enum class DataSource : uint8_t {
    Unknown,
    Simulation,
    Emulator,
    Vehicle
};

// Describes the current engine operating state.
enum class EngineState : uint8_t {
    Unknown,
    EngineOff,
    Starting,
    WarmingUp,
    Idling,
    Running
};

// Describes the reliability of a sensor reading.
enum class SensorStatus : uint8_t {
    Unknown,
    Valid,
    Unsupported,
    Unavailable,
    Stale,
    Invalid
};

struct SensorReading {

    float value = NAN;

    uint32_t timestampMs = 0;

    SensorStatus status =
        SensorStatus::Unknown;

    void update(
        float newValue,
        uint32_t now
    ) {

        value = newValue;

        timestampMs = now;

        status = isfinite(newValue)
            ? SensorStatus::Valid
            : SensorStatus::Invalid;
    }

    bool isValid() const {

        return status == SensorStatus::Valid &&
               isfinite(value);
    }

    bool isFresh(
        uint32_t now,
        uint32_t maxAgeMs
    ) const {

        return isValid() &&
               (now - timestampMs <= maxAgeMs);
    }
};

struct Telemetry {

    // ========================================
    // METADATA
    // ========================================

    uint32_t timestampMs = 0;

    uint32_t sequenceNumber = 0;

    DataSource source =
        DataSource::Unknown;

    EngineState engineState =
        EngineState::Unknown;

    // ========================================
    // ENGINE
    // ========================================

    SensorReading speedMph;
    SensorReading engineRpm;
    SensorReading engineLoadPct;
    SensorReading throttlePositionPct;
    SensorReading timingAdvanceDeg;
    SensorReading engineRuntimeSec;

    // ========================================
    // TEMPERATURE
    // ========================================

    SensorReading coolantTempF;
    SensorReading intakeAirTempF;
    SensorReading ambientTempF;
    SensorReading catalystTempF;

    // ========================================
    // ELECTRICAL
    // ========================================

    SensorReading adapterVoltage;
    SensorReading controlModuleVoltage;

    // ========================================
    // AIR INTAKE
    // ========================================

    SensorReading manifoldPressureKpa;
    SensorReading massAirflowGps;

    // ========================================
    // FUEL SYSTEM
    // ========================================

    SensorReading fuelLevelPct;

    SensorReading shortTermFuelTrimPct;
    SensorReading longTermFuelTrimPct;

    // Mode 01 PID 0x23:
    // Fuel rail gauge pressure.
    SensorReading fuelRailGaugePressureKpa;

    // Mode 01 PID 0x59:
    // Fuel rail absolute pressure.
    SensorReading fuelRailAbsolutePressureKpa;

    // Reserved for future supported decoding.
    SensorReading commandedFuelPressureKpa;

    SensorReading fuelRateLph;
    SensorReading fuelSystemStatus;

    // ========================================
    // TORQUE
    // ========================================

    SensorReading referenceTorqueNm;
    SensorReading actualTorquePct;
    SensorReading requestedTorquePct;

    // ========================================
    // EMISSIONS
    // ========================================

    SensorReading commandedEgrPct;
    SensorReading egrErrorPct;

    // ========================================
    // DIAGNOSTICS
    // ========================================

    SensorReading malfunctionIndicator;
    SensorReading troubleCodeCount;

    uint32_t readinessBits = 0;

    bool readinessValid = false;

    uint32_t readinessTimestampMs = 0;

    // ========================================
    // VEHICLE HISTORY
    // ========================================

    SensorReading odometerKm;
    SensorReading distanceSinceClearKm;
    SensorReading warmupCyclesSinceClear;
    SensorReading distanceWithMilKm;
};
