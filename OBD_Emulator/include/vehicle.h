
#pragma once

#include <stdint.h>

namespace Vehicle {

    enum class FaultMode : uint8_t {
        None,
        Overheating,
        LowVoltage,
        HighVoltage,
        ExcessiveRPM,
        HighEngineLoad,
        LeanFuelMixture,
        RichFuelMixture,
        LowFuelPressure,
        SensorUnavailable,
        MalformedResponse,
        CommunicationTimeout
    };

    struct VehicleState {

        // Engine performance
        float speedKph = 0.0f;
        float engineRpm = 0.0f;
        float engineLoadPct = 0.0f;
        float throttlePositionPct = 0.0f;
        float timingAdvanceDeg = 0.0f;

        uint32_t engineRuntimeSec = 0;

        // Temperature
        float coolantTempC = 20.0f;
        float intakeAirTempC = 20.0f;
        float ambientTempC = 20.0f;
        float catalystTempC = 20.0f;

        // Electrical system
        float adapterVoltage = 12.6f;
        float controlModuleVoltage = 12.5f;

        // Air intake
        float manifoldPressureKpa = 100.0f;
        float massAirflowGps = 0.0f;

        // Fuel system
        float fuelLevelPct = 75.0f;
        float shortTermFuelTrimPct = 0.0f;
        float longTermFuelTrimPct = 0.0f;

        float fuelRailGaugePressureKpa = 0.0f;
        float fuelRailAbsolutePressureKpa = 0.0f;

        float fuelRateLph = 0.0f;

        uint16_t fuelSystemStatus = 0;

        // Engine torque
        float referenceTorqueNm = 224.0f;
        float actualTorquePct = 0.0f;
        float requestedTorquePct = 0.0f;

        // Emissions
        float commandedEgrPct = 0.0f;
        float egrErrorPct = 0.0f;

        // Diagnostics
        bool malfunctionIndicator = false;
        uint8_t troubleCodeCount = 0;

        uint32_t readinessBits = 0;

        // Vehicle history
        float odometerKm = 26000.0f;
        float distanceSinceClearKm = 25000.0f;
        float distanceWithMilKm = 0.0f;

        uint8_t warmupCyclesSinceClear = 255;

        // Engine state
        bool ignitionOn = true;
        bool engineRunning = false;
    };

    // Simulation lifecycle
    void begin();
    void update();
    void reset();

    // Engine controls
    void setIgnition(bool enabled);
    void startEngine();
    void stopEngine();

    // Fault injection
    void setFault(FaultMode fault);
    void clearFault();

    FaultMode getFault();
    const char* getFaultName();

    // Sensor access
    const VehicleState& getState();

    bool isPIDAvailable(uint8_t pid);
}
