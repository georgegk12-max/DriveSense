
#include <Arduino.h>
#include <math.h>

#include "config.h"
#include "vehicle.h"

namespace {

    Vehicle::VehicleState state;

    Vehicle::FaultMode activeFault =
        Vehicle::FaultMode::None;

    uint32_t lastUpdate = 0;
    uint32_t engineStarted = 0;

    float drivingTime = 0.0f;

    float clampValue(float value, float low, float high) {
        return fmaxf(low, fminf(high, value));
    }

    float approach(
        float current,
        float target,
        float rate,
        float dt
    ) {
        return current +
            (target - current) *
            (1.0f - expf(-rate * dt));
    }

    void applyFault(float dt) {

        switch (activeFault) {

            case Vehicle::FaultMode::Overheating:

                state.coolantTempC = approach(
                    state.coolantTempC,
                    125.0f, 0.25f, dt
                );

                break;

            case Vehicle::FaultMode::LowVoltage:

                state.adapterVoltage = 11.4f;
                state.controlModuleVoltage = 11.2f;

                break;

            case Vehicle::FaultMode::HighVoltage:

                state.adapterVoltage = 16.1f;
                state.controlModuleVoltage = 15.9f;

                break;

            case Vehicle::FaultMode::ExcessiveRPM:

                state.engineRpm = 6200.0f;

                break;

            case Vehicle::FaultMode::HighEngineLoad:

                state.engineLoadPct = 98.0f;
                state.throttlePositionPct = 90.0f;

                break;

            case Vehicle::FaultMode::LeanFuelMixture:

                state.shortTermFuelTrimPct = 28.0f;
                state.longTermFuelTrimPct = 18.0f;

                break;

            case Vehicle::FaultMode::RichFuelMixture:

                state.shortTermFuelTrimPct = -28.0f;
                state.longTermFuelTrimPct = -18.0f;

                break;

            case Vehicle::FaultMode::LowFuelPressure:

                state.fuelRailGaugePressureKpa *= 0.35f;

                state.fuelRailAbsolutePressureKpa =
                    state.fuelRailGaugePressureKpa + 101.3f;

                break;

            default:
                break;
        }
    }

    void updateEngineOff(float dt) {

        state.speedKph = 0.0f;
        state.engineRpm = 0.0f;
        state.engineLoadPct = 0.0f;
        state.throttlePositionPct = 0.0f;
        state.timingAdvanceDeg = 0.0f;
        state.engineRuntimeSec = 0;

        state.adapterVoltage =
            state.ignitionOn ? 12.3f : 12.6f;

        state.controlModuleVoltage =
            state.ignitionOn ? 12.1f : 0.0f;

        state.coolantTempC = approach(
            state.coolantTempC,
            Config::AMBIENT_TEMP_C,
            0.002f,
            dt
        );

        state.catalystTempC = approach(
            state.catalystTempC,
            Config::AMBIENT_TEMP_C,
            0.005f,
            dt
        );

        state.intakeAirTempC =
            Config::AMBIENT_TEMP_C;

        state.manifoldPressureKpa = 101.3f;
        state.massAirflowGps = 0.0f;

        state.fuelRateLph = 0.0f;
        state.fuelSystemStatus = 0;

        state.fuelRailGaugePressureKpa = 0.0f;
        state.fuelRailAbsolutePressureKpa = 101.3f;

        state.shortTermFuelTrimPct = 0.0f;

        state.actualTorquePct = 0.0f;
        state.requestedTorquePct = 0.0f;

        state.commandedEgrPct = 0.0f;
        state.egrErrorPct = 0.0f;
    }

    void updateEngineRunning(float dt) {

        drivingTime += dt;

        state.engineRuntimeSec =
            (millis() - engineStarted) / 1000;

        // Repeating three-minute driving cycle.
        float phase = fmodf(drivingTime, 180.0f);

        float targetSpeed = 0.0f;

        if (phase < 20.0f) {

            // Initial idle.
            targetSpeed = 0.0f;

        } else if (phase < 45.0f) {

            // Acceleration.
            targetSpeed =
                (phase - 20.0f) * 3.2f;

        } else if (phase < 120.0f) {

            // Cruising.
            targetSpeed =
                80.0f + 8.0f * sinf(phase / 8.0f);

        } else if (phase < 145.0f) {

            // Deceleration.
            targetSpeed =
                80.0f * (145.0f - phase) / 25.0f;

        } else {

            // Stopped at idle.
            targetSpeed = 0.0f;
        }

        state.speedKph = approach(
            state.speedKph,
            targetSpeed,
            0.8f,
            dt
        );

        if (state.speedKph < 0.2f) {
            state.speedKph = 0.0f;
        }

        // FIX: Convert unsigned runtime to float
        // BEFORE applying unary negation.
        const float runtimeSeconds =
            static_cast<float>(state.engineRuntimeSec);

        // Higher idle RPM during cold starts.
        const float coldIdle =
            750.0f +
            400.0f * expf(
                -runtimeSeconds / 60.0f
            );

        state.engineRpm =
            coldIdle +
            state.speedKph * 18.0f +
            40.0f * sinf(drivingTime);

        state.engineLoadPct = clampValue(
            18.0f + state.speedKph * 0.55f,
            0.0f, 100.0f
        );

        state.throttlePositionPct = clampValue(
            12.0f + state.speedKph * 0.4f,
            0.0f, 100.0f
        );

        state.timingAdvanceDeg =
            10.0f + state.speedKph * 0.15f;

        // Thermal behavior.
        state.coolantTempC = approach(
            state.coolantTempC,
            Config::NORMAL_COOLANT_TEMP_C,
            0.008f,
            dt
        );

        state.ambientTempC =
            Config::AMBIENT_TEMP_C;

        state.intakeAirTempC =
            state.ambientTempC +
            8.0f +
            state.engineLoadPct * 0.08f;

        state.catalystTempC = approach(
            state.catalystTempC,
            450.0f + state.engineLoadPct * 2.0f,
            0.015f,
            dt
        );

        // Electrical system.
        state.adapterVoltage =
            Config::NORMAL_CHARGING_VOLTAGE +
            0.1f * sinf(drivingTime / 5.0f);

        state.controlModuleVoltage =
            state.adapterVoltage - 0.15f;

        // Air intake.
        state.manifoldPressureKpa =
            30.0f + state.engineLoadPct * 0.7f;

        state.massAirflowGps =
            2.5f +
            state.engineRpm *
            state.engineLoadPct / 6000.0f;

        // Fuel system.
        bool closedLoop =
            state.coolantTempC >= 60.0f;

        state.fuelSystemStatus =
            closedLoop ? 0x0200 : 0x0100;

        state.shortTermFuelTrimPct =
            closedLoop
                ? 3.0f * sinf(drivingTime / 4.0f)
                : 0.0f;

        state.longTermFuelTrimPct =
            closedLoop ? -2.0f : 0.0f;

        state.fuelRailGaugePressureKpa =
            5000.0f +
            state.engineLoadPct * 80.0f;

        state.fuelRailAbsolutePressureKpa =
            state.fuelRailGaugePressureKpa + 101.3f;

        state.fuelRateLph =
            0.8f + state.engineLoadPct * 0.09f;

        // Simplified synthetic 40-liter fuel tank.
        float fuelUsedLiters =
            state.fuelRateLph * dt / 3600.0f;

        state.fuelLevelPct = clampValue(
            state.fuelLevelPct -
            fuelUsedLiters / 40.0f * 100.0f,
            0.0f, 100.0f
        );

        // Engine torque.
        state.referenceTorqueNm = 224.0f;

        state.actualTorquePct =
            state.engineLoadPct * 0.85f;

        state.requestedTorquePct =
            state.engineLoadPct * 0.90f;

        // Emissions.
        state.commandedEgrPct =
            closedLoop
                ? state.engineLoadPct * 0.15f
                : 0.0f;

        state.egrErrorPct = 0.0f;

        // Vehicle history.
        float distanceKm =
            state.speedKph * dt / 3600.0f;

        state.odometerKm += distanceKm;
        state.distanceSinceClearKm += distanceKm;

        if (state.malfunctionIndicator) {
            state.distanceWithMilKm += distanceKm;
        }

        applyFault(dt);
    }
}

namespace Vehicle {

    void begin() {
        reset();
        startEngine();
    }

    void reset() {

        state = VehicleState{};

        state.coolantTempC =
            Config::AMBIENT_TEMP_C;

        state.intakeAirTempC =
            Config::AMBIENT_TEMP_C;

        state.ambientTempC =
            Config::AMBIENT_TEMP_C;

        state.catalystTempC =
            Config::AMBIENT_TEMP_C;

        state.fuelLevelPct =
            Config::INITIAL_FUEL_LEVEL_PCT;

        state.odometerKm =
            Config::INITIAL_ODOMETER_KM;

        activeFault = FaultMode::None;

        drivingTime = 0.0f;
        lastUpdate = millis();
        engineStarted = 0;
    }

    void update() {

        uint32_t now = millis();

        uint32_t elapsed = now - lastUpdate;

        if (elapsed < Config::SIMULATION_INTERVAL_MS) {
            return;
        }

        lastUpdate = now;

        float dt = fminf(
            elapsed / 1000.0f,
            1.0f
        );

        if (state.engineRunning) {
            updateEngineRunning(dt);
        } else {
            updateEngineOff(dt);
        }
    }

    void setIgnition(bool enabled) {

        state.ignitionOn = enabled;

        if (!enabled) {
            stopEngine();
        }
    }

    void startEngine() {

        if (state.engineRunning) {
            return;
        }

        state.ignitionOn = true;
        state.engineRunning = true;

        engineStarted = millis();
        lastUpdate = engineStarted;
        drivingTime = 0.0f;

        // Initialize running-engine readings immediately.
        // No simulated time or distance is advanced.
        updateEngineRunning(0.0f);
    }

    void stopEngine() {

        state.engineRunning = false;

        updateEngineOff(0.0f);
    }

    void setFault(FaultMode fault) {
        activeFault = fault;
    }

    void clearFault() {
        activeFault = FaultMode::None;
    }

    FaultMode getFault() {
        return activeFault;
    }

    const char* getFaultName() {

        switch (activeFault) {

            case FaultMode::None:
                return "Normal";

            case FaultMode::Overheating:
                return "Engine overheating";

            case FaultMode::LowVoltage:
                return "Low voltage";

            case FaultMode::HighVoltage:
                return "High voltage";

            case FaultMode::ExcessiveRPM:
                return "Excessive RPM";

            case FaultMode::HighEngineLoad:
                return "High engine load";

            case FaultMode::LeanFuelMixture:
                return "Lean fuel mixture";

            case FaultMode::RichFuelMixture:
                return "Rich fuel mixture";

            case FaultMode::LowFuelPressure:
                return "Low fuel pressure";

            case FaultMode::SensorUnavailable:
                return "Sensor unavailable";

            case FaultMode::MalformedResponse:
                return "Malformed response";

            case FaultMode::CommunicationTimeout:
                return "Communication timeout";

            default:
                return "Unknown";
        }
    }

    const VehicleState& getState() {
        return state;
    }

    bool isPIDAvailable(uint8_t pid) {

        if (!state.ignitionOn) {
            return false;
        }

        if (activeFault == FaultMode::SensorUnavailable) {

            if (
                pid == 0x05 ||
                pid == 0x10 ||
                pid == 0x42
            ) {
                return false;
            }
        }

        return true;
    }
}
