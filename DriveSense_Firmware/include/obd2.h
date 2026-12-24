#pragma once

#include <Arduino.h>

namespace OBD2 {

    enum class PID : uint8_t {

        ENGINE_LOAD        = 0x04,
        COOLANT_TEMP       = 0x05,
        ENGINE_RPM         = 0x0C,
        VEHICLE_SPEED      = 0x0D,
        INTAKE_AIR_TEMP    = 0x0F,
        THROTTLE_POSITION  = 0x11,
        ENGINE_RUNTIME     = 0x1F,
        FUEL_LEVEL         = 0x2F,
        MODULE_VOLTAGE     = 0x42

    };

    struct Telemetry {

        float speedMph = NAN;
        int engineRPM = -1;
        float coolantTempF = NAN;
        float batteryVoltage = NAN;
        float engineLoadPct = NAN;

        float intakeAirTempF = NAN;
        float throttlePositionPct = NAN;
        float fuelLevelPct = NAN;

        int32_t engineRuntimeSeconds = -1;

        uint32_t timestampMs = 0;

    };

    String buildCommand(PID pid);

    bool decodeResponse(
        const String& response,
        PID pid,
        float& value
    );

}