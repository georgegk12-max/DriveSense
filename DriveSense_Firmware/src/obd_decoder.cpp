
#include "obd_decoder.h"

#include <ctype.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

namespace {

    constexpr size_t MAX_RESPONSE_LENGTH = 512;
    constexpr size_t MAX_BYTES = 32;

    int hexValue(char character) {

        if (character >= '0' && character <= '9') {
            return character - '0';
        }

        character = toupper(
            static_cast<unsigned char>(character)
        );

        if (character >= 'A' && character <= 'F') {
            return character - 'A' + 10;
        }

        return -1;
    }

    bool parseHexLine(
        const char* line,
        uint8_t* bytes,
        size_t& count
    ) {

        count = 0;

        int highNibble = -1;

        while (*line) {

            unsigned char character = *line++;

            if (isspace(character)) {
                continue;
            }

            int value = hexValue(character);

            if (value < 0) {
                return false;
            }

            if (highNibble < 0) {

                highNibble = value;

            } else {

                if (count >= MAX_BYTES) {
                    return false;
                }

                bytes[count++] =
                    (highNibble << 4) | value;

                highNibble = -1;
            }
        }

        return highNibble == -1 && count > 0;
    }

    uint16_t combine16(uint8_t a, uint8_t b) {

        return
            (static_cast<uint16_t>(a) << 8) | b;
    }

    uint32_t combine32(
        uint8_t a,
        uint8_t b,
        uint8_t c,
        uint8_t d
    ) {

        return
            (static_cast<uint32_t>(a) << 24) |
            (static_cast<uint32_t>(b) << 16) |
            (static_cast<uint32_t>(c) << 8) |
            static_cast<uint32_t>(d);
    }

    float percentage(uint8_t value) {

        return value * 100.0f / 255.0f;
    }

    float fuelTrim(uint8_t value) {

        return
            (value - 128.0f) * 100.0f / 128.0f;
    }

    float celsiusToFahrenheit(float celsius) {

        return celsius * 1.8f + 32.0f;
    }

    size_t requiredBytes(uint8_t pid) {

        switch (pid) {

            // Four-byte measurements
            case 0x01:
            case 0xA6:
                return 4;

            // Two-byte measurements
            case 0x03:
            case 0x0C:
            case 0x10:
            case 0x1F:
            case 0x21:
            case 0x23:
            case 0x31:
            case 0x3C:
            case 0x42:
            case 0x59:
            case 0x5E:
            case 0x63:
                return 2;

            // One-byte measurements
            case 0x04:
            case 0x05:
            case 0x06:
            case 0x07:
            case 0x0B:
            case 0x0D:
            case 0x0E:
            case 0x0F:
            case 0x11:
            case 0x2C:
            case 0x2D:
            case 0x2F:
            case 0x30:
            case 0x46:
            case 0x61:
            case 0x62:
                return 1;

            default:
                return 0;
        }
    }

    void updateReading(
        SensorReading& reading,
        float value,
        uint32_t timestamp
    ) {

        reading.update(value, timestamp);
    }

    char* trim(char* line) {

        while (isspace(
            static_cast<unsigned char>(*line)
        )) {

            line++;
        }

        size_t length = strlen(line);

        while (
            length > 0 &&
            isspace(
                static_cast<unsigned char>(
                    line[length - 1]
                )
            )
        ) {

            line[--length] = '\0';
        }

        return line;
    }

    void uppercase(char* text) {

        while (*text) {

            *text = toupper(
                static_cast<unsigned char>(*text)
            );

            text++;
        }
    }
}

namespace OBD {

    DecodeResult decodeResponse(
        uint8_t expectedPID,
        const char* response,
        Telemetry& telemetry,
        uint32_t timestampMs
    ) {

        size_t needed = requiredBytes(expectedPID);

        if (needed == 0) {

            return DecodeResult::UnsupportedPID;
        }

        if (
            response == nullptr ||
            strlen(response) == 0 ||
            strlen(response) >= MAX_RESPONSE_LENGTH
        ) {

            return DecodeResult::InvalidResponse;
        }

        char buffer[MAX_RESPONSE_LENGTH];

        strcpy(buffer, response);

        uppercase(buffer);

        uint8_t payload[MAX_BYTES] = {};

        bool found = false;
        bool noData = false;
        bool unexpectedPID = false;

        char* context = nullptr;

        char* line = strtok_r(
            buffer,
            "\r\n>",
            &context
        );

        while (line != nullptr) {

            line = trim(line);

            if (strlen(line) == 0) {

                line = strtok_r(
                    nullptr,
                    "\r\n>",
                    &context
                );

                continue;
            }

            if (strcmp(line, "NO DATA") == 0) {

                noData = true;
            }

            else if (
                strcmp(line, "STOPPED") == 0 ||
                strcmp(line, "UNABLE TO CONNECT") == 0 ||
                strcmp(line, "CAN ERROR") == 0 ||
                strcmp(line, "BUS ERROR") == 0 ||
                strcmp(line, "BUFFER FULL") == 0 ||
                strcmp(line, "ERROR") == 0 ||
                strcmp(line, "?") == 0
            ) {

                return DecodeResult::AdapterError;
            }

            else {

                // Remove optional ELM search message.

                if (
                    strncmp(
                        line,
                        "SEARCHING...",
                        12
                    ) == 0
                ) {

                    line = trim(line + 12);
                }

                if (*line != '\0') {

                    uint8_t bytes[MAX_BYTES] = {};

                    size_t count = 0;

                    if (!parseHexLine(
                        line,
                        bytes,
                        count
                    )) {

                        return DecodeResult::InvalidResponse;
                    }

                    // Ignore echoed diagnostic command.

                    if (
                        count == 2 &&
                        bytes[0] == 0x01 &&
                        bytes[1] == expectedPID
                    ) {

                        // Command echo only.
                    }

                    else if (
                        count >= 2 &&
                        bytes[0] == 0x41
                    ) {

                        if (bytes[1] != expectedPID) {

                            unexpectedPID = true;

                        } else {

                            if (count != needed + 2) {

                                return DecodeResult::InvalidResponse;
                            }

                            // Reject multiple matching ECU
                            // responses until ECU selection
                            // is implemented.

                            if (found) {

                                return DecodeResult::InvalidResponse;
                            }

                            memcpy(
                                payload,
                                bytes + 2,
                                needed
                            );

                            found = true;
                        }
                    }

                    else if (
                        count >= 3 &&
                        bytes[0] == 0x7F
                    ) {

                        return DecodeResult::AdapterError;
                    }

                    else {

                        return DecodeResult::InvalidResponse;
                    }
                }
            }

            line = strtok_r(
                nullptr,
                "\r\n>",
                &context
            );
        }

        if (found && (noData || unexpectedPID)) {

            return DecodeResult::InvalidResponse;
        }

        if (!found) {

            if (noData) {

                return DecodeResult::NoData;
            }

            if (unexpectedPID) {

                return DecodeResult::UnexpectedPID;
            }

            return DecodeResult::InvalidResponse;
        }

        uint8_t a = payload[0];
        uint8_t b = payload[1];
        uint8_t c = payload[2];
        uint8_t d = payload[3];

        uint32_t now = timestampMs;

        switch (expectedPID) {

            // Diagnostic status and readiness

            case 0x01:

                updateReading(
                    telemetry.malfunctionIndicator,
                    (a & 0x80) ? 1.0f : 0.0f,
                    now
                );

                updateReading(
                    telemetry.troubleCodeCount,
                    a & 0x7F,
                    now
                );

                telemetry.readinessBits =
                    combine32(a, b, c, d);

                telemetry.readinessValid = true;

                telemetry.readinessTimestampMs = now;

                break;

            // Fuel system status, raw bit fields

            case 0x03:

                updateReading(
                    telemetry.fuelSystemStatus,
                    combine16(a, b),
                    now
                );

                break;

            // Engine load

            case 0x04:

                updateReading(
                    telemetry.engineLoadPct,
                    percentage(a),
                    now
                );

                break;

            // Coolant temperature

            case 0x05:

                updateReading(
                    telemetry.coolantTempF,
                    celsiusToFahrenheit(a - 40.0f),
                    now
                );

                break;

            // Short-term fuel trim, bank 1

            case 0x06:

                updateReading(
                    telemetry.shortTermFuelTrimPct,
                    fuelTrim(a),
                    now
                );

                break;

            // Long-term fuel trim, bank 1

            case 0x07:

                updateReading(
                    telemetry.longTermFuelTrimPct,
                    fuelTrim(a),
                    now
                );

                break;

            // Intake manifold absolute pressure

            case 0x0B:

                updateReading(
                    telemetry.manifoldPressureKpa,
                    a,
                    now
                );

                break;

            // Engine RPM

            case 0x0C:

                updateReading(
                    telemetry.engineRpm,
                    combine16(a, b) / 4.0f,
                    now
                );

                break;

            // Vehicle speed

            case 0x0D:

                updateReading(
                    telemetry.speedMph,
                    a * 0.621371f,
                    now
                );

                break;

            // Ignition timing advance

            case 0x0E:

                updateReading(
                    telemetry.timingAdvanceDeg,
                    a / 2.0f - 64.0f,
                    now
                );

                break;

            // Intake air temperature

            case 0x0F:

                updateReading(
                    telemetry.intakeAirTempF,
                    celsiusToFahrenheit(a - 40.0f),
                    now
                );

                break;

            // Mass airflow

            case 0x10:

                updateReading(
                    telemetry.massAirflowGps,
                    combine16(a, b) / 100.0f,
                    now
                );

                break;

            // Throttle position

            case 0x11:

                updateReading(
                    telemetry.throttlePositionPct,
                    percentage(a),
                    now
                );

                break;

            // Engine runtime

            case 0x1F:

                updateReading(
                    telemetry.engineRuntimeSec,
                    combine16(a, b),
                    now
                );

                break;

            // Distance with MIL illuminated

            case 0x21:

                updateReading(
                    telemetry.distanceWithMilKm,
                    combine16(a, b),
                    now
                );

                break;

            // Fuel rail gauge pressure
            // Independent measurement: PID 0x23

            case 0x23:

                updateReading(
                    telemetry.fuelRailGaugePressureKpa,
                    combine16(a, b) * 10.0f,
                    now
                );

                break;

            // Commanded EGR

            case 0x2C:

                updateReading(
                    telemetry.commandedEgrPct,
                    percentage(a),
                    now
                );

                break;

            // EGR error

            case 0x2D:

                updateReading(
                    telemetry.egrErrorPct,
                    fuelTrim(a),
                    now
                );

                break;

            // Fuel level

            case 0x2F:

                updateReading(
                    telemetry.fuelLevelPct,
                    percentage(a),
                    now
                );

                break;

            // Warm-up cycles since codes cleared

            case 0x30:

                updateReading(
                    telemetry.warmupCyclesSinceClear,
                    a,
                    now
                );

                break;

            // Distance since codes cleared

            case 0x31:

                updateReading(
                    telemetry.distanceSinceClearKm,
                    combine16(a, b),
                    now
                );

                break;

            // Catalyst temperature, bank 1 sensor 1

            case 0x3C:

                updateReading(
                    telemetry.catalystTempF,
                    celsiusToFahrenheit(
                        combine16(a, b) / 10.0f - 40.0f
                    ),
                    now
                );

                break;

            // ECU control module voltage

            case 0x42:

                updateReading(
                    telemetry.controlModuleVoltage,
                    combine16(a, b) / 1000.0f,
                    now
                );

                break;

            // Ambient air temperature

            case 0x46:

                updateReading(
                    telemetry.ambientTempF,
                    celsiusToFahrenheit(a - 40.0f),
                    now
                );

                break;

            // Fuel rail absolute pressure
            // Independent measurement: PID 0x59

            case 0x59:

                updateReading(
                    telemetry.fuelRailAbsolutePressureKpa,
                    combine16(a, b) * 10.0f,
                    now
                );

                break;

            // Engine fuel rate

            case 0x5E:

                updateReading(
                    telemetry.fuelRateLph,
                    combine16(a, b) * 0.05f,
                    now
                );

                break;

            // Driver-demand engine torque

            case 0x61:

                updateReading(
                    telemetry.requestedTorquePct,
                    a - 125.0f,
                    now
                );

                break;

            // Actual engine torque

            case 0x62:

                updateReading(
                    telemetry.actualTorquePct,
                    a - 125.0f,
                    now
                );

                break;

            // Reference engine torque

            case 0x63:

                updateReading(
                    telemetry.referenceTorqueNm,
                    combine16(a, b),
                    now
                );

                break;

            // Odometer

            case 0xA6:

                updateReading(
                    telemetry.odometerKm,
                    combine32(a, b, c, d) / 10.0f,
                    now
                );

                break;

            default:

                return DecodeResult::UnsupportedPID;
        }

        telemetry.timestampMs = now;

        return DecodeResult::Success;
    }

    DecodeResult decodeAdapterVoltage(
        const char* response,
        Telemetry& telemetry,
        uint32_t timestampMs
    ) {

        if (
            response == nullptr ||
            strlen(response) == 0 ||
            strlen(response) >= MAX_RESPONSE_LENGTH
        ) {

            return DecodeResult::InvalidResponse;
        }

        char buffer[MAX_RESPONSE_LENGTH];

        strcpy(buffer, response);

        uppercase(buffer);

        char* context = nullptr;

        char* line = strtok_r(
            buffer,
            "\r\n>",
            &context
        );

        bool found = false;

        float voltage = NAN;

        while (line != nullptr) {

            line = trim(line);

            if (
                *line != '\0' &&
                strcmp(line, "ATRV") != 0
            ) {

                if (strcmp(line, "NO DATA") == 0) {

                    return DecodeResult::NoData;
                }

                if (
                    strcmp(line, "?") == 0 ||
                    strcmp(line, "ERROR") == 0 ||
                    strcmp(line, "STOPPED") == 0
                ) {

                    return DecodeResult::AdapterError;
                }

                char* end = nullptr;

                float value = strtof(line, &end);

                if (end == line) {

                    return DecodeResult::InvalidResponse;
                }

                while (isspace(
                    static_cast<unsigned char>(*end)
                )) {

                    end++;
                }

                if (*end != 'V') {

                    return DecodeResult::InvalidResponse;
                }

                end++;

                while (isspace(
                    static_cast<unsigned char>(*end)
                )) {

                    end++;
                }

                if (
                    *end != '\0' ||
                    !isfinite(value) ||
                    value < 0.0f ||
                    value > 60.0f ||
                    found
                ) {

                    return DecodeResult::InvalidResponse;
                }

                voltage = value;

                found = true;
            }

            line = strtok_r(
                nullptr,
                "\r\n>",
                &context
            );
        }

        if (!found) {

            return DecodeResult::InvalidResponse;
        }

        telemetry.adapterVoltage.update(
            voltage,
            timestampMs
        );

        telemetry.timestampMs = timestampMs;

        return DecodeResult::Success;
    }

    const char* resultToString(
        DecodeResult result
    ) {

        switch (result) {

            case DecodeResult::Success:

                return "Success";

            case DecodeResult::NoData:

                return "No data";

            case DecodeResult::InvalidResponse:

                return "Invalid response";

            case DecodeResult::UnexpectedPID:

                return "Unexpected PID";

            case DecodeResult::UnsupportedPID:

                return "Unsupported PID";

            case DecodeResult::AdapterError:

                return "Adapter error";

            default:

                return "Unknown result";
        }
    }
}
