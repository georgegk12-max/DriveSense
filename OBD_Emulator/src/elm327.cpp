
#include <Arduino.h>
#include <math.h>
#include <stdint.h>

#include "config.h"
#include "vehicle.h"
#include "elm327.h"

namespace {

    ELM327::AdapterSettings settings;

    uint32_t commandCount = 0;
    uint32_t errorCount = 0;

    constexpr uint8_t SUPPORTED_PIDS[] = {
        0x01, 0x03, 0x04, 0x05,
        0x06, 0x07, 0x0B, 0x0C,
        0x0D, 0x0E, 0x0F, 0x10,
        0x11, 0x1F, 0x21, 0x23,
        0x2C, 0x2D, 0x2F, 0x30,
        0x31, 0x3C, 0x42, 0x46,
        0x59, 0x5E, 0x61, 0x62,
        0x63, 0xA6
    };

    // Tracks invalid numerical values during
    // the encoding of an individual response.
    bool encodingFailed = false;

    uint32_t encode(
        float value,
        uint32_t maximum
    ) {
        // Never silently encode NaN or infinity
        // as a legitimate sensor reading.
        if (!isfinite(value)) {
            encodingFailed = true;
            return 0;
        }

        // Preserve valid zero values and
        // existing lower-bound saturation.
        if (value <= 0.0f) {
            return 0;
        }

        double rounded = round((double)value);

        if (rounded >= maximum) {
            return maximum;
        }

        return static_cast<uint32_t>(rounded);
    }

    String hexByte(uint8_t value) {

        char buffer[3];

        snprintf(
            buffer,
            sizeof(buffer),
            "%02X",
            static_cast<unsigned int>(value)
        );

        return String(buffer);
    }

    void appendByte(
        String& response,
        uint8_t value
    ) {
        if (settings.spacesEnabled &&
            response.length() > 0) {

            response += " ";
        }

        response += hexByte(value);
    }

    void append16(
        String& response,
        uint16_t value
    ) {
        appendByte(response, (value >> 8) & 0xFF);
        appendByte(response, value & 0xFF);
    }

    void append32(
        String& response,
        uint32_t value
    ) {
        appendByte(response, (value >> 24) & 0xFF);
        appendByte(response, (value >> 16) & 0xFF);
        appendByte(response, (value >> 8) & 0xFF);
        appendByte(response, value & 0xFF);
    }

    uint8_t percentage(float value) {
        return encode(value * 255.0f / 100.0f, 255);
    }

    uint8_t fuelTrim(float value) {
        return encode(
            value * 128.0f / 100.0f + 128.0f,
            255
        );
    }

    uint8_t temperature(float celsius) {
        return encode(celsius + 40.0f, 255);
    }

    bool isSupported(uint8_t pid) {

        for (uint8_t supported : SUPPORTED_PIDS) {
            if (supported == pid) {
                return true;
            }
        }

        return false;
    }

    bool isDiscoveryPID(uint8_t pid) {

        return pid <= 0xA0 &&
               pid % 0x20 == 0;
    }

    uint32_t supportedBitmap(uint8_t base) {

        uint32_t bitmap = 0;

        for (uint8_t pid : SUPPORTED_PIDS) {

            int offset =
                static_cast<int>(pid) -
                static_cast<int>(base);

            if (offset >= 1 && offset <= 32) {

                bitmap |=
                    uint32_t(1) << (32 - offset);
            }

            // Advertise the next discovery block.
            if (offset > 32) {
                bitmap |= 1;
            }
        }

        return bitmap;
    }

    String normalizeCommand(String command) {

        command.trim();
        command.toUpperCase();

        command.replace(" ", "");
        command.replace("\t", "");
        command.replace("\r", "");
        command.replace("\n", "");

        return command;
    }

    int hexValue(char c) {

        if (c >= '0' && c <= '9') {
            return c - '0';
        }

        if (c >= 'A' && c <= 'F') {
            return c - 'A' + 10;
        }

        return -1;
    }

    bool parsePID(
        const String& command,
        uint8_t& pid
    ) {
        if (command.length() != 4 ||
            !command.startsWith("01")) {

            return false;
        }

        int high = hexValue(command[2]);
        int low = hexValue(command[3]);

        if (high < 0 || low < 0) {
            return false;
        }

        pid = (high << 4) | low;

        return true;
    }

    String lineEnding() {

        return settings.linefeedsEnabled
            ? "\r\n"
            : "\r";
    }

    ELM327::CommandResponse makeResponse(
        const String& command,
        const String& payload,
        ELM327::ResponseStatus status,
        bool echo
    ) {
        ELM327::CommandResponse response;

        response.status = status;
        response.shouldRespond = true;

        if (echo) {

            response.data += command;
            response.data += lineEnding();
        }

        response.data += payload;
        response.data += lineEnding();
        response.data += ">";

        if (status != ELM327::ResponseStatus::Success) {
            errorCount++;
        }

        return response;
    }

    String encodePID(uint8_t pid) {

        // Clear the error flag for each new PID.
        encodingFailed = false;

        const Vehicle::VehicleState& v =
            Vehicle::getState();

        String response;

        // Synthetic CAN response header.
        if (settings.headersEnabled) {
            response = "18DAF110";
        }

        appendByte(response, 0x41);
        appendByte(response, pid);

        if (isDiscoveryPID(pid)) {

            append32(
                response,
                supportedBitmap(pid)
            );

            return response;
        }

        switch (pid) {

            case 0x01: {

                uint8_t diagnosticByte =
                    v.troubleCodeCount & 0x7F;

                if (v.malfunctionIndicator) {
                    diagnosticByte |= 0x80;
                }

                uint32_t readiness =
                    (v.readinessBits & 0x00FFFFFF) |
                    (uint32_t(diagnosticByte) << 24);

                append32(response, readiness);

                break;
            }

            case 0x03:

                append16(
                    response,
                    v.fuelSystemStatus
                );

                break;

            case 0x04:

                appendByte(
                    response,
                    percentage(v.engineLoadPct)
                );

                break;

            case 0x05:

                appendByte(
                    response,
                    temperature(v.coolantTempC)
                );

                break;

            case 0x06:

                appendByte(
                    response,
                    fuelTrim(v.shortTermFuelTrimPct)
                );

                break;

            case 0x07:

                appendByte(
                    response,
                    fuelTrim(v.longTermFuelTrimPct)
                );

                break;

            case 0x0B:

                appendByte(
                    response,
                    encode(v.manifoldPressureKpa, 255)
                );

                break;

            case 0x0C:

                append16(
                    response,
                    encode(v.engineRpm * 4.0f, 65535)
                );

                break;

            case 0x0D:

                appendByte(
                    response,
                    encode(v.speedKph, 255)
                );

                break;

            case 0x0E:

                appendByte(
                    response,
                    encode(
                        (v.timingAdvanceDeg + 64.0f)
                        * 2.0f,
                        255
                    )
                );

                break;

            case 0x0F:

                appendByte(
                    response,
                    temperature(v.intakeAirTempC)
                );

                break;

            case 0x10:

                append16(
                    response,
                    encode(
                        v.massAirflowGps * 100.0f,
                        65535
                    )
                );

                break;

            case 0x11:

                appendByte(
                    response,
                    percentage(v.throttlePositionPct)
                );

                break;

            case 0x1F:

                append16(
                    response,
                    v.engineRuntimeSec > 65535
                        ? 65535
                        : v.engineRuntimeSec
                );

                break;

            case 0x21:

                append16(
                    response,
                    encode(v.distanceWithMilKm, 65535)
                );

                break;

            case 0x23:

                append16(
                    response,
                    encode(
                        v.fuelRailGaugePressureKpa / 10.0f,
                        65535
                    )
                );

                break;

            case 0x2C:

                appendByte(
                    response,
                    percentage(v.commandedEgrPct)
                );

                break;

            case 0x2D:

                appendByte(
                    response,
                    fuelTrim(v.egrErrorPct)
                );

                break;

            case 0x2F:

                appendByte(
                    response,
                    percentage(v.fuelLevelPct)
                );

                break;

            case 0x30:

                appendByte(
                    response,
                    v.warmupCyclesSinceClear
                );

                break;

            case 0x31:

                append16(
                    response,
                    encode(
                        v.distanceSinceClearKm,
                        65535
                    )
                );

                break;

            case 0x3C:

                append16(
                    response,
                    encode(
                        (v.catalystTempC + 40.0f)
                        * 10.0f,
                        65535
                    )
                );

                break;

            case 0x42:

                append16(
                    response,
                    encode(
                        v.controlModuleVoltage * 1000.0f,
                        65535
                    )
                );

                break;

            case 0x46:

                appendByte(
                    response,
                    temperature(v.ambientTempC)
                );

                break;

            case 0x59:

                append16(
                    response,
                    encode(
                        v.fuelRailAbsolutePressureKpa
                        / 10.0f,
                        65535
                    )
                );

                break;

            case 0x5E:

                append16(
                    response,
                    encode(v.fuelRateLph / 0.05f, 65535)
                );

                break;

            case 0x61:

                appendByte(
                    response,
                    encode(
                        v.requestedTorquePct + 125.0f,
                        255
                    )
                );

                break;

            case 0x62:

                appendByte(
                    response,
                    encode(
                        v.actualTorquePct + 125.0f,
                        255
                    )
                );

                break;

            case 0x63:

                append16(
                    response,
                    encode(v.referenceTorqueNm, 65535)
                );

                break;

            case 0xA6:

                append32(
                    response,
                    encode(
                        v.odometerKm * 10.0f,
                        UINT32_MAX
                    )
                );

                break;

            default:
                return "NO DATA";
        }

        // Discard the entire response if any
        // numerical field failed encoding.
        if (encodingFailed) {

            Serial.printf(
                "[ELM327] Invalid numerical value for PID %02X\n",
                static_cast<unsigned int>(pid)
            );

            return "NO DATA";
        }

        return response;
    }
}

namespace ELM327 {

    void begin() {

        reset();

        commandCount = 0;
        errorCount = 0;
    }

    void reset() {

        settings = AdapterSettings{};
        encodingFailed = false;
    }

    CommandResponse processCommand(
        const String& rawCommand
    ) {
        commandCount++;

        String command =
            normalizeCommand(rawCommand);

        bool echo = settings.echoEnabled;

        if (command.length() == 0 ||
            command.length() >
                Config::MAX_COMMAND_LENGTH) {

            return makeResponse(
                command,
                "?",
                ResponseStatus::InvalidCommand,
                echo
            );
        }

        // Adapter configuration commands.

        if (command == "ATZ") {

            reset();

            return makeResponse(
                command,
                "ELM327 SIMULATOR",
                ResponseStatus::Success,
                echo
            );
        }

        if (command == "ATI") {

            return makeResponse(
                command,
                "DriveSense OBD Emulator",
                ResponseStatus::Success,
                echo
            );
        }

        if (command == "ATD") {

            reset();

            return makeResponse(
                command,
                "OK",
                ResponseStatus::Success,
                echo
            );
        }

        if (command == "ATE0" ||
            command == "ATE1") {

            settings.echoEnabled =
                command == "ATE1";

        } else if (command == "ATL0" ||
                   command == "ATL1") {

            settings.linefeedsEnabled =
                command == "ATL1";

        } else if (command == "ATS0" ||
                   command == "ATS1") {

            settings.spacesEnabled =
                command == "ATS1";

        } else if (command == "ATH0" ||
                   command == "ATH1") {

            settings.headersEnabled =
                command == "ATH1";

        } else if (command == "ATSP0" ||
                   command == "ATSP7") {

            settings.protocol =
                command == "ATSP7" ? 7 : 0;

        } else if (command == "ATDP") {

            String protocol =
                settings.protocol == 0
                    ? "AUTO, ISO 15765-4 CAN (29/500)"
                    : "ISO 15765-4 CAN (29/500)";

            return makeResponse(
                command,
                protocol,
                ResponseStatus::Success,
                echo
            );

        } else if (command == "ATDPN") {

            return makeResponse(
                command,
                settings.protocol == 0 ? "A7" : "7",
                ResponseStatus::Success,
                echo
            );

        } else if (command == "ATRV") {

            const float adapterVoltage =
                Vehicle::getState().adapterVoltage;

            // Validate adapter voltage separately
            // because ATRV does not use encode().
            if (!isfinite(adapterVoltage) ||
                adapterVoltage < 0.0f ||
                adapterVoltage > 60.0f) {

                Serial.println(
                    "[ELM327] Invalid adapter voltage"
                );

                return makeResponse(
                    command,
                    "NO DATA",
                    ResponseStatus::NoData,
                    echo
                );
            }

            String voltage = String(
                adapterVoltage,
                1
            );

            voltage += "V";

            return makeResponse(
                command,
                voltage,
                ResponseStatus::Success,
                echo
            );

        } else if (command.startsWith("AT")) {

            return makeResponse(
                command,
                "?",
                ResponseStatus::UnsupportedCommand,
                echo
            );

        } else {

            // OBD-II current-data requests.

            uint8_t pid = 0;

            if (!parsePID(command, pid)) {

                return makeResponse(
                    command,
                    "?",
                    ResponseStatus::UnsupportedCommand,
                    echo
                );
            }

            if (Vehicle::getFault() ==
                Vehicle::FaultMode::CommunicationTimeout) {

                CommandResponse response;

                response.status =
                    ResponseStatus::Timeout;

                response.shouldRespond = false;

                errorCount++;

                return response;
            }

            if (Vehicle::getFault() ==
                Vehicle::FaultMode::MalformedResponse) {

                return makeResponse(
                    command,
                    "41 ZZ GG",
                    ResponseStatus::Malformed,
                    echo
                );
            }

            if ((!isSupported(pid) &&
                 !isDiscoveryPID(pid)) ||
                !Vehicle::isPIDAvailable(pid)) {

                return makeResponse(
                    command,
                    "NO DATA",
                    ResponseStatus::NoData,
                    echo
                );
            }

            // Encode first, then determine whether
            // the resulting response is valid.
            const String payload = encodePID(pid);

            if (encodingFailed ||
                payload == "NO DATA") {

                return makeResponse(
                    command,
                    "NO DATA",
                    ResponseStatus::NoData,
                    echo
                );
            }

            return makeResponse(
                command,
                payload,
                ResponseStatus::Success,
                echo
            );
        }

        return makeResponse(
            command,
            "OK",
            ResponseStatus::Success,
            echo
        );
    }

    const AdapterSettings& getSettings() {

        return settings;
    }

    uint32_t getCommandCount() {

        return commandCount;
    }

    uint32_t getErrorCount() {

        return errorCount;
    }

    const char* getStatusName(
        ResponseStatus status
    ) {
        switch (status) {

            case ResponseStatus::Success:
                return "Success";

            case ResponseStatus::NoData:
                return "No data";

            case ResponseStatus::InvalidCommand:
                return "Invalid command";

            case ResponseStatus::UnsupportedCommand:
                return "Unsupported command";

            case ResponseStatus::Timeout:
                return "Timeout";

            case ResponseStatus::Malformed:
                return "Malformed response";

            default:
                return "Unknown";
        }
    }
}
