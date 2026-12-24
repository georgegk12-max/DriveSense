#include <Arduino.h>
#include <math.h>
#include "obd2.h"

namespace {

    int hexValue(char character) {

        if (character >= '0' && character <= '9') {
            return character - '0';
        }

        if (character >= 'A' && character <= 'F') {
            return character - 'A' + 10;
        }

        if (character >= 'a' && character <= 'f') {
            return character - 'a' + 10;
        }

        return -1;
    }

    bool readHexByte(
        const String& text,
        unsigned int position,
        uint8_t& value
    ) {

        if (position + 1 >= text.length()) {
            return false;
        }

        int high = hexValue(text[position]);
        int low = hexValue(text[position + 1]);

        if (high < 0 || low < 0) {
            return false;
        }

        value = static_cast<uint8_t>(
            high * 16 + low
        );

        return true;
    }

    bool decodeLine(
        String line,
        OBD2::PID pid,
        float& value
    ) {

        line.trim();
        line.replace(" ", "");
        line.replace("\t", "");
        line.toUpperCase();

        uint8_t mode;
        uint8_t responsePID;
        uint8_t A;
        uint8_t B = 0;

        if (!readHexByte(line, 0, mode) ||
            !readHexByte(line, 2, responsePID)) {

            return false;
        }

        if (mode != 0x41 ||
            responsePID != static_cast<uint8_t>(pid)) {

            return false;
        }

        bool requiresTwoBytes =
            pid == OBD2::PID::ENGINE_RPM ||
            pid == OBD2::PID::MODULE_VOLTAGE ||
            pid == OBD2::PID::ENGINE_RUNTIME;

        unsigned int expectedLength =
            requiresTwoBytes ? 8 : 6;

        if (line.length() != expectedLength) {
            return false;
        }

        if (!readHexByte(line, 4, A)) {
            return false;
        }

        if (requiresTwoBytes &&
            !readHexByte(line, 6, B)) {

            return false;
        }

        switch (pid) {

            case OBD2::PID::ENGINE_RPM:

                value = (256.0f * A + B) / 4.0f;
                break;

            case OBD2::PID::VEHICLE_SPEED:

                value = A * 0.621371f;
                break;

            case OBD2::PID::COOLANT_TEMP:
            case OBD2::PID::INTAKE_AIR_TEMP:

                value = (A - 40.0f) * 1.8f + 32.0f;
                break;

            case OBD2::PID::ENGINE_LOAD:
            case OBD2::PID::THROTTLE_POSITION:
            case OBD2::PID::FUEL_LEVEL:

                value = A * 100.0f / 255.0f;
                break;

            case OBD2::PID::MODULE_VOLTAGE:

                value = (256.0f * A + B) / 1000.0f;
                break;

            case OBD2::PID::ENGINE_RUNTIME:

                value = 256.0f * A + B;
                break;

            default:

                return false;
        }

        return true;
    }

}

namespace OBD2 {

    String buildCommand(PID pid) {

        char command[6];

        snprintf(
            command,
            sizeof(command),
            "01%02X\r",
            static_cast<unsigned int>(pid)
        );

        return String(command);
    }

    bool decodeResponse(
        const String& response,
        PID pid,
        float& value
    ) {

        value = NAN;

        String line;
        float decodedValue = NAN;
        bool found = false;

        for (unsigned int i = 0;
             i <= response.length();
             i++) {

            char character =
                i < response.length()
                ? response[i]
                : '\n';

            if (character == '\r' ||
                character == '\n' ||
                character == '>') {

                if (line.length() > 0) {

                    float candidate = NAN;

                    if (decodeLine(
                        line,
                        pid,
                        candidate
                    )) {

                        if (found &&
                            fabsf(candidate - decodedValue)
                            > 0.001f) {

                            return false;
                        }

                        decodedValue = candidate;
                        found = true;
                    }

                    line = "";
                }

            } else {

                line += character;
            }
        }

        if (found) {

            value = decodedValue;
            return true;
        }

        return false;
    }

}