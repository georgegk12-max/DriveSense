
#pragma once

#include <Arduino.h>
#include <stdint.h>

namespace ELM327 {

    enum class ResponseStatus : uint8_t {
        Success,
        NoData,
        InvalidCommand,
        UnsupportedCommand,
        Timeout,
        Malformed
    };

    struct AdapterSettings {

        bool echoEnabled = true;
        bool linefeedsEnabled = false;
        bool spacesEnabled = true;
        bool headersEnabled = false;

        uint8_t protocol = 0;
    };

    struct CommandResponse {

        String data;

        ResponseStatus status =
            ResponseStatus::Success;

        bool shouldRespond = true;
    };

    // Adapter lifecycle
    void begin();
    void reset();

    // Command processing
    CommandResponse processCommand(
        const String& command
    );

    // Adapter configuration
    const AdapterSettings& getSettings();

    // Communication statistics
    uint32_t getCommandCount();
    uint32_t getErrorCount();

    const char* getStatusName(
        ResponseStatus status
    );
}
