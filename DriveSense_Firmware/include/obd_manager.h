
#pragma once

#include <stdint.h>

#include "telemetry.h"

namespace OBDManager {

    enum class State : uint8_t {
        Uninitialized,
        Disconnected,
        Scanning,
        Connecting,
        InitializingAdapter,
        DiscoveringPIDs,
        Polling,
        Recovering,
        Error
    };

    struct Statistics {

        uint32_t commandsSent = 0;
        uint32_t responsesReceived = 0;
        uint32_t successfulDecodes = 0;

        uint32_t failedDecodes = 0;
        uint32_t noDataResponses = 0;
        uint32_t unsupportedPIDs = 0;
        uint32_t timeouts = 0;

        uint32_t connectionAttempts = 0;
        uint32_t successfulConnections = 0;
        uint32_t disconnections = 0;

        uint32_t completedPollCycles = 0;

        uint32_t lastResponseMs = 0;
        uint32_t lastSuccessfulDecodeMs = 0;

        float averageResponseTimeMs = 0.0f;
    };

    // Manager lifecycle
    bool begin();
    void update();
    void stop();

    // Connection management
    bool connect();
    void disconnect();

    bool isConnected();
    bool isReady();
    bool isPolling();

    void setAutoReconnect(bool enabled);

    // Telemetry access
    const Telemetry& getTelemetry();

    bool hasNewTelemetry();
    void acknowledgeTelemetry();

    // PID capability discovery
    bool isPIDSupported(uint8_t pid);
    bool isPIDSupportKnown(uint8_t pid);

    uint16_t getSupportedPIDCount();

    // Manager status
    State getState();

    const char* getStateName();
    const char* getLastError();

    // Communication statistics
    const Statistics& getStatistics();

    void resetStatistics();
}
