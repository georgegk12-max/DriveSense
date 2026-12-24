
#include <Arduino.h>
#include <math.h>
#include <string.h>
#include <stdlib.h>

#include "config.h"
#include "bluetooth.h"
#include "telemetry.h"
#include "obd_decoder.h"
#include "obd_manager.h"

namespace {

    using OBDManager::State;

    enum class RequestType : uint8_t {
        None,
        Initialization,
        Discovery,
        Sensor,
        AdapterVoltage
    };

    struct PollEntry {
        uint8_t pid;
        uint32_t intervalMs;
        uint32_t lastRequestMs;
        bool requested;
    };

    PollEntry pollTable[] = {

        // Fast-changing sensors
        {0x0C, 250, 0, false},
        {0x0D, 250, 0, false},

        // Engine performance
        {0x04, 500, 0, false},
        {0x11, 500, 0, false},
        {0x0E, 1000, 0, false},

        // Air intake
        {0x0B, 1000, 0, false},
        {0x10, 1000, 0, false},

        // Electrical
        {0x42, 1000, 0, false},

        // Fuel system
        {0x06, 1000, 0, false},
        {0x07, 1000, 0, false},
        {0x03, 2000, 0, false},

        // Independent fuel pressure measurements
        {0x23, 2000, 0, false},
        {0x59, 2000, 0, false},

        {0x5E, 2000, 0, false},
        {0x2F, 10000, 0, false},

        // Temperature
        {0x05, 2000, 0, false},
        {0x0F, 2000, 0, false},
        {0x46, 5000, 0, false},
        {0x3C, 5000, 0, false},

        // Torque
        {0x61, 2000, 0, false},
        {0x62, 2000, 0, false},
        {0x63, 30000, 0, false},

        // Emissions
        {0x2C, 5000, 0, false},
        {0x2D, 5000, 0, false},

        // Diagnostics
        {0x01, 5000, 0, false},
        {0x1F, 5000, 0, false},
        {0x21, 30000, 0, false},
        {0x30, 30000, 0, false},
        {0x31, 30000, 0, false},
        {0xA6, 30000, 0, false}
    };

    constexpr size_t POLL_COUNT =
        sizeof(pollTable) / sizeof(pollTable[0]);

    constexpr const char* INIT_COMMANDS[] = {
        "ATZ",
        "ATE0",
        "ATL0",
        "ATS1",
        "ATH0",
        "ATSP0"
    };

    constexpr size_t INIT_COUNT =
        sizeof(INIT_COMMANDS) /
        sizeof(INIT_COMMANDS[0]);

    constexpr uint32_t REQUEST_GAP_MS = 25;
    constexpr uint32_t VOLTAGE_INTERVAL_MS = 1000;
    constexpr uint32_t RECOVERY_INTERVAL_MS = 5000;

    constexpr uint8_t MAX_CONSECUTIVE_ERRORS = 3;

    State state = State::Uninitialized;

    Telemetry telemetry;

    OBDManager::Statistics statistics;

    bool initialized = false;
    bool autoReconnect = false;
    bool newTelemetry = false;

    bool supportedPIDs[256] = {};
    bool knownPIDs[256] = {};

    RequestType pendingRequest = RequestType::None;

    uint8_t pendingPID = 0;
    uint8_t discoveryBase = 0;

    size_t initializationIndex = 0;
    size_t pollIndex = 0;

    uint32_t requestStartedMs = 0;
    uint32_t lastRequestFinishedMs = 0;
    uint32_t lastVoltageRequestMs = 0;
    uint32_t lastRecoveryMs = 0;

    bool voltageRequested = false;

    uint8_t consecutiveErrors = 0;

    char lastError[128] = {};

    void setState(State next) {

        state = next;
    }

    void setError(const char* message) {

        snprintf(
            lastError,
            sizeof(lastError),
            "%s",
            message
        );

        Serial.printf(
            "[OBD ERROR] %s\n",
            lastError
        );
    }

    SensorReading* readingForPID(uint8_t pid) {

        switch (pid) {

            case 0x03:
                return &telemetry.fuelSystemStatus;

            case 0x04:
                return &telemetry.engineLoadPct;

            case 0x05:
                return &telemetry.coolantTempF;

            case 0x06:
                return &telemetry.shortTermFuelTrimPct;

            case 0x07:
                return &telemetry.longTermFuelTrimPct;

            case 0x0B:
                return &telemetry.manifoldPressureKpa;

            case 0x0C:
                return &telemetry.engineRpm;

            case 0x0D:
                return &telemetry.speedMph;

            case 0x0E:
                return &telemetry.timingAdvanceDeg;

            case 0x0F:
                return &telemetry.intakeAirTempF;

            case 0x10:
                return &telemetry.massAirflowGps;

            case 0x11:
                return &telemetry.throttlePositionPct;

            case 0x1F:
                return &telemetry.engineRuntimeSec;

            case 0x21:
                return &telemetry.distanceWithMilKm;

            // Gauge pressure
            case 0x23:
                return &telemetry.fuelRailGaugePressureKpa;

            case 0x2C:
                return &telemetry.commandedEgrPct;

            case 0x2D:
                return &telemetry.egrErrorPct;

            case 0x2F:
                return &telemetry.fuelLevelPct;

            case 0x30:
                return &telemetry.warmupCyclesSinceClear;

            case 0x31:
                return &telemetry.distanceSinceClearKm;

            case 0x3C:
                return &telemetry.catalystTempF;

            case 0x42:
                return &telemetry.controlModuleVoltage;

            case 0x46:
                return &telemetry.ambientTempF;

            // Absolute pressure
            case 0x59:
                return &telemetry.fuelRailAbsolutePressureKpa;

            case 0x5E:
                return &telemetry.fuelRateLph;

            case 0x61:
                return &telemetry.requestedTorquePct;

            case 0x62:
                return &telemetry.actualTorquePct;

            case 0x63:
                return &telemetry.referenceTorqueNm;

            case 0xA6:
                return &telemetry.odometerKm;

            default:
                return nullptr;
        }
    }

    void markPID(
        uint8_t pid,
        SensorStatus status
    ) {

        SensorReading* reading =
            readingForPID(pid);

        if (reading != nullptr) {

            reading->status = status;
        }

        if (pid == 0x01) {

            telemetry.malfunctionIndicator.status =
                status;

            telemetry.troubleCodeCount.status =
                status;

            telemetry.readinessValid = false;
        }
    }

    void markAllStale() {

        for (size_t i = 0; i < POLL_COUNT; i++) {

            SensorReading* reading =
                readingForPID(pollTable[i].pid);

            if (reading && reading->isValid()) {

                reading->status =
                    SensorStatus::Stale;
            }
        }

        if (telemetry.adapterVoltage.isValid()) {

            telemetry.adapterVoltage.status =
                SensorStatus::Stale;
        }

        if (telemetry.malfunctionIndicator.isValid()) {

            telemetry.malfunctionIndicator.status =
                SensorStatus::Stale;
        }

        if (telemetry.troubleCodeCount.isValid()) {

            telemetry.troubleCodeCount.status =
                SensorStatus::Stale;
        }

        telemetry.readinessValid = false;

        telemetry.engineState =
            EngineState::Unknown;

        newTelemetry = true;
    }

    void updateStaleReadings(uint32_t now) {

        for (size_t i = 0; i < POLL_COUNT; i++) {

            PollEntry& entry = pollTable[i];

            SensorReading* reading =
                readingForPID(entry.pid);

            uint32_t maximumAge =
                entry.intervalMs * 5;

            if (maximumAge < 5000) {

                maximumAge = 5000;
            }

            if (reading &&
                reading->isValid() &&
                !reading->isFresh(now, maximumAge)) {

                reading->status =
                    SensorStatus::Stale;

                newTelemetry = true;
            }
        }

        if (telemetry.adapterVoltage.isValid() &&
            !telemetry.adapterVoltage.isFresh(
                now,
                5000
            )) {

            telemetry.adapterVoltage.status =
                SensorStatus::Stale;

            newTelemetry = true;
        }

        if (telemetry.readinessValid &&
            now - telemetry.readinessTimestampMs >
                25000) {

            markPID(0x01, SensorStatus::Stale);

            newTelemetry = true;
        }
    }

    void updateEngineState() {

        if (!telemetry.engineRpm.isValid()) {

            telemetry.engineState =
                EngineState::Unknown;

            return;
        }

        float rpm = telemetry.engineRpm.value;

        if (rpm < 50.0f) {

            telemetry.engineState =
                EngineState::EngineOff;

        } else if (rpm < 500.0f) {

            telemetry.engineState =
                EngineState::Starting;

        } else if (
            telemetry.coolantTempF.isValid() &&
            telemetry.coolantTempF.value < 160.0f
        ) {

            telemetry.engineState =
                EngineState::WarmingUp;

        } else if (
            telemetry.speedMph.isValid() &&
            telemetry.speedMph.value < 1.0f
        ) {

            telemetry.engineState =
                EngineState::Idling;

        } else if (telemetry.speedMph.isValid()) {

            telemetry.engineState =
                EngineState::Running;

        } else {

            telemetry.engineState =
                EngineState::Unknown;
        }
    }

    void publishTelemetry(uint32_t now) {

        telemetry.timestampMs = now;

        telemetry.sequenceNumber++;

        updateEngineState();

        newTelemetry = true;
    }

    void resetPolling() {

        memset(
            supportedPIDs,
            0,
            sizeof(supportedPIDs)
        );

        memset(
            knownPIDs,
            0,
            sizeof(knownPIDs)
        );

        for (size_t i = 0; i < POLL_COUNT; i++) {

            pollTable[i].lastRequestMs = 0;

            pollTable[i].requested = false;
        }

        telemetry = Telemetry{};

        telemetry.source = DataSource::Emulator;

        initializationIndex = 0;
        discoveryBase = 0;
        pollIndex = 0;

        pendingRequest = RequestType::None;

        voltageRequested = false;

        consecutiveErrors = 0;

        newTelemetry = true;
    }

    void recover(const char* reason) {

        setError(reason);

        if (Bluetooth::isConnected() ||
            state == State::Polling ||
            state == State::InitializingAdapter ||
            state == State::DiscoveringPIDs) {

            statistics.disconnections++;
        }

        Bluetooth::disconnect();

        pendingRequest = RequestType::None;

        markAllStale();

        lastRecoveryMs = millis();

        setState(State::Recovering);
    }

    bool sendRequest(
        const char* command,
        RequestType type,
        uint8_t pid = 0
    ) {

        if (pendingRequest != RequestType::None) {

            return false;
        }

        if (!Bluetooth::sendCommand(command)) {

            recover("Bluetooth command failed");

            return false;
        }

        pendingRequest = type;

        pendingPID = pid;

        requestStartedMs = millis();

        statistics.commandsSent++;

        return true;
    }

    bool sendPID(
        uint8_t pid,
        RequestType type
    ) {

        char command[5];

        snprintf(
            command,
            sizeof(command),
            "01%02X",
            static_cast<unsigned int>(pid)
        );

        return sendRequest(
            command,
            type,
            pid
        );
    }

    int hexValue(char c) {

        if (c >= '0' && c <= '9') {

            return c - '0';
        }

        if (c >= 'A' && c <= 'F') {

            return c - 'A' + 10;
        }

        if (c >= 'a' && c <= 'f') {

            return c - 'a' + 10;
        }

        return -1;
    }

    bool decodeDiscovery(
        const String& response,
        uint8_t expectedBase,
        uint32_t& bitmap
    ) {

        String remaining = response;

        remaining.replace("\r", "\n");

        remaining.replace(">", "\n");

        bool found = false;

        while (remaining.length() > 0) {

            int separator =
                remaining.indexOf('\n');

            String line;

            if (separator < 0) {

                line = remaining;

                remaining = "";

            } else {

                line = remaining.substring(
                    0,
                    separator
                );

                remaining.remove(
                    0,
                    separator + 1
                );
            }

            line.trim();

            line.toUpperCase();

            line.replace(" ", "");

            line.replace("\t", "");

            if (line.length() == 0) {

                continue;
            }

            if (line.startsWith("SEARCHING...")) {

                line.remove(0, 12);

                if (line.length() == 0) {

                    continue;
                }
            }

            char expected[5];

            snprintf(
                expected,
                sizeof(expected),
                "41%02X",
                static_cast<unsigned int>(
                    expectedBase
                )
            );

            if (line.length() != 12 ||
                !line.startsWith(expected) ||
                found) {

                return false;
            }

            uint32_t value = 0;

            for (size_t i = 4; i < 12; i++) {

                int digit = hexValue(line[i]);

                if (digit < 0) {

                    return false;
                }

                value =
                    (value << 4) |
                    static_cast<uint32_t>(digit);
            }

            bitmap = value;

            found = true;
        }

        return found;
    }

    void applyDiscovery(
        uint8_t base,
        uint32_t bitmap
    ) {

        for (uint8_t offset = 1;
             offset <= 32;
             offset++) {

            uint16_t pid =
                static_cast<uint16_t>(base) +
                offset;

            if (pid > 255) {

                break;
            }

            knownPIDs[pid] = true;

            supportedPIDs[pid] =
                (bitmap &
                    (uint32_t(1) <<
                        (32 - offset))) != 0;
        }
    }

    void finishDiscovery() {

        for (size_t i = 0; i < POLL_COUNT; i++) {

            uint8_t pid = pollTable[i].pid;

            if (!knownPIDs[pid]) {

                knownPIDs[pid] = true;

                supportedPIDs[pid] = false;
            }

            if (!supportedPIDs[pid]) {

                markPID(
                    pid,
                    SensorStatus::Unsupported
                );

                statistics.unsupportedPIDs++;
            }
        }

        Serial.printf(
            "[OBD] Supported sensor PIDs: %u\n",
            OBDManager::getSupportedPIDCount()
        );

        setState(State::Polling);
    }

    bool initializationResponseValid(
        String response
    ) {

        response.toUpperCase();

        if (response.indexOf("ERROR") >= 0 ||
            response.indexOf("?") >= 0 ||
            response.indexOf("NO DATA") >= 0) {

            return false;
        }

        if (initializationIndex == 0) {

            return response.indexOf("ELM327") >= 0;
        }

        response.replace(">", "\n");

        response.replace("\r", "\n");

        while (response.length() > 0) {

            int separator =
                response.indexOf('\n');

            String line;

            if (separator < 0) {

                line = response;

                response = "";

            } else {

                line = response.substring(
                    0,
                    separator
                );

                response.remove(
                    0,
                    separator + 1
                );
            }

            line.trim();

            if (line == "OK") {

                return true;
            }
        }

        return false;
    }

    void processResponse() {

        if (!Bluetooth::responseAvailable()) {

            return;
        }

        String response =
            Bluetooth::readResponse();

        uint32_t now = millis();

        RequestType completedType =
            pendingRequest;

        uint8_t completedPID = pendingPID;

        pendingRequest = RequestType::None;

        lastRequestFinishedMs = now;

        if (completedType == RequestType::None) {

            return;
        }

        statistics.responsesReceived++;

        statistics.lastResponseMs = now;

        float responseTime =
            now - requestStartedMs;

        if (statistics.responsesReceived == 1) {

            statistics.averageResponseTimeMs =
                responseTime;

        } else {

            statistics.averageResponseTimeMs +=
                (responseTime -
                 statistics.averageResponseTimeMs) /
                statistics.responsesReceived;
        }

        if (completedType ==
            RequestType::Initialization) {

            if (!initializationResponseValid(
                    response
                )) {

                recover(
                    "Adapter initialization failed"
                );

                return;
            }

            initializationIndex++;

            if (initializationIndex >= INIT_COUNT) {

                discoveryBase = 0;

                setState(State::DiscoveringPIDs);
            }

            return;
        }

        if (completedType ==
            RequestType::Discovery) {

            uint32_t bitmap = 0;

            if (!decodeDiscovery(
                    response,
                    completedPID,
                    bitmap
                )) {

                recover(
                    "Invalid PID discovery response"
                );

                return;
            }

            applyDiscovery(
                completedPID,
                bitmap
            );

            if ((bitmap & 1) != 0 &&
                completedPID < 0xA0) {

                discoveryBase =
                    completedPID + 0x20;

            } else {

                finishDiscovery();
            }

            return;
        }

        OBD::DecodeResult result;

        if (completedType ==
            RequestType::AdapterVoltage) {

            result = OBD::decodeAdapterVoltage(
                response.c_str(),
                telemetry,
                now
            );

        } else {

            result = OBD::decodeResponse(
                completedPID,
                response.c_str(),
                telemetry,
                now
            );
        }

        if (result == OBD::DecodeResult::Success) {

            statistics.successfulDecodes++;

            statistics.lastSuccessfulDecodeMs =
                now;

            consecutiveErrors = 0;

            publishTelemetry(now);

            return;
        }

        statistics.failedDecodes++;

        SensorStatus failureStatus =
            SensorStatus::Invalid;

        if (result == OBD::DecodeResult::NoData) {

            statistics.noDataResponses++;

            failureStatus =
                SensorStatus::Unavailable;

            consecutiveErrors = 0;

        } else {

            consecutiveErrors++;
        }

        if (completedType ==
            RequestType::AdapterVoltage) {

            telemetry.adapterVoltage.status =
                failureStatus;

        } else {

            // Each PID updates only its own status.
            // A failed gauge pressure request does
            // not invalidate absolute pressure.

            markPID(
                completedPID,
                failureStatus
            );
        }

        publishTelemetry(now);

        Serial.printf(
            "[OBD] Decode failure: %s\n",
            OBD::resultToString(result)
        );

        if (consecutiveErrors >=
            MAX_CONSECUTIVE_ERRORS) {

            recover("Repeated invalid responses");
        }
    }

    void schedulePolling(uint32_t now) {

        if (!voltageRequested ||
            now - lastVoltageRequestMs >=
                VOLTAGE_INTERVAL_MS) {

            if (sendRequest(
                    "ATRV",
                    RequestType::AdapterVoltage
                )) {

                lastVoltageRequestMs = now;

                voltageRequested = true;
            }

            return;
        }

        // Round-robin scheduling prevents
        // fast sensors from starving slower sensors.

        for (size_t checked = 0;
             checked < POLL_COUNT;
             checked++) {

            PollEntry& entry =
                pollTable[pollIndex];

            pollIndex++;

            if (pollIndex >= POLL_COUNT) {

                pollIndex = 0;

                statistics.completedPollCycles++;
            }

            if (!supportedPIDs[entry.pid]) {

                continue;
            }

            if (entry.requested &&
                now - entry.lastRequestMs <
                    entry.intervalMs) {

                continue;
            }

            if (sendPID(
                    entry.pid,
                    RequestType::Sensor
                )) {

                entry.lastRequestMs = now;

                entry.requested = true;
            }

            return;
        }
    }
}

namespace OBDManager {

    bool begin() {

        if (initialized) {

            return true;
        }

        if (!Bluetooth::begin()) {

            setError(
                "Bluetooth initialization failed"
            );

            setState(State::Error);

            return false;
        }

        Bluetooth::setAutoReconnect(false);

        resetPolling();

        initialized = true;

        setState(State::Disconnected);

        return true;
    }

    bool connect() {

        if (!initialized) {

            return false;
        }

        if (Bluetooth::isConnected()) {

            return true;
        }

        statistics.connectionAttempts++;

        setState(State::Scanning);

        if (!Bluetooth::scan()) {

            recover("OBD emulator not found");

            return false;
        }

        setState(State::Connecting);

        if (!Bluetooth::connect()) {

            recover(
                "OBD emulator connection failed"
            );

            return false;
        }

        Bluetooth::AdapterInfo adapter =
            Bluetooth::getAdapterInfo();

        // Emulator-only safety restriction.
        // Real vehicle adapters remain disabled.

        if (adapter.type !=
            Bluetooth::AdapterType::Emulator) {

            recover(
                "Non-emulator adapter rejected"
            );

            return false;
        }

        statistics.successfulConnections++;

        resetPolling();

        lastError[0] = '\0';

        lastRequestFinishedMs = millis();

        setState(State::InitializingAdapter);

        return true;
    }

    void update() {

        if (!initialized) {

            return;
        }

        Bluetooth::update();

        uint32_t now = millis();

        updateStaleReadings(now);

        updateEngineState();

        if (state == State::Recovering) {

            if (autoReconnect &&
                now - lastRecoveryMs >=
                    RECOVERY_INTERVAL_MS) {

                connect();
            }

            return;
        }

        if (state == State::Disconnected ||
            state == State::Error) {

            return;
        }

        if (Bluetooth::hasTimedOut()) {

            statistics.timeouts++;

            recover("OBD response timeout");

            return;
        }

        if (!Bluetooth::isConnected()) {

            recover("Bluetooth connection lost");

            return;
        }

        processResponse();

        if (state == State::Recovering ||
            state == State::Error) {

            return;
        }

        if (pendingRequest != RequestType::None) {

            return;
        }

        if (millis() - lastRequestFinishedMs <
            REQUEST_GAP_MS) {

            return;
        }

        switch (state) {

            case State::InitializingAdapter:

                if (initializationIndex < INIT_COUNT) {

                    sendRequest(
                        INIT_COMMANDS[
                            initializationIndex
                        ],
                        RequestType::Initialization
                    );
                }

                break;

            case State::DiscoveringPIDs:

                sendPID(
                    discoveryBase,
                    RequestType::Discovery
                );

                break;

            case State::Polling:

                schedulePolling(millis());

                break;

            default:

                break;
        }
    }

    void disconnect() {

        autoReconnect = false;

        if (Bluetooth::isConnected()) {

            statistics.disconnections++;
        }

        Bluetooth::disconnect();

        pendingRequest = RequestType::None;

        markAllStale();

        setState(State::Disconnected);
    }

    void stop() {

        disconnect();
    }

    bool isConnected() {

        return Bluetooth::isConnected();
    }

    bool isReady() {

        return state == State::Polling &&
               Bluetooth::isConnected();
    }

    bool isPolling() {

        return isReady();
    }

    void setAutoReconnect(bool enabled) {

        autoReconnect = enabled;
    }

    const Telemetry& getTelemetry() {

        return telemetry;
    }

    bool hasNewTelemetry() {

        return newTelemetry;
    }

    void acknowledgeTelemetry() {

        newTelemetry = false;
    }

    bool isPIDSupported(uint8_t pid) {

        return supportedPIDs[pid];
    }

    bool isPIDSupportKnown(uint8_t pid) {

        return knownPIDs[pid];
    }

    uint16_t getSupportedPIDCount() {

        uint16_t count = 0;

        for (uint16_t pid = 1;
             pid < 256;
             pid++) {

            if (pid % 0x20 != 0 &&
                supportedPIDs[pid]) {

                count++;
            }
        }

        return count;
    }

    State getState() {

        return state;
    }

    const char* getStateName() {

        switch (state) {

            case State::Uninitialized:
                return "Uninitialized";

            case State::Disconnected:
                return "Disconnected";

            case State::Scanning:
                return "Scanning";

            case State::Connecting:
                return "Connecting";

            case State::InitializingAdapter:
                return "Initializing adapter";

            case State::DiscoveringPIDs:
                return "Discovering PIDs";

            case State::Polling:
                return "Polling";

            case State::Recovering:
                return "Recovering";

            case State::Error:
                return "Error";

            default:
                return "Unknown";
        }
    }

    const char* getLastError() {

        return lastError;
    }

    const Statistics& getStatistics() {

        return statistics;
    }

    void resetStatistics() {

        statistics = Statistics{};
    }
}
