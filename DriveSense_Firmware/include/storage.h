
#pragma once

#include <stdint.h>

#include "telemetry.h"
#include "diagnostics.h"

namespace Storage {

    constexpr uint16_t CSV_SCHEMA_VERSION = 3;
    constexpr uint16_t EVENT_CSV_SCHEMA_VERSION = 1;

    enum class StorageState : uint8_t {
        Uninitialized,
        Unavailable,
        Ready,
        Recording,
        Error
    };

    struct Statistics {

        // Telemetry statistics

        uint32_t recordsWritten = 0;
        uint32_t bytesWritten = 0;
        uint32_t failedWrites = 0;
        uint32_t flushCount = 0;

        uint32_t sessionsStarted = 0;
        uint32_t sessionsCompleted = 0;

        uint32_t sessionStartMs = 0;
        uint32_t lastWriteMs = 0;
        uint32_t lastFlushMs = 0;

        // Storage capacity

        uint64_t cardCapacityBytes = 0;
        uint64_t usedSpaceBytes = 0;
        uint64_t freeSpaceBytes = 0;

        // Diagnostic event statistics

        uint32_t eventsWritten = 0;
        uint32_t eventBytesWritten = 0;
        uint32_t eventWriteFailures = 0;
        uint32_t eventFlushCount = 0;

        uint32_t eventFilesCreated = 0;
        uint32_t lastEventWriteMs = 0;
        uint32_t lastEventFlushMs = 0;

        uint32_t lastWrittenEventID = 0;
    };

    // Initialization and maintenance

    bool begin();

    void update();

    // Telemetry recording

    bool startSession(DataSource source);

    void endSession();

    bool flush();

    bool logTelemetry(
        uint32_t elapsedMs,
        const Telemetry& telemetry
    );

    // Diagnostic event recording

    bool beginEventLog();

    void endEventLog();

    bool flushEvents();

    bool logDiagnosticEvent(
        const Diagnostics::EventRecord& event,
        uint32_t associatedSessionID
    );

    bool isEventLogReady();

    const char* getEventFilename();

    const char* getEventLastError();

    uint32_t getEventLogID();

    uint32_t getEventRecordCount();

    // Storage state

    bool isReady();

    bool isRecording();

    StorageState getState();

    const char* getStateName();

    const char* getLastError();

    // Session information

    const char* getFilename();

    uint32_t getSessionID();

    uint32_t getRecordCount();

    DataSource getSessionSource();

    // Storage capacity

    uint64_t getCardCapacity();

    uint64_t getUsedSpace();

    uint64_t getFreeSpace();

    bool refreshCapacity();

    // Statistics

    const Statistics& getStatistics();

    void resetStatistics();
}
