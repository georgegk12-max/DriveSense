
#include <Arduino.h>
#include <math.h>

#include "config.h"
#include "display.h"
#include "storage.h"
#include "telemetry.h"
#include "obd_manager.h"
#include "diagnostics.h"

namespace {

    enum class OperatingMode : uint8_t {
        Emulator,
        Simulation
    };

    OperatingMode operatingMode =
        OperatingMode::Emulator;

    bool displayReady = false;
    bool storageReady = false;
    bool obdReady = false;
    bool diagnosticsReady = false;

    bool recordingEnabled = true;
    bool automaticOutput = true;
    bool automaticAlerts = true;

    bool emulatorSessionEstablished = false;

    uint32_t sessionStartMs = 0;
    uint32_t simulationStartMs = 0;
    uint32_t lastTelemetryMs = 0;
    uint32_t lastDisplayMs = 0;

    uint32_t packetCount = 0;

    constexpr uint32_t DISPLAY_INTERVAL_MS = 250;

    constexpr uint32_t ALERT_CYCLE_MS = 8000;
    constexpr uint32_t ALERT_VISIBLE_MS = 4000;

    // Diagnostic storage scheduling.

    constexpr uint32_t EVENT_WRITE_INTERVAL_MS = 100;
    constexpr uint32_t EVENT_RETRY_INTERVAL_MS = 5000;

    uint32_t lastEventWriteAttemptMs = 0;
    uint32_t lastEventOpenAttemptMs = 0;

    uint32_t eventWriteAttempts = 0;
    uint32_t eventWriteSuccesses = 0;
    uint32_t eventWriteFailures = 0;
    uint32_t eventOpenAttempts = 0;

    uint32_t lastEventWriteDurationMs = 0;
    uint32_t maximumEventWriteDurationMs = 0;

    uint32_t alertStartMs = 0;

    Diagnostics::FaultCode displayedFault =
        Diagnostics::FaultCode::None;

    Diagnostics::Severity displayedSeverity =
        Diagnostics::Severity::Normal;

    Telemetry simulatedTelemetry;

    // ========================================
    // GENERAL HELPERS
    // ========================================

    const char* modeName() {

        return operatingMode == OperatingMode::Emulator
            ? "EMULATOR"
            : "SIMULATION";
    }

    DataSource currentSource() {

        return operatingMode == OperatingMode::Emulator
            ? DataSource::Emulator
            : DataSource::Simulation;
    }

    const char* sensorStatusName(SensorStatus status) {

        switch (status) {

            case SensorStatus::Valid:
                return "VALID";

            case SensorStatus::Unsupported:
                return "UNSUPPORTED";

            case SensorStatus::Unavailable:
                return "UNAVAILABLE";

            case SensorStatus::Stale:
                return "STALE";

            case SensorStatus::Invalid:
                return "INVALID";

            default:
                return "UNKNOWN";
        }
    }

    const char* engineStateName(EngineState state) {

        switch (state) {

            case EngineState::EngineOff:
                return "OFF";

            case EngineState::Starting:
                return "STARTING";

            case EngineState::WarmingUp:
                return "WARMING UP";

            case EngineState::Idling:
                return "IDLING";

            case EngineState::Running:
                return "RUNNING";

            default:
                return "UNKNOWN";
        }
    }

    const Telemetry& currentTelemetry() {

        if (operatingMode == OperatingMode::Simulation) {
            return simulatedTelemetry;
        }

        return OBDManager::getTelemetry();
    }

    void printCounter(
        const char* name,
        uint32_t value
    ) {

        Serial.printf(
            "%s: %lu\n",
            name,
            static_cast<unsigned long>(value)
        );
    }

    void printReading(
        const char* name,
        const SensorReading& reading,
        const char* unit
    ) {

        Serial.printf("%-24s ", name);

        if (reading.isValid()) {

            Serial.printf(
                "%10.2f %s\n",
                reading.value,
                unit
            );

        } else {

            Serial.printf(
                "-- [%s]\n",
                sensorStatusName(reading.status)
            );
        }
    }

    // ========================================
    // SERIAL HELP
    // ========================================

    void printHelp() {

        Serial.println();
        Serial.println("================================");
        Serial.println(" DRIVESENSE SERIAL CONTROLS");
        Serial.println("================================");

        Serial.println("c : Connect to OBD emulator");
        Serial.println("d : Disconnect emulator");
        Serial.println("e : Select emulator mode");
        Serial.println("s : Select internal simulation");

        Serial.println("p : Print all telemetry");
        Serial.println("t : Communication statistics");
        Serial.println("l : List supported PIDs");

        Serial.println("r : Toggle telemetry recording");
        Serial.println("q : Stop telemetry recording");
        Serial.println("a : Toggle automatic output");
        Serial.println("x : Reset communication stats");

        Serial.println("f : Show active diagnostic faults");
        Serial.println("g : Diagnostic statistics");
        Serial.println("v : Toggle OLED diagnostic alerts");

        Serial.println("j : Diagnostic event storage stats");
        Serial.println("k : Inspect oldest queued event");
        Serial.println("u : Retry diagnostic event storage");

        Serial.println("h : Show help");
        Serial.println("================================");
        Serial.println();
    }

    // ========================================
    // TELEMETRY SERIAL INTERFACE
    // ========================================

    void printTelemetry() {

        const Telemetry& t = currentTelemetry();

        Serial.println();
        Serial.println("========== TELEMETRY ==========");

        Serial.printf("Source: %s\n", modeName());

        Serial.printf(
            "Engine state: %s\n",
            engineStateName(t.engineState)
        );

        Serial.printf(
            "OBD state: %s\n",
            OBDManager::getStateName()
        );

        printCounter("Sequence", t.sequenceNumber);

        Serial.println();
        Serial.println("--- ENGINE ---");

        printReading("Speed", t.speedMph, "mph");
        printReading("RPM", t.engineRpm, "rpm");
        printReading("Engine load", t.engineLoadPct, "%");

        printReading(
            "Throttle",
            t.throttlePositionPct,
            "%"
        );

        printReading(
            "Timing advance",
            t.timingAdvanceDeg,
            "deg"
        );

        printReading(
            "Engine runtime",
            t.engineRuntimeSec,
            "s"
        );

        Serial.println();
        Serial.println("--- TEMPERATURE ---");

        printReading("Coolant", t.coolantTempF, "F");
        printReading("Intake air", t.intakeAirTempF, "F");
        printReading("Ambient", t.ambientTempF, "F");
        printReading("Catalyst", t.catalystTempF, "F");

        Serial.println();
        Serial.println("--- ELECTRICAL ---");

        printReading(
            "Adapter voltage",
            t.adapterVoltage,
            "V"
        );

        printReading(
            "ECU voltage",
            t.controlModuleVoltage,
            "V"
        );

        Serial.println();
        Serial.println("--- AIR INTAKE ---");

        printReading(
            "Manifold pressure",
            t.manifoldPressureKpa,
            "kPa"
        );

        printReading(
            "Mass airflow",
            t.massAirflowGps,
            "g/s"
        );

        Serial.println();
        Serial.println("--- FUEL SYSTEM ---");

        printReading(
            "Fuel level",
            t.fuelLevelPct,
            "%"
        );

        printReading(
            "Short-term fuel trim",
            t.shortTermFuelTrimPct,
            "%"
        );

        printReading(
            "Long-term fuel trim",
            t.longTermFuelTrimPct,
            "%"
        );

        printReading(
            "Fuel rail gauge",
            t.fuelRailGaugePressureKpa,
            "kPa"
        );

        printReading(
            "Fuel rail absolute",
            t.fuelRailAbsolutePressureKpa,
            "kPa"
        );

        printReading(
            "Commanded fuel pressure",
            t.commandedFuelPressureKpa,
            "kPa"
        );

        printReading("Fuel rate", t.fuelRateLph, "L/h");

        printReading(
            "Fuel system status",
            t.fuelSystemStatus,
            "raw"
        );

        Serial.println();
        Serial.println("--- TORQUE ---");

        printReading(
            "Reference torque",
            t.referenceTorqueNm,
            "Nm"
        );

        printReading(
            "Actual torque",
            t.actualTorquePct,
            "%"
        );

        printReading(
            "Requested torque",
            t.requestedTorquePct,
            "%"
        );

        Serial.println();
        Serial.println("--- EMISSIONS ---");

        printReading(
            "Commanded EGR",
            t.commandedEgrPct,
            "%"
        );

        printReading(
            "EGR error",
            t.egrErrorPct,
            "%"
        );

        Serial.println();
        Serial.println("--- DIAGNOSTICS ---");

        printReading("MIL", t.malfunctionIndicator, "");

        printReading(
            "Trouble code count",
            t.troubleCodeCount,
            ""
        );

        if (t.readinessValid) {

            Serial.printf(
                "Readiness: 0x%08lX\n",
                static_cast<unsigned long>(
                    t.readinessBits
                )
            );

        } else {

            Serial.println("Readiness: UNKNOWN");
        }

        Serial.println();
        Serial.println("--- VEHICLE HISTORY ---");

        printReading("Odometer", t.odometerKm, "km");

        printReading(
            "Distance since clear",
            t.distanceSinceClearKm,
            "km"
        );

        printReading(
            "Warmup cycles",
            t.warmupCyclesSinceClear,
            ""
        );

        printReading(
            "Distance with MIL",
            t.distanceWithMilKm,
            "km"
        );

        Serial.println("===============================");
    }

    // ========================================
    // COMMUNICATION AND STORAGE STATISTICS
    // ========================================

    void printStatistics() {

        const OBDManager::Statistics& stats =
            OBDManager::getStatistics();

        const Storage::Statistics& sdStats =
            Storage::getStatistics();

        Serial.println();
        Serial.println("======= COMMUNICATION STATS =======");

        printCounter("Commands sent", stats.commandsSent);
        printCounter("Responses received", stats.responsesReceived);
        printCounter("Successful decodes", stats.successfulDecodes);
        printCounter("Failed decodes", stats.failedDecodes);
        printCounter("NO DATA responses", stats.noDataResponses);
        printCounter("Unsupported PIDs", stats.unsupportedPIDs);
        printCounter("Timeouts", stats.timeouts);
        printCounter("Connection attempts", stats.connectionAttempts);
        printCounter("Successful connections", stats.successfulConnections);
        printCounter("Disconnections", stats.disconnections);
        printCounter("Scheduler rotations", stats.completedPollCycles);

        Serial.printf(
            "Average response: %.2f ms\n",
            stats.averageResponseTimeMs
        );

        printCounter(
            "Supported sensor PIDs",
            OBDManager::getSupportedPIDCount()
        );

        Serial.printf(
            "Last OBD error: %s\n",
            OBDManager::getLastError()
        );

        Serial.println();
        Serial.println("======= SYSTEM STATS =======");

        printCounter("Free heap (bytes)", ESP.getFreeHeap());

        printCounter(
            "Minimum free heap (bytes)",
            ESP.getMinFreeHeap()
        );

        printCounter("Telemetry snapshots", packetCount);

        Serial.println();
        Serial.println("======= STORAGE STATS =======");

        Serial.printf(
            "Storage state: %s\n",
            Storage::getStateName()
        );

        printCounter(
            "CSV schema version",
            Storage::CSV_SCHEMA_VERSION
        );

        printCounter(
            "Session ID",
            Storage::getSessionID()
        );

        Serial.printf(
            "Session file: %s\n",
            Storage::getFilename()
        );

        printCounter(
            "SD records",
            Storage::getRecordCount()
        );

        printCounter("Total records written", sdStats.recordsWritten);
        printCounter("Total bytes written", sdStats.bytesWritten);
        printCounter("Failed writes", sdStats.failedWrites);
        printCounter("Flush operations", sdStats.flushCount);
        printCounter("Sessions started", sdStats.sessionsStarted);
        printCounter("Sessions completed", sdStats.sessionsCompleted);

        Serial.printf(
            "Card capacity: %.2f GB\n",
            Storage::getCardCapacity() / 1000000000.0
        );

        Serial.printf(
            "Used space (last check): %.2f MB\n",
            Storage::getUsedSpace() / 1000000.0
        );

        Serial.printf(
            "Free space (last check): %.2f GB\n",
            Storage::getFreeSpace() / 1000000000.0
        );

        Serial.printf(
            "Last storage error: %s\n",
            Storage::getLastError()
        );

        Serial.printf(
            "Diagnostic event storage: %s\n",
            Storage::isEventLogReady()
                ? "READY"
                : "UNAVAILABLE"
        );

        Serial.println("===================================");
    }

    void printSupportedPIDs() {

        Serial.println();
        Serial.println("===== SUPPORTED SENSOR PIDS =====");

        if (!OBDManager::isReady()) {

            Serial.println("PID discovery not completed.");

            return;
        }

        for (uint16_t pid = 1; pid < 256; pid++) {

            if (pid % 0x20 == 0) {
                continue;
            }

            if (OBDManager::isPIDSupported(
                    static_cast<uint8_t>(pid)
                )) {

                Serial.printf(
                    "PID 0x%02X\n",
                    static_cast<unsigned int>(pid)
                );
            }
        }

        printCounter(
            "Total",
            OBDManager::getSupportedPIDCount()
        );

        Serial.println("===============================");
    }

    // ========================================
    // DIAGNOSTIC SERIAL INTERFACE
    // ========================================

    void printDiagnosticFaults() {

        Serial.println();
        Serial.println("======= ACTIVE DIAGNOSTICS =======");

        if (!diagnosticsReady) {

            Serial.println("Diagnostic engine unavailable.");

            return;
        }

        Serial.printf("Source: %s\n", modeName());

        Serial.println("BENCH TEST - SYNTHETIC DATA");

        printCounter(
            "Active faults",
            Diagnostics::getActiveFaultCount()
        );

        Serial.printf(
            "Highest severity: %s\n",
            Diagnostics::severityName(
                Diagnostics::getHighestSeverity()
            )
        );

        if (!Diagnostics::hasActiveFaults()) {

            Serial.println("No active faults detected.");
            Serial.println("This does not confirm vehicle health.");
        }

        for (
            uint8_t i = 1;
            i < static_cast<uint8_t>(
                Diagnostics::FaultCode::Count
            );
            i++
        ) {

            Diagnostics::FaultCode code =
                static_cast<Diagnostics::FaultCode>(i);

            if (!Diagnostics::isFaultActive(code)) {
                continue;
            }

            const Diagnostics::DiagnosticEvent* event =
                Diagnostics::getFault(code);

            if (event == nullptr) {
                continue;
            }

            Serial.println();
            Serial.println("--------------------------------");

            Serial.printf(
                "Code: %s\n",
                Diagnostics::faultCodeName(event->code)
            );

            Serial.printf("Title: %s\n", event->title);

            Serial.printf(
                "Severity: %s\n",
                Diagnostics::severityName(event->severity)
            );

            Serial.printf(
                "State: %s\n",
                Diagnostics::faultStateName(event->state)
            );

            Serial.printf(
                "Description: %s\n",
                event->description
            );

            Serial.printf(
                "Recommendation: %s\n",
                event->recommendation
            );

            if (isfinite(event->measuredValue)) {

                Serial.printf(
                    "Last abnormal value: %.2f\n",
                    event->measuredValue
                );
            }

            if (isfinite(event->thresholdValue)) {

                Serial.printf(
                    "Evaluated threshold: %.2f\n",
                    event->thresholdValue
                );
            }

            printCounter("First detected (ms)", event->firstDetectedMs);
            printCounter("Activated (ms)", event->activatedMs);
            printCounter("Last abnormal evaluation (ms)", event->lastDetectedMs);
            printCounter("Occurrences", event->occurrenceCount);
        }

        Serial.println("==================================");
    }

    void printDiagnosticStatistics() {

        Serial.println();
        Serial.println("======= DIAGNOSTIC STATS =======");

        if (!diagnosticsReady) {

            Serial.println("Diagnostic engine unavailable.");

            return;
        }

        const Diagnostics::Statistics& stats =
            Diagnostics::getStatistics();

        const Diagnostics::DiagnosticConfig& config =
            Diagnostics::getConfig();

        printCounter("Evaluations", stats.evaluations);
        printCounter("Faults detected", stats.faultsDetected);
        printCounter("Faults resolved", stats.faultsResolved);
        printCounter("Advisory events", stats.advisoryEvents);
        printCounter("Warning events", stats.warningEvents);
        printCounter("Critical events", stats.criticalEvents);

        printCounter(
            "Active faults",
            Diagnostics::getActiveFaultCount()
        );

        Serial.printf(
            "Highest severity: %s\n",
            Diagnostics::severityName(
                Diagnostics::getHighestSeverity()
            )
        );

        printCounter("Last evaluation (ms)", stats.lastEvaluationMs);

        printCounter(
            "Evaluation interval (ms)",
            config.evaluationIntervalMs
        );

        Serial.printf(
            "Automatic OLED alerts: %s\n",
            automaticAlerts ? "ENABLED" : "DISABLED"
        );

        Serial.println();
        Serial.println("--- EVENT QUEUE ---");

        printCounter("Events generated", stats.eventsGenerated);
        printCounter("Events queued", stats.eventsQueued);
        printCounter("Events consumed", stats.eventsConsumed);
        printCounter("Events dropped", stats.eventsDropped);
        printCounter("Events discarded", stats.eventsDiscarded);
        printCounter("Peak queue depth", stats.peakQueueDepth);
        printCounter("Last event uptime (ms)", stats.lastEventMs);

        Serial.printf(
            "Pending events: %u / %u\n",
            static_cast<unsigned int>(
                Diagnostics::getPendingEventCount()
            ),
            static_cast<unsigned int>(
                Diagnostics::getEventQueueCapacity()
            )
        );

        Serial.println("================================");
    }

    // ========================================
    // DIAGNOSTIC EVENT STORAGE STATISTICS
    // ========================================

    void printEventStorageStatistics() {

        const Storage::Statistics& stats =
            Storage::getStatistics();

        Serial.println();
        Serial.println("======= EVENT STORAGE STATS =======");

        Serial.printf(
            "Event log state: %s\n",
            Storage::isEventLogReady()
                ? "READY"
                : "UNAVAILABLE"
        );

        printCounter(
            "Event CSV schema",
            Storage::EVENT_CSV_SCHEMA_VERSION
        );

        printCounter(
            "Event log ID",
            Storage::getEventLogID()
        );

        Serial.printf(
            "Event filename: %s\n",
            Storage::getEventFilename()
        );

        printCounter(
            "Current file records",
            Storage::getEventRecordCount()
        );

        printCounter("Total events written", stats.eventsWritten);
        printCounter("Event bytes written", stats.eventBytesWritten);
        printCounter("Storage write failures", stats.eventWriteFailures);
        printCounter("Event flush operations", stats.eventFlushCount);
        printCounter("Event files created", stats.eventFilesCreated);
        printCounter("Last event write (ms)", stats.lastEventWriteMs);
        printCounter("Last event flush (ms)", stats.lastEventFlushMs);
        printCounter("Last written event ID", stats.lastWrittenEventID);

        Serial.println();
        Serial.println("--- APPLICATION WRITER ---");

        printCounter("Open attempts", eventOpenAttempts);
        printCounter("Write attempts", eventWriteAttempts);
        printCounter("Successful writes", eventWriteSuccesses);
        printCounter("Failed writes", eventWriteFailures);

        printCounter(
            "Last write duration (ms)",
            lastEventWriteDurationMs
        );

        printCounter(
            "Maximum write duration (ms)",
            maximumEventWriteDurationMs
        );

        printCounter(
            "Pending events",
            Diagnostics::getPendingEventCount()
        );

        printCounter(
            "Dropped events",
            Diagnostics::getStatistics().eventsDropped
        );

        Serial.printf(
            "Last event storage error: %s\n",
            Storage::getEventLastError()
        );

        Serial.println("===================================");
    }

    void printOldestQueuedEvent() {

        Diagnostics::EventRecord event;

        Serial.println();
        Serial.println("======= OLDEST QUEUED EVENT =======");

        // Peek only. Never remove an event
        // through this inspection command.

        if (!Diagnostics::peekEvent(event)) {

            Serial.println("Event queue is empty.");

            return;
        }

        printCounter("Event ID", event.eventID);
        printCounter("Event uptime (ms)", event.timestampMs);

        printCounter(
            "Associated session ID",
            event.associatedSessionID
        );

        const char* source = "UNKNOWN";

        if (event.fault.source == DataSource::Emulator) {
            source = "EMULATOR";
        }

        if (event.fault.source == DataSource::Simulation) {
            source = "SIMULATION";
        }

        Serial.printf("Source: %s\n", source);

        Serial.printf(
            "Transition: %s\n",
            Diagnostics::eventTypeName(event.type)
        );

        Serial.printf(
            "Fault: %s\n",
            Diagnostics::faultCodeName(event.fault.code)
        );

        Serial.printf(
            "Severity: %s\n",
            Diagnostics::severityName(event.fault.severity)
        );

        Serial.printf(
            "Previous severity: %s\n",
            Diagnostics::severityName(event.previousSeverity)
        );

        Serial.printf(
            "Previous state: %s\n",
            Diagnostics::faultStateName(event.previousState)
        );

        Serial.printf(
            "Current state: %s\n",
            Diagnostics::faultStateName(event.fault.state)
        );

        printCounter(
            "Active duration (ms)",
            event.activeDurationMs
        );

        if (isfinite(event.fault.measuredValue)) {

            Serial.printf(
                "Last abnormal value: %.4f\n",
                event.fault.measuredValue
            );
        }

        if (
            event.transitionValueValid &&
            isfinite(event.transitionValue)
        ) {

            Serial.printf(
                "Transition value: %.4f\n",
                event.transitionValue
            );

        } else {

            Serial.println("Transition value: UNAVAILABLE");
        }

        Serial.println("Event retained in queue.");
        Serial.println("===================================");
    }

    // ========================================
    // DIAGNOSTIC EVENT STORAGE MANAGEMENT
    // ========================================

    bool openDiagnosticEventLog() {

        if (Storage::isEventLogReady()) {
            return true;
        }

        lastEventOpenAttemptMs = millis();

        eventOpenAttempts++;

        if (!Storage::beginEventLog()) {

            Serial.printf(
                "[EVENT SD] Open failed: %s\n",
                Storage::getEventLastError()
            );

            return false;
        }

        Serial.printf(
            "[EVENT SD] Ready: %s\n",
            Storage::getEventFilename()
        );

        return true;
    }

    void retryDiagnosticEventStorage() {

        if (Storage::isEventLogReady()) {

            Serial.println("[EVENT SD] Already ready");

            return;
        }

        // If the SD card was unavailable at startup,
        // allow an explicit manual remount attempt.
        //
        // Never remount while telemetry is recording.

        if (!storageReady && !Storage::isRecording()) {

            storageReady = Storage::begin();

            if (!storageReady) {

                Serial.printf(
                    "[SD] Remount failed: %s\n",
                    Storage::getLastError()
                );

                return;
            }
        }

        openDiagnosticEventLog();
    }

    void updateDiagnosticEventStorage() {

        if (!diagnosticsReady) {
            return;
        }

        if (!Diagnostics::hasQueuedEvents()) {
            return;
        }

        uint32_t now = millis();

        // Reopen an unavailable event file at a
        // controlled interval.
        //
        // This does not remount the physical card
        // or interrupt an active telemetry session.

        if (!Storage::isEventLogReady()) {

            if (!storageReady) {
                return;
            }

            if (
                now - lastEventOpenAttemptMs <
                EVENT_RETRY_INTERVAL_MS
            ) {
                return;
            }

            if (!openDiagnosticEventLog()) {
                return;
            }
        }

        now = millis();

        if (
            now - lastEventWriteAttemptMs <
            EVENT_WRITE_INTERVAL_MS
        ) {
            return;
        }

        lastEventWriteAttemptMs = now;

        Diagnostics::EventRecord event;

        // Step 1: Read the oldest record without
        // modifying the queue.

        if (!Diagnostics::peekEvent(event)) {
            return;
        }

        eventWriteAttempts++;

        uint32_t writeStartMs = millis();

        // Step 2: Write the historical event using
        // the session ID captured at generation.
        //
        // Do not substitute Storage::getSessionID().

        bool success = Storage::logDiagnosticEvent(
            event,
            event.associatedSessionID
        );

        lastEventWriteDurationMs =
            millis() - writeStartMs;

        if (
            lastEventWriteDurationMs >
            maximumEventWriteDurationMs
        ) {

            maximumEventWriteDurationMs =
                lastEventWriteDurationMs;
        }

        if (!success) {

            eventWriteFailures++;

            lastEventOpenAttemptMs = millis();

            Serial.printf(
                "[EVENT SD] Event %lu retained: %s\n",
                static_cast<unsigned long>(event.eventID),
                Storage::getEventLastError()
            );

            // Close the failed log before retrying.
            // The queued event remains untouched.

            Storage::endEventLog();

            return;
        }

        // Step 3: Remove the record only after
        // the storage layer reports success.
        //
        // The diagnostic engine and writer both
        // run in the main application loop.

        Diagnostics::EventRecord consumed;

        if (!Diagnostics::popEvent(consumed)) {

            Serial.println(
                "[EVENT SD ERROR] Queue consumption failed"
            );

            return;
        }

        if (consumed.eventID != event.eventID) {

            Serial.println(
                "[EVENT SD ERROR] Queue identity mismatch"
            );

            return;
        }

        eventWriteSuccesses++;

        // At most one event is written per call.
        // Remaining records are handled later.
    }

    // ========================================
    // DIAGNOSTIC CONTEXT
    // ========================================

    void resetDiagnosticContext() {

        if (diagnosticsReady) {

            Diagnostics::reset();

            Diagnostics::setSessionContext(
                0,
                DataSource::Unknown
            );
        }

        emulatorSessionEstablished = false;

        displayedFault =
            Diagnostics::FaultCode::None;

        displayedSeverity =
            Diagnostics::Severity::Normal;

        alertStartMs = millis();

        // Previously queued historical events
        // are intentionally preserved.
    }

    void synchronizeDiagnosticSession() {

        if (!diagnosticsReady) {
            return;
        }

        DataSource source = currentSource();

        if (
            Storage::isRecording() &&
            Storage::getSessionSource() == source
        ) {

            Diagnostics::setSessionContext(
                Storage::getSessionID(),
                source
            );

        } else {

            Diagnostics::setSessionContext(
                0,
                DataSource::Unknown
            );
        }
    }

    // ========================================
    // TELEMETRY RECORDING
    // ========================================

    void startRecording() {

        if (!Storage::isReady()) {

            Serial.println("[SD] Storage unavailable");

            return;
        }

        if (Storage::isRecording()) {
            return;
        }

        if (Storage::startSession(currentSource())) {

            sessionStartMs = millis();

            Serial.printf(
                "[SD] Recording: %s\n",
                Storage::getFilename()
            );

            printCounter(
                "[SD] Schema version",
                Storage::CSV_SCHEMA_VERSION
            );

            printCounter(
                "[SD] Session ID",
                Storage::getSessionID()
            );

        } else {

            recordingEnabled = false;

            Serial.printf(
                "[SD] Could not start recording: %s\n",
                Storage::getLastError()
            );
        }
    }

    void stopRecording() {

        if (Storage::isRecording()) {

            Storage::endSession();

            if (
                Storage::getState() ==
                Storage::StorageState::Error
            ) {

                Serial.printf(
                    "[SD] Session close error: %s\n",
                    Storage::getLastError()
                );

                recordingEnabled = false;

            } else {

                Serial.println("[SD] Recording stopped");
            }
        }

        // Stop associating new diagnostic events
        // with the completed telemetry session.

        if (diagnosticsReady) {

            Diagnostics::setSessionContext(
                0,
                DataSource::Unknown
            );
        }

        // Diagnostic event logging remains active.
    }

    // ========================================
    // OPERATING MODE MANAGEMENT
    // ========================================

    void selectMode(OperatingMode mode) {

        if (operatingMode == mode) {
            return;
        }

        stopRecording();

        if (obdReady) {

            OBDManager::disconnect();
        }

        operatingMode = mode;

        resetDiagnosticContext();

        simulatedTelemetry = Telemetry{};

        sessionStartMs = millis();
        simulationStartMs = millis();
        lastTelemetryMs = millis();

        packetCount = 0;

        if (mode == OperatingMode::Simulation) {

            simulatedTelemetry.source =
                DataSource::Simulation;
        }

        Serial.printf("[MODE] %s\n", modeName());

        if (
            mode == OperatingMode::Simulation &&
            recordingEnabled &&
            Storage::isReady()
        ) {

            startRecording();
        }
    }

    void connectEmulator() {

        selectMode(OperatingMode::Emulator);

        if (!obdReady) {

            Serial.println("[OBD] Manager unavailable");

            return;
        }

        if (OBDManager::isConnected()) {

            Serial.println("[OBD] Already connected");

            return;
        }

        Serial.println("[OBD] Searching for emulator...");

        if (displayReady) {

            Display::drawAlert(
                "BENCH TEST",
                "Searching BLE",
                "Please wait"
            );
        }

        if (OBDManager::connect()) {

            Serial.println(
                "[OBD] Connected. Initializing..."
            );

        } else {

            Serial.printf(
                "[OBD] Connection failed: %s\n",
                OBDManager::getLastError()
            );
        }
    }

    // ========================================
    // INTERNAL SIMULATION
    // ========================================

    void updateSimulation(uint32_t now) {

        float elapsed =
            (now - simulationStartMs) / 1000.0f;

        float speed =
            35.0f + 30.0f * sinf(elapsed / 15.0f);

        float rpm =
            800.0f + speed * 22.0f;

        float coolant =
            75.0f +
            120.0f *
            (1.0f - expf(-elapsed / 120.0f));

        float voltage =
            14.2f + 0.1f * sinf(elapsed / 5.0f);

        float load =
            20.0f + speed * 0.6f;

        simulatedTelemetry.source =
            DataSource::Simulation;

        simulatedTelemetry.timestampMs = now;

        simulatedTelemetry.sequenceNumber++;

        simulatedTelemetry.speedMph.update(speed, now);
        simulatedTelemetry.engineRpm.update(rpm, now);

        simulatedTelemetry.coolantTempF.update(
            coolant,
            now
        );

        simulatedTelemetry.adapterVoltage.update(
            voltage,
            now
        );

        simulatedTelemetry.engineLoadPct.update(
            load,
            now
        );

        simulatedTelemetry.engineState =
            coolant < 160.0f
                ? EngineState::WarmingUp
                : EngineState::Running;
    }

    // ========================================
    // COMPACT TELEMETRY OUTPUT
    // ========================================

    void printCompactTelemetry(
        const Telemetry& t
    ) {

        Serial.printf(
            "[%s #%lu] ",
            modeName(),
            static_cast<unsigned long>(packetCount)
        );

        if (t.speedMph.isValid()) {

            Serial.printf(
                "%.1f mph | ",
                t.speedMph.value
            );

        } else {

            Serial.print("-- mph | ");
        }

        if (t.engineRpm.isValid()) {

            Serial.printf(
                "%.0f RPM | ",
                t.engineRpm.value
            );

        } else {

            Serial.print("-- RPM | ");
        }

        if (t.coolantTempF.isValid()) {

            Serial.printf(
                "%.1f F | ",
                t.coolantTempF.value
            );

        } else {

            Serial.print("-- F | ");
        }

        if (t.adapterVoltage.isValid()) {

            Serial.printf(
                "%.2f V | ",
                t.adapterVoltage.value
            );

        } else {

            Serial.print("-- V | ");
        }

        Serial.printf(
            "%s | SD:%s",
            engineStateName(t.engineState),
            Storage::isRecording()
                ? "REC"
                : Storage::getStateName()
        );

        if (diagnosticsReady) {

            Serial.printf(
                " | DIAG:%s (%u)",
                Diagnostics::severityName(
                    Diagnostics::getHighestSeverity()
                ),
                static_cast<unsigned int>(
                    Diagnostics::getActiveFaultCount()
                )
            );

            Serial.printf(
                " | EVT:%s Q:%u",
                Storage::isEventLogReady()
                    ? "OK"
                    : "OFF",
                static_cast<unsigned int>(
                    Diagnostics::getPendingEventCount()
                )
            );

        } else {

            Serial.print(" | DIAG:OFF");
        }

        Serial.println();
    }

    void updateRecording(uint32_t now) {

        if (
            operatingMode == OperatingMode::Emulator &&
            (
                !OBDManager::isReady() ||
                !OBDManager::isConnected()
            )
        ) {

            stopRecording();

            return;
        }

        if (
            Storage::getState() ==
                Storage::StorageState::Error &&
            recordingEnabled
        ) {

            recordingEnabled = false;

            Serial.printf(
                "[SD] Recording disabled: %s\n",
                Storage::getLastError()
            );
        }

        if (
            recordingEnabled &&
            Storage::isReady() &&
            !Storage::isRecording()
        ) {

            startRecording();
        }

        now = millis();

        if (
            now - lastTelemetryMs <
            Config::TELEMETRY_INTERVAL_MS
        ) {

            return;
        }

        lastTelemetryMs = now;

        if (operatingMode == OperatingMode::Simulation) {

            updateSimulation(now);
        }

        const Telemetry& t = currentTelemetry();

        packetCount++;

        if (Storage::isRecording()) {

            bool success = Storage::logTelemetry(
                millis() - sessionStartMs,
                t
            );

            if (!success) {

                Serial.printf(
                    "[SD] Recording failed: %s\n",
                    Storage::getLastError()
                );

                recordingEnabled = false;

                stopRecording();
            }
        }

        if (automaticOutput) {

            printCompactTelemetry(t);
        }

        if (operatingMode == OperatingMode::Emulator) {

            OBDManager::acknowledgeTelemetry();
        }
    }

    // ========================================
    // DIAGNOSTIC EVALUATION
    // ========================================

    void updateDiagnostics() {

        if (!diagnosticsReady) {
            return;
        }

        // Capture the recording context before
        // evaluating any diagnostic rules.

        synchronizeDiagnosticSession();

        if (operatingMode == OperatingMode::Simulation) {

            Diagnostics::update(
                simulatedTelemetry,
                true
            );

        } else {

            if (!obdReady) {
                return;
            }

            bool communicationReady =
                OBDManager::isReady() &&
                OBDManager::isConnected();

            if (communicationReady) {

                const Telemetry& t =
                    OBDManager::getTelemetry();

                if (t.source != DataSource::Emulator) {

                    return;
                }

                emulatorSessionEstablished = true;

                Diagnostics::update(t, true);

            } else if (emulatorSessionEstablished) {

                Telemetry disconnectedTelemetry;

                disconnectedTelemetry.source =
                    DataSource::Emulator;

                Diagnostics::update(
                    disconnectedTelemetry,
                    false
                );
            }
        }

        if (Diagnostics::hasNewEvent()) {

            Serial.printf(
                "[DIAG] Active: %u | Severity: %s | Queue: %u\n",
                static_cast<unsigned int>(
                    Diagnostics::getActiveFaultCount()
                ),
                Diagnostics::severityName(
                    Diagnostics::getHighestSeverity()
                ),
                static_cast<unsigned int>(
                    Diagnostics::getPendingEventCount()
                )
            );

            // This acknowledges the notification,
            // not the historical queue records.

            Diagnostics::acknowledgeEvents();
        }
    }

    // ========================================
    // OLED DIAGNOSTIC ALERTS
    // ========================================

    const char* shortFaultTitle(
        Diagnostics::FaultCode code
    ) {

        using Diagnostics::FaultCode;

        switch (code) {

            case FaultCode::EngineOverheating:
                return "HIGH COOLANT TEMP";

            case FaultCode::AbnormalWarmup:
                return "SLOW WARMUP";

            case FaultCode::LowChargingVoltage:
                return "LOW CHARGING VOLT";

            case FaultCode::HighChargingVoltage:
                return "HIGH CHARGING VOLT";

            case FaultCode::ExcessiveRPM:
                return "HIGH ENGINE RPM";

            case FaultCode::SustainedHighLoad:
                return "HIGH ENGINE LOAD";

            case FaultCode::LeanFuelMixture:
                return "POSITIVE FUEL TRIM";

            case FaultCode::RichFuelMixture:
                return "NEGATIVE FUEL TRIM";

            case FaultCode::FuelPressureAnomaly:
                return "FUEL PRESSURE";

            case FaultCode::SensorUnavailable:
                return "SENSOR DATA MISSING";

            case FaultCode::StaleTelemetry:
                return "STALE TELEMETRY";

            case FaultCode::CommunicationFailure:
                return "COMMUNICATION LOST";

            case FaultCode::CheckEngineLight:
                return "CHECK ENGINE LIGHT";

            default:
                return "DIAGNOSTIC ALERT";
        }
    }

    const char* shortFaultAction(
        Diagnostics::FaultCode code
    ) {

        using Diagnostics::FaultCode;

        switch (code) {

            case FaultCode::EngineOverheating:
                return "Check cooling";

            case FaultCode::AbnormalWarmup:
                return "Review warmup";

            case FaultCode::LowChargingVoltage:
            case FaultCode::HighChargingVoltage:
                return "Check charging";

            case FaultCode::ExcessiveRPM:
                return "Review RPM";

            case FaultCode::SustainedHighLoad:
                return "Review load";

            case FaultCode::LeanFuelMixture:
            case FaultCode::RichFuelMixture:
                return "Check fuel and air";

            case FaultCode::FuelPressureAnomaly:
                return "Review fuel pressure";

            case FaultCode::SensorUnavailable:
                return "Check sensor data";

            case FaultCode::StaleTelemetry:
            case FaultCode::CommunicationFailure:
                return "Check connection";

            case FaultCode::CheckEngineLight:
                return "Inspect ECU codes";

            default:
                return "Press f for details";
        }
    }

    bool drawDiagnosticAlert(uint32_t now) {

        if (!diagnosticsReady) {
            return false;
        }

        const Diagnostics::DiagnosticEvent* event =
            Diagnostics::getHighestPriorityFault();

        if (event == nullptr) {

            displayedFault =
                Diagnostics::FaultCode::None;

            displayedSeverity =
                Diagnostics::Severity::Normal;

            return false;
        }

        bool critical =
            event->severity ==
                Diagnostics::Severity::Critical;

        // Critical alerts cannot be disabled.

        if (!automaticAlerts && !critical) {
            return false;
        }

        if (
            event->code != displayedFault ||
            event->severity != displayedSeverity
        ) {

            displayedFault = event->code;
            displayedSeverity = event->severity;

            alertStartMs = now;
        }

        uint32_t elapsed =
            now - alertStartMs;

        bool showAlert =
            critical ||
            (
                elapsed % ALERT_CYCLE_MS <
                ALERT_VISIBLE_MS
            );

        if (!showAlert) {
            return false;
        }

        char header[22];

        snprintf(
            header,
            sizeof(header),
            "%s %s",
            operatingMode == OperatingMode::Simulation
                ? "SIM"
                : "EMU",
            Diagnostics::severityName(event->severity)
        );

        const char* action =
            event->state ==
                Diagnostics::FaultState::Recovering
                ? "Recovery monitoring"
                : shortFaultAction(event->code);

        if (
            operatingMode == OperatingMode::Emulator &&
            (
                !OBDManager::isReady() ||
                !OBDManager::isConnected()
            ) &&
            event->code !=
                Diagnostics::FaultCode::CommunicationFailure
        ) {

            action = "Data unavailable";
        }

        Display::drawAlert(
            header,
            shortFaultTitle(event->code),
            action
        );

        return true;
    }

    // ========================================
    // LIVE OLED DISPLAY
    // ========================================

    void updateDisplay(uint32_t now) {

        if (
            !displayReady ||
            now - lastDisplayMs <
                DISPLAY_INTERVAL_MS
        ) {

            return;
        }

        lastDisplayMs = now;

        if (drawDiagnosticAlert(now)) {
            return;
        }

        if (operatingMode == OperatingMode::Simulation) {

            Display::drawTelemetry(
                simulatedTelemetry,
                Storage::isRecording(),
                false
            );

            return;
        }

        if (!obdReady) {

            Display::drawAlert(
                "BENCH TEST",
                "OBD unavailable",
                "Use s for SIM"
            );

            return;
        }

        if (
            !OBDManager::isReady() ||
            !OBDManager::isConnected()
        ) {

            const char* action =
                OBDManager::isConnected()
                    ? "Please wait"
                    : "Press c to connect";

            Display::drawAlert(
                "BENCH TEST",
                OBDManager::getStateName(),
                action
            );

            return;
        }

        const Telemetry& t =
            OBDManager::getTelemetry();

        if (t.source != DataSource::Emulator) {

            Display::drawAlert(
                "BENCH TEST",
                "Invalid source",
                "Check OBD manager"
            );

            return;
        }

        Display::drawTelemetry(
            t,
            Storage::isRecording(),
            OBDManager::isConnected()
        );
    }

    // ========================================
    // SERIAL COMMAND HANDLER
    // ========================================

    void handleSerialCommand(char command) {

        switch (command) {

            case 'c':

                connectEmulator();

                break;

            case 'd':

                if (obdReady) {

                    OBDManager::disconnect();
                }

                if (
                    operatingMode ==
                    OperatingMode::Emulator
                ) {

                    stopRecording();

                    resetDiagnosticContext();
                }

                Serial.println("[OBD] Disconnected");

                break;

            case 'e':

                selectMode(OperatingMode::Emulator);

                break;

            case 's':

                selectMode(OperatingMode::Simulation);

                break;

            case 'p':

                printTelemetry();

                break;

            case 't':

                printStatistics();

                break;

            case 'l':

                printSupportedPIDs();

                break;

            case 'r':

                if (recordingEnabled) {

                    recordingEnabled = false;

                    stopRecording();

                } else if (Storage::isReady()) {

                    recordingEnabled = true;

                } else {

                    Serial.printf(
                        "[SD] Cannot enable recording: %s\n",
                        Storage::getStateName()
                    );
                }

                Serial.printf(
                    "[SD] Recording %s\n",
                    recordingEnabled
                        ? "ENABLED"
                        : "DISABLED"
                );

                break;

            case 'q':

                recordingEnabled = false;

                stopRecording();

                Serial.println(
                    "[EVENT SD] Diagnostic logging remains enabled"
                );

                break;

            case 'a':

                automaticOutput = !automaticOutput;

                Serial.printf(
                    "[SERIAL] Automatic output %s\n",
                    automaticOutput
                        ? "ENABLED"
                        : "DISABLED"
                );

                break;

            case 'x':

                OBDManager::resetStatistics();

                Serial.println("[OBD] Statistics reset");

                break;

            case 'f':

                printDiagnosticFaults();

                break;

            case 'g':

                printDiagnosticStatistics();

                break;

            case 'j':

                printEventStorageStatistics();

                break;

            case 'k':

                printOldestQueuedEvent();

                break;

            case 'u':

                retryDiagnosticEventStorage();

                break;

            case 'v':

                automaticAlerts = !automaticAlerts;

                displayedFault =
                    Diagnostics::FaultCode::None;

                displayedSeverity =
                    Diagnostics::Severity::Normal;

                Serial.printf(
                    "[DIAG] Automatic OLED alerts %s\n",
                    automaticAlerts
                        ? "ENABLED"
                        : "DISABLED"
                );

                Serial.println(
                    "[DIAG] Critical alerts remain enabled"
                );

                break;

            case 'h':

                printHelp();

                break;

            case '\r':
            case '\n':
            case ' ':

                break;

            default:

                Serial.println(
                    "[ERROR] Unknown command. Press h."
                );

                break;
        }
    }
}

// ========================================
// SYSTEM INITIALIZATION
// ========================================

void setup() {

    Serial.begin(Config::SERIAL_BAUD);

    delay(1000);

    Serial.println();
    Serial.println("================================");
    Serial.println(" DRIVESENSE V1");

    Serial.printf(
        " Firmware: %s\n",
        Config::FIRMWARE_VERSION
    );

    Serial.printf(
        " CSV schema: %u\n",
        Storage::CSV_SCHEMA_VERSION
    );

    Serial.printf(
        " Event CSV schema: %u\n",
        Storage::EVENT_CSV_SCHEMA_VERSION
    );

    Serial.println(" BENCH TEST BUILD");
    Serial.println(" NO REAL VEHICLE CONNECTION");
    Serial.println("================================");

    // Initialize OLED display.

    displayReady = Display::begin();

    if (displayReady) {

        Serial.println("[OK] OLED initialized");

        uint32_t animationStart = millis();

        while (
            millis() - animationStart <
            Config::STARTUP_DURATION_MS
        ) {

            float progress =
                float(millis() - animationStart) /
                Config::STARTUP_DURATION_MS;

            Display::drawStartup(progress);

            delay(Config::FRAME_INTERVAL_MS);
        }

        Display::drawStartup(1.0f);

    } else {

        Serial.println("[WARN] OLED unavailable");
    }

    // Initialize physical SD storage.

    storageReady = Storage::begin();

    Serial.println(
        storageReady
            ? "[OK] SD storage initialized"
            : "[WARN] SD storage unavailable"
    );

    if (!storageReady) {

        recordingEnabled = false;
    }

    // Initialize BLE OBD manager.

    obdReady = OBDManager::begin();

    OBDManager::setAutoReconnect(false);

    Serial.println(
        obdReady
            ? "[OK] OBD manager initialized"
            : "[ERROR] OBD manager unavailable"
    );

    // Initialize diagnostic engine.

    diagnosticsReady = Diagnostics::begin();

    Serial.println(
        diagnosticsReady
            ? "[OK] Diagnostic engine initialized"
            : "[ERROR] Diagnostic engine unavailable"
    );

    // Initialize independent diagnostic event file.

    if (storageReady && diagnosticsReady) {

        bool eventReady =
            openDiagnosticEventLog();

        Serial.println(
            eventReady
                ? "[OK] Diagnostic event storage initialized"
                : "[WARN] Diagnostic events will queue in RAM"
        );

    } else {

        Serial.println(
            "[WARN] Diagnostic event storage unavailable"
        );
    }

    if (displayReady) {

        Display::drawSystemCheck(
            storageReady,
            obdReady,
            false
        );

        delay(2000);
    }

    sessionStartMs = millis();
    simulationStartMs = millis();
    lastTelemetryMs = millis();

    lastEventWriteAttemptMs = millis();

    printCounter(
        "[SYSTEM] Free heap (bytes)",
        ESP.getFreeHeap()
    );

    printCounter(
        "[SYSTEM] Diagnostic queue capacity",
        Diagnostics::getEventQueueCapacity()
    );

    Serial.println("[MODE] EMULATOR");

    Serial.println("[OBD] Press c to connect");

    printHelp();
}

// ========================================
// MAIN SYSTEM LOOP
// ========================================

void loop() {

    while (Serial.available() > 0) {

        handleSerialCommand(
            static_cast<char>(Serial.read())
        );
    }

    // 1. Service BLE communication.

    if (
        operatingMode == OperatingMode::Emulator &&
        obdReady
    ) {

        OBDManager::update();
    }

    // 2. Acquire and record telemetry.

    updateRecording(millis());

    // 3. Capture session context and evaluate
    //    diagnostic rules.

    updateDiagnostics();

    // 4. Prioritize live display updates.

    updateDisplay(millis());

    // 5. Persist at most one queued event.

    updateDiagnosticEventStorage();

    // 6. Perform periodic storage maintenance.

    Storage::update();

    delay(1);
}
