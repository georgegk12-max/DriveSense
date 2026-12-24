
#include <Arduino.h>
#include <math.h>

#include "diagnostics.h"
#include "telemetry.h"

namespace {

using namespace Diagnostics;

constexpr uint8_t FAULT_COUNT =
    static_cast<uint8_t>(FaultCode::Count);

struct FaultTracker {
    DiagnosticEvent event;
    uint32_t pendingSinceMs = 0;
    uint32_t recoverySinceMs = 0;
    Severity pendingSeverity = Severity::Normal;
    bool escalationPending = false;
    uint32_t escalationSinceMs = 0;
    Severity escalationSeverity = Severity::Normal;
};

FaultTracker faults[FAULT_COUNT];

DiagnosticConfig configuration;
Statistics statistics;

// ========================================
// DIAGNOSTIC EVENT QUEUE
// ========================================

EventRecord eventQueue[EVENT_QUEUE_CAPACITY];

uint16_t queueHead = 0;
uint16_t queueDepth = 0;
uint32_t nextEventID = 1;

bool initialized = false;
bool newEvent = false;
bool evaluated = false;
bool communicationEstablished = false;

DataSource currentSource = DataSource::Unknown;

uint32_t currentSessionID = 0;
DataSource currentSessionSource = DataSource::Unknown;

enum class Condition : uint8_t {
    Unknown,
    Normal,
    Abnormal
};

bool validFaultCode(FaultCode code) {
    uint8_t index = static_cast<uint8_t>(code);
    return index > 0 && index < FAULT_COUNT;
}

FaultTracker& tracker(FaultCode code) {
    return faults[static_cast<uint8_t>(code)];
}

bool activeState(FaultState state) {
    return state == FaultState::Active ||
           state == FaultState::Recovering;
}

bool fresh(
    const SensorReading& reading,
    uint32_t now
) {
    return reading.isFresh(
        now,
        configuration.sensorMaxAgeMs
    );
}

bool freshTemperature(
    const SensorReading& reading,
    uint32_t now
) {
    return reading.isFresh(
        now,
        configuration.temperatureMaxAgeMs
    );
}

bool engineRunning(
    const Telemetry& telemetry,
    uint32_t now
) {
    return fresh(telemetry.engineRpm, now) &&
           telemetry.engineRpm.value >= 500.0f;
}

void countSeverity(Severity severity) {
    switch (severity) {
        case Severity::Advisory:
            statistics.advisoryEvents++;
            break;

        case Severity::Warning:
            statistics.warningEvents++;
            break;

        case Severity::Critical:
            statistics.criticalEvents++;
            break;

        default:
            break;
    }
}

void notifyEvent() {
    newEvent = true;
}

void enqueueEvent(
    EventType type,
    const DiagnosticEvent& fault,
    Severity previousSeverity,
    FaultState previousState,
    uint32_t now,
    float transitionValue,
    bool transitionValueValid
) {
    EventRecord record;

    record.eventID = nextEventID++;
    record.timestampMs = now;

    record.associatedSessionID =
        currentSessionSource == fault.source
            ? currentSessionID
            : 0;
    record.type = type;
    record.previousSeverity = previousSeverity;
    record.previousState = previousState;
    record.fault = fault;

    record.activeDurationMs =
        type == EventType::Activated
            ? 0
            : now - fault.activatedMs;

    record.transitionValueValid =
        transitionValueValid &&
        isfinite(transitionValue);

    record.transitionValue =
        record.transitionValueValid
            ? transitionValue
            : NAN;

    statistics.eventsGenerated++;
    statistics.lastEventMs = now;

    notifyEvent();

    // Preserve existing unread records when full.

    if (queueDepth >= EVENT_QUEUE_CAPACITY) {
        statistics.eventsDropped++;

        Serial.printf(
            "[DIAG] Event queue full. Dropped ID %lu\n",
            static_cast<unsigned long>(
                record.eventID
            )
        );

        return;
    }

    uint16_t tail =
        (queueHead + queueDepth) %
        EVENT_QUEUE_CAPACITY;

    eventQueue[tail] = record;

    queueDepth++;
    statistics.eventsQueued++;

    if (queueDepth > statistics.peakQueueDepth) {
        statistics.peakQueueDepth = queueDepth;
    }
}

// ========================================
// FAULT TRACKER MANAGEMENT
// ========================================

void clearTracker(
    FaultTracker& item,
    FaultCode code,
    bool preserveOccurrences
) {
    uint32_t occurrences =
        preserveOccurrences
            ? item.event.occurrenceCount
            : 0;

    item = FaultTracker{};

    item.event.code = code;
    item.event.occurrenceCount = occurrences;
}

void clearAllFaults() {
    for (uint8_t i = 0; i < FAULT_COUNT; i++) {
        clearTracker(
            faults[i],
            static_cast<FaultCode>(i),
            false
        );
    }
}

void activateFault(
    FaultTracker& item,
    Severity severity,
    uint32_t now
) {
    Severity previousSeverity =
        item.event.severity;

    FaultState previousState =
        item.event.state;

    item.event.state = FaultState::Active;
    item.event.severity = severity;
    item.event.activatedMs = now;
    item.event.lastDetectedMs = now;
    item.event.occurrenceCount++;

    item.escalationPending = false;

    statistics.faultsDetected++;

    countSeverity(severity);

    enqueueEvent(
        EventType::Activated,
        item.event,
        previousSeverity,
        previousState,
        now,
        item.event.measuredValue,
        true
    );

    Serial.printf(
        "[DIAG] ACTIVE: %s [%s]\n",
        item.event.title,
        severityName(severity)
    );
}

void resolveFault(
    FaultTracker& item,
    uint32_t now,
    float measured
) {
    DiagnosticEvent snapshot = item.event;

    Severity previousSeverity =
        snapshot.severity;

    FaultState previousState =
        snapshot.state;

    snapshot.state = FaultState::Inactive;

    enqueueEvent(
        EventType::Resolved,
        snapshot,
        previousSeverity,
        previousState,
        now,
        measured,
        true
    );

    Serial.printf(
        "[DIAG] RESOLVED: %s\n",
        item.event.title
    );

    FaultCode code = item.event.code;

    statistics.faultsResolved++;

    clearTracker(item, code, true);
}

// ========================================
// FAULT LIFECYCLE
// ========================================

void evaluateFault(
    FaultCode code,
    Condition condition,
    Severity severity,
    float measured,
    float threshold,
    uint32_t persistenceMs,
    uint32_t now,
    const char* title,
    const char* description,
    const char* recommendation
) {
    if (!validFaultCode(code)) {
        return;
    }

    FaultTracker& item = tracker(code);
    DiagnosticEvent& event = item.event;

    // Missing information must never be
    // interpreted as evidence of recovery.

    if (condition == Condition::Unknown) {

        if (event.state == FaultState::Pending) {
            clearTracker(item, code, true);
        }

        if (event.state == FaultState::Recovering) {

            event.state = FaultState::Active;

            enqueueEvent(
                EventType::RecoveryInterrupted,
                event,
                event.severity,
                FaultState::Recovering,
                now,
                NAN,
                false
            );
        }

        item.escalationPending = false;

        return;
    }

    // Condition is confirmed normal.

    if (condition == Condition::Normal) {

        item.escalationPending = false;

        if (event.state == FaultState::Pending) {

            clearTracker(item, code, true);

            return;
        }

        if (event.state == FaultState::Active) {

            event.state = FaultState::Recovering;

            item.recoverySinceMs = now;

            enqueueEvent(
                EventType::RecoveryStarted,
                event,
                event.severity,
                FaultState::Active,
                now,
                measured,
                true
            );

            return;
        }

        if (event.state == FaultState::Recovering) {

            if (
                now - item.recoverySinceMs >=
                configuration.recoveryPersistenceMs
            ) {
                resolveFault(item, now, measured);
            }
        }

        return;
    }

    // Abnormal condition detected.

    event.source = currentSource;
    event.measuredValue = measured;
    event.thresholdValue = threshold;
    event.title = title;
    event.description = description;
    event.recommendation = recommendation;
    event.lastDetectedMs = now;

    if (event.state == FaultState::Inactive) {

        event.state = FaultState::Pending;
        event.firstDetectedMs = now;

        item.pendingSinceMs = now;
        item.pendingSeverity = severity;

        if (persistenceMs == 0) {
            activateFault(item, severity, now);
        }

        return;
    }

    if (event.state == FaultState::Pending) {

        // Restart persistence timing when
        // the proposed severity changes.

        if (item.pendingSeverity != severity) {

            item.pendingSeverity = severity;
            item.pendingSinceMs = now;
        }

        if (
            now - item.pendingSinceMs >=
            persistenceMs
        ) {
            activateFault(item, severity, now);
        }

        return;
    }

    if (event.state == FaultState::Recovering) {

        event.state = FaultState::Active;

        enqueueEvent(
            EventType::RecoveryInterrupted,
            event,
            event.severity,
            FaultState::Recovering,
            now,
            measured,
            true
        );
    }

    // Severity escalation requires its own
    // persistence period.

    if (
        static_cast<uint8_t>(severity) >
        static_cast<uint8_t>(event.severity)
    ) {

        if (
            !item.escalationPending ||
            item.escalationSeverity != severity
        ) {
            item.escalationPending = true;
            item.escalationSinceMs = now;
            item.escalationSeverity = severity;
        }

        if (
            now - item.escalationSinceMs >=
            persistenceMs
        ) {
            Severity previousSeverity =
                event.severity;

            event.severity = severity;

            item.escalationPending = false;

            countSeverity(severity);

            enqueueEvent(
                EventType::Escalated,
                event,
                previousSeverity,
                FaultState::Active,
                now,
                measured,
                true
            );

            Serial.printf(
                "[DIAG] ESCALATED: %s [%s]\n",
                event.title,
                severityName(severity)
            );
        }

    } else {

        item.escalationPending = false;
    }

    // Retain the highest confirmed severity
    // until the fault fully resolves.
}

// ========================================
// THERMAL DIAGNOSTICS
// ========================================

void evaluateOverheating(
    const Telemetry& t,
    uint32_t now
) {
    Condition condition = Condition::Unknown;

    Severity severity = Severity::Warning;

    float threshold =
        configuration.coolantWarningF;

    uint32_t persistence =
        configuration.warningPersistenceMs;

    if (freshTemperature(t.coolantTempF, now)) {

        float temperature = t.coolantTempF.value;

        if (
            temperature >=
            configuration.coolantCriticalF
        ) {
            condition = Condition::Abnormal;
            severity = Severity::Critical;

            threshold =
                configuration.coolantCriticalF;

            persistence =
                configuration.criticalPersistenceMs;

        } else if (
            temperature >=
            configuration.coolantWarningF
        ) {
            condition = Condition::Abnormal;

        } else {

            condition = Condition::Normal;
        }
    }

    evaluateFault(
        FaultCode::EngineOverheating,
        condition,
        severity,
        t.coolantTempF.value,
        threshold,
        persistence,
        now,
        "HIGH COOLANT TEMP",
        "Coolant exceeds configured limit",
        "Check cooling system"
    );
}

void evaluateWarmup(
    const Telemetry& t,
    uint32_t now
) {
    Condition condition = Condition::Unknown;

    if (
        engineRunning(t, now) &&
        freshTemperature(t.coolantTempF, now) &&
        t.engineRuntimeSec.isFresh(now, 15000)
    ) {

        if (
            t.coolantTempF.value >=
            configuration.minimumWarmCoolantF
        ) {
            condition = Condition::Normal;

        } else if (
            t.engineRuntimeSec.value >=
            configuration.maximumWarmupTimeSec
        ) {
            condition = Condition::Abnormal;
        }
    }

    evaluateFault(
        FaultCode::AbnormalWarmup,
        condition,
        Severity::Advisory,
        t.coolantTempF.value,
        configuration.minimumWarmCoolantF,
        configuration.warningPersistenceMs,
        now,
        "SLOW ENGINE WARMUP",
        "Coolant remains below warmup target",
        "Review warmup trend"
    );
}

// ========================================
// ELECTRICAL DIAGNOSTICS
// ========================================

void evaluateChargingVoltage(
    const Telemetry& t,
    uint32_t now
) {
    Condition lowCondition = Condition::Unknown;
    Condition highCondition = Condition::Unknown;

    Severity highSeverity = Severity::Warning;

    float highThreshold =
        configuration.highChargingVoltage;

    uint32_t highPersistence =
        configuration.warningPersistenceMs;

    float voltage = NAN;

    // Prefer ECU-reported voltage.
    // Fall back to adapter voltage.

    if (fresh(t.controlModuleVoltage, now)) {

        voltage = t.controlModuleVoltage.value;

    } else if (fresh(t.adapterVoltage, now)) {

        voltage = t.adapterVoltage.value;
    }

    if (engineRunning(t, now) && isfinite(voltage)) {

        lowCondition =
            voltage < configuration.lowChargingVoltage
                ? Condition::Abnormal
                : Condition::Normal;

        highCondition =
            voltage > configuration.highChargingVoltage
                ? Condition::Abnormal
                : Condition::Normal;

        if (
            voltage >=
            configuration.criticalHighVoltage
        ) {
            highSeverity = Severity::Critical;

            highThreshold =
                configuration.criticalHighVoltage;

            highPersistence =
                configuration.criticalPersistenceMs;
        }
    }

    evaluateFault(
        FaultCode::LowChargingVoltage,
        lowCondition,
        Severity::Warning,
        voltage,
        configuration.lowChargingVoltage,
        configuration.warningPersistenceMs,
        now,
        "LOW CHARGING VOLT",
        "Running voltage below configured limit",
        "Check charging system"
    );

    evaluateFault(
        FaultCode::HighChargingVoltage,
        highCondition,
        highSeverity,
        voltage,
        highThreshold,
        highPersistence,
        now,
        "HIGH CHARGING VOLT",
        "Running voltage above configured limit",
        "Check charging system"
    );
}

// ========================================
// ENGINE PERFORMANCE
// ========================================

void evaluateEnginePerformance(
    const Telemetry& t,
    uint32_t now
) {
    Condition rpmCondition = Condition::Unknown;
    Condition loadCondition = Condition::Unknown;

    if (fresh(t.engineRpm, now)) {

        rpmCondition =
            t.engineRpm.value >=
                configuration.excessiveRPM
                    ? Condition::Abnormal
                    : Condition::Normal;
    }

    if (
        engineRunning(t, now) &&
        fresh(t.engineLoadPct, now)
    ) {

        loadCondition =
            t.engineLoadPct.value >=
                configuration.highEngineLoadPct
                    ? Condition::Abnormal
                    : Condition::Normal;
    }

    evaluateFault(
        FaultCode::ExcessiveRPM,
        rpmCondition,
        Severity::Advisory,
        t.engineRpm.value,
        configuration.excessiveRPM,
        configuration.warningPersistenceMs,
        now,
        "HIGH ENGINE RPM",
        "RPM exceeds configured target",
        "Review engine RPM"
    );

    evaluateFault(
        FaultCode::SustainedHighLoad,
        loadCondition,
        Severity::Advisory,
        t.engineLoadPct.value,
        configuration.highEngineLoadPct,
        configuration.highLoadPersistenceMs,
        now,
        "HIGH ENGINE LOAD",
        "Sustained high calculated load",
        "Review engine load"
    );
}

// ========================================
// FUEL SYSTEM DIAGNOSTICS
// ========================================

bool closedLoop(
    const Telemetry& t,
    uint32_t now
) {
    if (!t.fuelSystemStatus.isFresh(now, 10000)) {
        return false;
    }

    float raw = t.fuelSystemStatus.value;

    if (raw < 0.0f || raw > 65535.0f) {
        return false;
    }

    uint16_t status = static_cast<uint16_t>(raw);

    uint8_t bank1 =
        static_cast<uint8_t>(status >> 8);

    // Fuel system 1:
    // 0x02 indicates normal closed loop.

    return bank1 == 0x02;
}

void evaluateFuelMixture(
    const Telemetry& t,
    uint32_t now
) {
    Condition leanCondition = Condition::Unknown;
    Condition richCondition = Condition::Unknown;

    float combinedTrim = NAN;

    if (
        engineRunning(t, now) &&
        closedLoop(t, now) &&
        fresh(t.shortTermFuelTrimPct, now) &&
        fresh(t.longTermFuelTrimPct, now)
    ) {

        combinedTrim =
            t.shortTermFuelTrimPct.value +
            t.longTermFuelTrimPct.value;

        leanCondition =
            combinedTrim >= configuration.leanFuelTrimPct
                ? Condition::Abnormal
                : Condition::Normal;

        richCondition =
            combinedTrim <= configuration.richFuelTrimPct
                ? Condition::Abnormal
                : Condition::Normal;
    }

    evaluateFault(
        FaultCode::LeanFuelMixture,
        leanCondition,
        Severity::Warning,
        combinedTrim,
        configuration.leanFuelTrimPct,
        configuration.fuelTrimPersistenceMs,
        now,
        "POSITIVE FUEL TRIM",
        "Sustained positive fuel correction",
        "Inspect fuel and air"
    );

    evaluateFault(
        FaultCode::RichFuelMixture,
        richCondition,
        Severity::Warning,
        combinedTrim,
        configuration.richFuelTrimPct,
        configuration.fuelTrimPersistenceMs,
        now,
        "NEGATIVE FUEL TRIM",
        "Sustained negative fuel correction",
        "Inspect fuel and air"
    );
}

// ========================================
// SENSOR AVAILABILITY
// ========================================

bool unavailable(const SensorReading& reading) {

    return reading.status == SensorStatus::Unavailable ||
           reading.status == SensorStatus::Invalid;
}

void evaluateSensorAvailability(
    const Telemetry& t,
    uint32_t now
) {
    uint8_t unavailableCount = 0;

    if (unavailable(t.speedMph)) {
        unavailableCount++;
    }

    if (unavailable(t.engineRpm)) {
        unavailableCount++;
    }

    if (unavailable(t.coolantTempF)) {
        unavailableCount++;
    }

    if (unavailable(t.adapterVoltage)) {
        unavailableCount++;
    }

    bool allCoreFresh =
        fresh(t.speedMph, now) &&
        fresh(t.engineRpm, now) &&
        freshTemperature(t.coolantTempF, now) &&
        fresh(t.adapterVoltage, now);

    Condition condition = Condition::Unknown;

    if (unavailableCount > 0) {

        condition = Condition::Abnormal;

    } else if (allCoreFresh) {

        condition = Condition::Normal;
    }

    evaluateFault(
        FaultCode::SensorUnavailable,
        condition,
        Severity::Advisory,
        static_cast<float>(unavailableCount),
        1.0f,
        configuration.warningPersistenceMs,
        now,
        "SENSOR DATA MISSING",
        "Core sensor reading unavailable",
        "Check data source"
    );
}

// ========================================
// STALE TELEMETRY
// ========================================

bool staleReading(
    const SensorReading& reading,
    uint32_t now,
    uint32_t maxAge
) {
    if (reading.status == SensorStatus::Stale) {
        return true;
    }

    return reading.isValid() &&
           !reading.isFresh(now, maxAge);
}

void evaluateStaleTelemetry(
    const Telemetry& t,
    uint32_t now
) {
    uint8_t staleCount = 0;

    if (
        staleReading(
            t.speedMph,
            now,
            configuration.sensorMaxAgeMs
        )
    ) {
        staleCount++;
    }

    if (
        staleReading(
            t.engineRpm,
            now,
            configuration.sensorMaxAgeMs
        )
    ) {
        staleCount++;
    }

    if (
        staleReading(
            t.coolantTempF,
            now,
            configuration.temperatureMaxAgeMs
        )
    ) {
        staleCount++;
    }

    if (
        staleReading(
            t.adapterVoltage,
            now,
            configuration.sensorMaxAgeMs
        )
    ) {
        staleCount++;
    }

    bool allCoreFresh =
        fresh(t.speedMph, now) &&
        fresh(t.engineRpm, now) &&
        freshTemperature(t.coolantTempF, now) &&
        fresh(t.adapterVoltage, now);

    Condition condition = Condition::Unknown;

    if (staleCount > 0) {

        condition = Condition::Abnormal;

    } else if (allCoreFresh) {

        condition = Condition::Normal;
    }

    evaluateFault(
        FaultCode::StaleTelemetry,
        condition,
        Severity::Warning,
        static_cast<float>(staleCount),
        1.0f,
        configuration.warningPersistenceMs,
        now,
        "STALE TELEMETRY",
        "Core readings are no longer fresh",
        "Check communication"
    );
}

// ========================================
// COMMUNICATION DIAGNOSTICS
// ========================================

void evaluateCommunication(
    bool communicationReady,
    uint32_t now
) {
    Condition condition =
        communicationReady
            ? Condition::Normal
            : Condition::Abnormal;

    evaluateFault(
        FaultCode::CommunicationFailure,
        condition,
        Severity::Warning,
        communicationReady ? 1.0f : 0.0f,
        1.0f,
        configuration.warningPersistenceMs,
        now,
        "COMMUNICATION LOST",
        "Telemetry communication unavailable",
        "Check BLE connection"
    );
}

// ========================================
// ECU DIAGNOSTICS
// ========================================

void evaluateCheckEngineLight(
    const Telemetry& t,
    uint32_t now
) {
    Condition condition = Condition::Unknown;

    if (t.malfunctionIndicator.isFresh(now, 25000)) {

        condition =
            t.malfunctionIndicator.value > 0.5f
                ? Condition::Abnormal
                : Condition::Normal;
    }

    evaluateFault(
        FaultCode::CheckEngineLight,
        condition,
        Severity::Warning,
        t.malfunctionIndicator.value,
        1.0f,
        0,
        now,
        "CHECK ENGINE LIGHT",
        "ECU reports active MIL",
        "Read diagnostic codes"
    );
}

// ========================================
// RULE SUSPENSION
// ========================================

void suspendVehicleRules(uint32_t now) {

    for (uint8_t i = 1; i < FAULT_COUNT; i++) {

        FaultCode code = static_cast<FaultCode>(i);

        if (code == FaultCode::CommunicationFailure) {
            continue;
        }

        evaluateFault(
            code,
            Condition::Unknown,
            Severity::Normal,
            NAN,
            NAN,
            0,
            now,
            "",
            "",
            ""
        );
    }
}

}

// ========================================
// PUBLIC DIAGNOSTICS INTERFACE
// ========================================

namespace Diagnostics {

bool begin() {

    // Explicit initialization starts a new
    // queue lifecycle.

    queueHead = 0;
    queueDepth = 0;
    nextEventID = 1;

    statistics = Statistics{};

    reset();

    initialized = true;

    Serial.println(
        "[DIAG] Diagnostic engine initialized"
    );

    Serial.println(
        "[DIAG] Provisional bench-test rules"
    );

    Serial.printf(
        "[DIAG] Event queue capacity: %u\n",
        static_cast<unsigned int>(
            EVENT_QUEUE_CAPACITY
        )
    );

    return true;
}

void reset() {

    clearAllFaults();

    // Reset diagnostic rule statistics.
    // Preserve queued historical records and
    // event queue accounting.

    statistics.evaluations = 0;
    statistics.faultsDetected = 0;
    statistics.faultsResolved = 0;
    statistics.advisoryEvents = 0;
    statistics.warningEvents = 0;
    statistics.criticalEvents = 0;
    statistics.lastEvaluationMs = 0;

    currentSource = DataSource::Unknown;

    currentSessionID = 0;
    currentSessionSource = DataSource::Unknown;

    communicationEstablished = false;
    newEvent = false;
    evaluated = false;
}

void setSessionContext(
    uint32_t sessionID,
    DataSource source
) {
    bool permittedSource =
        source == DataSource::Simulation ||
        source == DataSource::Emulator;

    if (
        sessionID == 0 ||
        sessionID > 99999 ||
        !permittedSource
    ) {
        currentSessionID = 0;
        currentSessionSource = DataSource::Unknown;
        return;
    }

    currentSessionID = sessionID;
    currentSessionSource = source;
}

void update(
    const Telemetry& telemetry,
    bool communicationReady
) {
    if (!initialized) {
        return;
    }

    uint32_t now = millis();

    // Only synthetic sources are permitted
    // in the current bench-test build.

    if (
        telemetry.source != DataSource::Simulation &&
        telemetry.source != DataSource::Emulator
    ) {

        if (currentSource != DataSource::Unknown) {
            reset();
        }

        return;
    }

    // Never carry active faults between sources.
    // Historical records retain their source.

    if (telemetry.source != currentSource) {

        clearAllFaults();

        currentSource = telemetry.source;

        communicationEstablished = false;
        evaluated = false;

        notifyEvent();
    }

    if (
        evaluated &&
        now - statistics.lastEvaluationMs <
            configuration.evaluationIntervalMs
    ) {
        return;
    }

    evaluated = true;

    statistics.lastEvaluationMs = now;
    statistics.evaluations++;

    bool simulation =
        currentSource == DataSource::Simulation;

    bool dataReady =
        simulation || communicationReady;

    if (dataReady) {
        communicationEstablished = true;
    }

    // Do not report communication failure
    // before the first successful connection.

    if (communicationEstablished) {
        evaluateCommunication(dataReady, now);
    }

    if (!dataReady) {

        suspendVehicleRules(now);

        return;
    }

    evaluateOverheating(telemetry, now);

    evaluateWarmup(telemetry, now);

    evaluateChargingVoltage(telemetry, now);

    evaluateEnginePerformance(telemetry, now);

    evaluateFuelMixture(telemetry, now);

    evaluateSensorAvailability(telemetry, now);

    evaluateStaleTelemetry(telemetry, now);

    evaluateCheckEngineLight(telemetry, now);

    // FuelPressureAnomaly remains reserved
    // for future baseline analysis.
}

// ========================================
// CONFIGURATION
// ========================================

void setConfig(const DiagnosticConfig& config) {

    configuration = config;

    // Do not retain pending fault timers
    // across configuration changes.

    reset();
}

const DiagnosticConfig& getConfig() {

    return configuration;
}

// ========================================
// DIAGNOSTIC STATUS
// ========================================

bool hasActiveFaults() {

    return getActiveFaultCount() > 0;
}

bool hasCriticalFaults() {

    return getHighestSeverity() ==
           Severity::Critical;
}

uint8_t getActiveFaultCount() {

    uint8_t count = 0;

    for (uint8_t i = 1; i < FAULT_COUNT; i++) {

        if (activeState(faults[i].event.state)) {
            count++;
        }
    }

    return count;
}

Severity getHighestSeverity() {

    const DiagnosticEvent* event =
        getHighestPriorityFault();

    return event != nullptr
        ? event->severity
        : Severity::Normal;
}

const DiagnosticEvent* getHighestPriorityFault() {

    const DiagnosticEvent* highest = nullptr;

    for (uint8_t i = 1; i < FAULT_COUNT; i++) {

        const DiagnosticEvent& event =
            faults[i].event;

        if (!activeState(event.state)) {
            continue;
        }

        if (
            highest == nullptr ||
            static_cast<uint8_t>(event.severity) >
            static_cast<uint8_t>(highest->severity)
        ) {
            highest = &event;
        }
    }

    return highest;
}

const DiagnosticEvent* getFault(FaultCode code) {

    if (!validFaultCode(code)) {
        return nullptr;
    }

    return &tracker(code).event;
}

bool isFaultActive(FaultCode code) {

    const DiagnosticEvent* event = getFault(code);

    return event != nullptr &&
           activeState(event->state);
}

// ========================================
// LEGACY EVENT NOTIFICATIONS
// ========================================

bool hasNewEvent() {

    return newEvent;
}

void acknowledgeEvents() {

    // Acknowledging a display notification
    // does not consume historical records.

    newEvent = false;
}

// ========================================
// EVENT QUEUE PUBLIC INTERFACE
// ========================================

bool hasQueuedEvents() {

    return queueDepth != 0;
}

uint16_t getPendingEventCount() {

    return queueDepth;
}

uint16_t getEventQueueCapacity() {

    return EVENT_QUEUE_CAPACITY;
}

bool peekEvent(EventRecord& record) {

    if (queueDepth == 0) {
        return false;
    }

    record = eventQueue[queueHead];

    return true;
}

bool popEvent(EventRecord& record) {

    if (!peekEvent(record)) {
        return false;
    }

    queueHead =
        (queueHead + 1) % EVENT_QUEUE_CAPACITY;

    queueDepth--;

    statistics.eventsConsumed++;

    return true;
}

void clearEventQueue() {

    statistics.eventsDiscarded += queueDepth;

    queueHead = 0;
    queueDepth = 0;
}

// ========================================
// STATISTICS
// ========================================

const Statistics& getStatistics() {

    return statistics;
}

void resetStatistics() {

    // Preserve the evaluation timestamp so
    // resetting counters cannot alter timing.

    uint32_t lastEvaluation =
        statistics.lastEvaluationMs;

    statistics.evaluations = 0;
    statistics.faultsDetected = 0;
    statistics.faultsResolved = 0;
    statistics.advisoryEvents = 0;
    statistics.warningEvents = 0;
    statistics.criticalEvents = 0;

    statistics.lastEvaluationMs =
        lastEvaluation;

    // Event queue accounting is intentionally
    // retained for the current queue lifecycle.
}

// ========================================
// HUMAN-READABLE LABELS
// ========================================

const char* severityName(Severity severity) {

    switch (severity) {

        case Severity::Normal:
            return "NORMAL";

        case Severity::Advisory:
            return "ADVISORY";

        case Severity::Warning:
            return "WARNING";

        case Severity::Critical:
            return "CRITICAL";

        default:
            return "UNKNOWN";
    }
}

const char* faultCodeName(FaultCode code) {

    switch (code) {

        case FaultCode::None:
            return "NONE";

        case FaultCode::EngineOverheating:
            return "ENGINE_OVERHEATING";

        case FaultCode::AbnormalWarmup:
            return "ABNORMAL_WARMUP";

        case FaultCode::LowChargingVoltage:
            return "LOW_CHARGING_VOLTAGE";

        case FaultCode::HighChargingVoltage:
            return "HIGH_CHARGING_VOLTAGE";

        case FaultCode::ExcessiveRPM:
            return "EXCESSIVE_RPM";

        case FaultCode::SustainedHighLoad:
            return "SUSTAINED_HIGH_LOAD";

        case FaultCode::LeanFuelMixture:
            return "LEAN_FUEL_MIXTURE";

        case FaultCode::RichFuelMixture:
            return "RICH_FUEL_MIXTURE";

        case FaultCode::FuelPressureAnomaly:
            return "FUEL_PRESSURE_ANOMALY";

        case FaultCode::SensorUnavailable:
            return "SENSOR_UNAVAILABLE";

        case FaultCode::StaleTelemetry:
            return "STALE_TELEMETRY";

        case FaultCode::CommunicationFailure:
            return "COMMUNICATION_FAILURE";

        case FaultCode::CheckEngineLight:
            return "CHECK_ENGINE_LIGHT";

        default:
            return "UNKNOWN";
    }
}

const char* faultStateName(FaultState state) {

    switch (state) {

        case FaultState::Inactive:
            return "INACTIVE";

        case FaultState::Pending:
            return "PENDING";

        case FaultState::Active:
            return "ACTIVE";

        case FaultState::Recovering:
            return "RECOVERING";

        default:
            return "UNKNOWN";
    }
}

const char* eventTypeName(EventType type) {

    switch (type) {

        case EventType::Activated:
            return "ACTIVATED";

        case EventType::Escalated:
            return "ESCALATED";

        case EventType::RecoveryStarted:
            return "RECOVERY_STARTED";

        case EventType::RecoveryInterrupted:
            return "RECOVERY_INTERRUPTED";

        case EventType::Resolved:
            return "RESOLVED";

        default:
            return "UNKNOWN";
    }
}

}
