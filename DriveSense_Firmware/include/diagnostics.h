
#pragma once

#include <stdint.h>

#include "telemetry.h"

namespace Diagnostics {

    enum class Severity : uint8_t {
        Normal,
        Advisory,
        Warning,
        Critical
    };

    enum class FaultCode : uint8_t {
        None,

        // Thermal system
        EngineOverheating,
        AbnormalWarmup,

        // Electrical system
        LowChargingVoltage,
        HighChargingVoltage,

        // Engine performance
        ExcessiveRPM,
        SustainedHighLoad,

        // Fuel system
        LeanFuelMixture,
        RichFuelMixture,
        FuelPressureAnomaly,

        // Communication and sensors
        SensorUnavailable,
        StaleTelemetry,
        CommunicationFailure,

        // Vehicle diagnostics
        CheckEngineLight,

        Count
    };

    enum class FaultState : uint8_t {
        Inactive,
        Pending,
        Active,
        Recovering
    };

    // Individual diagnostic lifecycle transitions.

    enum class EventType : uint8_t {
        Activated,
        Escalated,
        RecoveryStarted,
        RecoveryInterrupted,
        Resolved
    };

    // Current state of an individual fault.

    struct DiagnosticEvent {

        FaultCode code = FaultCode::None;

        Severity severity = Severity::Normal;

        FaultState state = FaultState::Inactive;

        DataSource source = DataSource::Unknown;

        uint32_t firstDetectedMs = 0;

        uint32_t activatedMs = 0;

        uint32_t lastDetectedMs = 0;

        uint32_t occurrenceCount = 0;

        float measuredValue = NAN;

        float thresholdValue = NAN;

        const char* title = "";

        const char* description = "";

        const char* recommendation = "";
    };

    // Historical snapshot of a fault transition.
    // Stored by value so later changes to the
    // active fault cannot modify its history.

    struct EventRecord {

        uint32_t eventID = 0;

        uint32_t timestampMs = 0;

        // Telemetry session active when this
        // event was generated.
        //
        // Zero means no associated session.
        // This value must never be replaced
        // when the event is written to storage.

        uint32_t associatedSessionID = 0;

        EventType type = EventType::Activated;

        Severity previousSeverity =
            Severity::Normal;

        FaultState previousState =
            FaultState::Inactive;

        uint32_t activeDurationMs = 0;

        DiagnosticEvent fault;

        // Actual reading at the transition.
        // May be unavailable during data loss.

        float transitionValue = NAN;

        bool transitionValueValid = false;
    };

    struct DiagnosticConfig {

        // Temperature thresholds (Fahrenheit)

        float coolantWarningF = 230.0f;

        float coolantCriticalF = 250.0f;

        float minimumWarmCoolantF = 160.0f;

        uint32_t maximumWarmupTimeSec = 1200;

        // Charging voltage thresholds

        float lowChargingVoltage = 12.0f;

        float highChargingVoltage = 15.2f;

        float criticalHighVoltage = 16.0f;

        // Engine performance

        float excessiveRPM = 6000.0f;

        float highEngineLoadPct = 95.0f;

        // Fuel trim thresholds

        float leanFuelTrimPct = 20.0f;

        float richFuelTrimPct = -20.0f;

        // Fault persistence

        uint32_t warningPersistenceMs = 5000;

        uint32_t criticalPersistenceMs = 2000;

        uint32_t fuelTrimPersistenceMs = 15000;

        uint32_t highLoadPersistenceMs = 30000;

        uint32_t recoveryPersistenceMs = 10000;

        // Sensor freshness

        uint32_t sensorMaxAgeMs = 5000;

        uint32_t temperatureMaxAgeMs = 10000;

        // Diagnostic evaluation interval

        uint32_t evaluationIntervalMs = 250;
    };

    struct Statistics {

        uint32_t evaluations = 0;

        uint32_t faultsDetected = 0;

        uint32_t faultsResolved = 0;

        uint32_t advisoryEvents = 0;

        uint32_t warningEvents = 0;

        uint32_t criticalEvents = 0;

        uint32_t lastEvaluationMs = 0;

        // Event queue statistics

        uint32_t eventsGenerated = 0;

        uint32_t eventsQueued = 0;

        uint32_t eventsConsumed = 0;

        uint32_t eventsDropped = 0;

        uint32_t eventsDiscarded = 0;

        uint16_t peakQueueDepth = 0;

        uint32_t lastEventMs = 0;
    };

    constexpr uint8_t MAX_FAULTS =
        static_cast<uint8_t>(FaultCode::Count) - 1;

    // Fixed-capacity event queue.
    // No dynamic memory allocation required.

    constexpr uint16_t EVENT_QUEUE_CAPACITY = 64;

    // Initialization and evaluation

    bool begin();

    void update(
        const Telemetry& telemetry,
        bool communicationReady
    );

    void reset();

    // Recording session context.
    //
    // The application supplies the current
    // telemetry recording session before
    // evaluating diagnostic rules.
    //
    // A session ID of zero indicates that
    // telemetry recording is inactive.
    //
    // Session identity is captured when an
    // event enters the queue, not when it
    // is written to the SD card.
    //
    // The source must match the event source
    // before a session ID can be associated.

    void setSessionContext(
        uint32_t sessionID,
        DataSource source
    );

    // Configuration

    void setConfig(
        const DiagnosticConfig& config
    );

    const DiagnosticConfig& getConfig();

    // Diagnostic status

    bool hasActiveFaults();

    bool hasCriticalFaults();

    uint8_t getActiveFaultCount();

    Severity getHighestSeverity();

    const DiagnosticEvent* getHighestPriorityFault();

    const DiagnosticEvent* getFault(
        FaultCode code
    );

    bool isFaultActive(
        FaultCode code
    );

    // Legacy diagnostic change notifications.
    // Acknowledging a notification must not
    // remove records from the event queue.

    bool hasNewEvent();

    void acknowledgeEvents();

    // Event queue interface

    bool hasQueuedEvents();

    uint16_t getPendingEventCount();

    uint16_t getEventQueueCapacity();

    // Read the oldest event without removing it.

    bool peekEvent(
        EventRecord& record
    );

    // Read and remove the oldest event.

    bool popEvent(
        EventRecord& record
    );

    // Explicitly discard all queued events.

    void clearEventQueue();

    // Statistics

    const Statistics& getStatistics();

    void resetStatistics();

    // Human-readable labels

    const char* severityName(
        Severity severity
    );

    const char* faultCodeName(
        FaultCode code
    );

    const char* faultStateName(
        FaultState state
    );

    const char* eventTypeName(
        EventType type
    );

}
