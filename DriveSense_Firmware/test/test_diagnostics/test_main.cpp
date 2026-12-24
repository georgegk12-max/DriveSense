
#include <Arduino.h>
#include <unity.h>
#include <math.h>

#include "diagnostics.h"
#include "telemetry.h"

using namespace Diagnostics;

namespace {

Telemetry telemetry;
DiagnosticConfig config;
bool communicationReady = true;

constexpr uint32_t WARNING_MS = 100;
constexpr uint32_t CRITICAL_MS = 50;
constexpr uint32_t RECOVERY_MS = 100;
constexpr uint32_t FUEL_TRIM_MS = 150;
constexpr uint32_t HIGH_LOAD_MS = 200;

// ========================================
// TEST HELPERS
// ========================================

void refreshReadings() {
    uint32_t now = millis();

    SensorReading* readings[] = {
        &telemetry.speedMph,
        &telemetry.engineRpm,
        &telemetry.engineLoadPct,
        &telemetry.coolantTempF,
        &telemetry.adapterVoltage,
        &telemetry.controlModuleVoltage,
        &telemetry.engineRuntimeSec,
        &telemetry.shortTermFuelTrimPct,
        &telemetry.longTermFuelTrimPct,
        &telemetry.fuelSystemStatus,
        &telemetry.malfunctionIndicator,
        &telemetry.troubleCodeCount
    };

    for (SensorReading* reading : readings) {
        if (reading->isValid()) {
            reading->timestampMs = now;
        }
    }

    telemetry.timestampMs = now;
    telemetry.sequenceNumber++;
}

void evaluate() {
    refreshReadings();
    Diagnostics::update(
        telemetry,
        communicationReady
    );
}

void runFor(uint32_t durationMs) {
    uint32_t start = millis();

    do {
        evaluate();
        delay(5);
    } while (millis() - start < durationMs);

    evaluate();
}

void setNormalTelemetry() {
    telemetry = Telemetry{};

    uint32_t now = millis();

    telemetry.source = DataSource::Emulator;
    telemetry.engineState = EngineState::Running;

    telemetry.speedMph.update(45.0f, now);
    telemetry.engineRpm.update(2200.0f, now);
    telemetry.engineLoadPct.update(40.0f, now);
    telemetry.coolantTempF.update(194.0f, now);
    telemetry.adapterVoltage.update(14.2f, now);
    telemetry.controlModuleVoltage.update(14.1f, now);
    telemetry.engineRuntimeSec.update(600.0f, now);
    telemetry.shortTermFuelTrimPct.update(2.0f, now);
    telemetry.longTermFuelTrimPct.update(-1.0f, now);
    telemetry.fuelSystemStatus.update(512.0f, now);
    telemetry.malfunctionIndicator.update(0.0f, now);
    telemetry.troubleCodeCount.update(0.0f, now);
}

void assertFaultState(
    FaultCode code,
    FaultState expected
) {
    const DiagnosticEvent* event =
        Diagnostics::getFault(code);

    TEST_ASSERT_NOT_NULL(event);

    TEST_ASSERT_EQUAL_INT(
        static_cast<int>(expected),
        static_cast<int>(event->state)
    );
}

void assertSeverity(Severity expected) {
    TEST_ASSERT_EQUAL_INT(
        static_cast<int>(expected),
        static_cast<int>(
            Diagnostics::getHighestSeverity()
        )
    );
}

void assertEventType(
    const EventRecord& record,
    EventType expected
) {
    TEST_ASSERT_EQUAL_INT(
        static_cast<int>(expected),
        static_cast<int>(record.type)
    );
}

void assertEventFault(
    const EventRecord& record,
    FaultCode expected
) {
    TEST_ASSERT_EQUAL_INT(
        static_cast<int>(expected),
        static_cast<int>(record.fault.code)
    );
}

void assertEventSeverity(
    const EventRecord& record,
    Severity expected
) {
    TEST_ASSERT_EQUAL_INT(
        static_cast<int>(expected),
        static_cast<int>(record.fault.severity)
    );
}

void assertEventSource(
    const EventRecord& record,
    DataSource expected
) {
    TEST_ASSERT_EQUAL_INT(
        static_cast<int>(expected),
        static_cast<int>(record.fault.source)
    );
}

void assertEventState(
    const EventRecord& record,
    FaultState expected
) {
    TEST_ASSERT_EQUAL_INT(
        static_cast<int>(expected),
        static_cast<int>(record.fault.state)
    );
}

void assertPreviousState(
    const EventRecord& record,
    FaultState expected
) {
    TEST_ASSERT_EQUAL_INT(
        static_cast<int>(expected),
        static_cast<int>(record.previousState)
    );
}

void assertPreviousSeverity(
    const EventRecord& record,
    Severity expected
) {
    TEST_ASSERT_EQUAL_INT(
        static_cast<int>(expected),
        static_cast<int>(record.previousSeverity)
    );
}

void assertQueueDepth(uint16_t expected) {
    TEST_ASSERT_EQUAL_UINT16(
        expected,
        Diagnostics::getPendingEventCount()
    );
}

// Generate one immediate activation event.
//
// Resetting the diagnostic context clears the
// active MIL fault but preserves queued events.
// This avoids long delays during overflow tests.

void generateMilActivation() {
    Diagnostics::reset();

    setNormalTelemetry();

    telemetry.malfunctionIndicator.value = 1.0f;

    communicationReady = true;

    evaluate();
}

}

// ========================================
// TEST SETUP AND TEARDOWN
// ========================================

void setUp() {
    Diagnostics::begin();

    config = DiagnosticConfig{};

    config.warningPersistenceMs = WARNING_MS;
    config.criticalPersistenceMs = CRITICAL_MS;
    config.recoveryPersistenceMs = RECOVERY_MS;
    config.fuelTrimPersistenceMs = FUEL_TRIM_MS;
    config.highLoadPersistenceMs = HIGH_LOAD_MS;
    config.evaluationIntervalMs = 0;

    Diagnostics::setConfig(config);

    communicationReady = true;

    setNormalTelemetry();

    evaluate();

    Diagnostics::acknowledgeEvents();
}

void tearDown() {
    Diagnostics::reset();
}

// ========================================
// NORMAL OPERATION
// ========================================

void test_normal_telemetry() {
    runFor(150);

    TEST_ASSERT_FALSE(
        Diagnostics::hasActiveFaults()
    );

    TEST_ASSERT_EQUAL_UINT8(
        0,
        Diagnostics::getActiveFaultCount()
    );

    assertSeverity(Severity::Normal);
}

void test_engine_off_low_voltage() {
    telemetry.engineRpm.value = 0.0f;
    telemetry.engineState = EngineState::EngineOff;

    telemetry.controlModuleVoltage.value = 11.5f;
    telemetry.adapterVoltage.value = 11.5f;

    runFor(WARNING_MS + 30);

    TEST_ASSERT_FALSE(
        Diagnostics::isFaultActive(
            FaultCode::LowChargingVoltage
        )
    );
}

void test_normal_engine_warmup() {
    telemetry.coolantTempF.value = 100.0f;
    telemetry.engineRuntimeSec.value = 120.0f;
    telemetry.engineState = EngineState::WarmingUp;

    runFor(WARNING_MS + 30);

    TEST_ASSERT_FALSE(
        Diagnostics::isFaultActive(
            FaultCode::AbnormalWarmup
        )
    );
}

// ========================================
// THERMAL DIAGNOSTICS
// ========================================

void test_overheating_pending() {
    telemetry.coolantTempF.value = 235.0f;

    evaluate();

    assertFaultState(
        FaultCode::EngineOverheating,
        FaultState::Pending
    );

    TEST_ASSERT_FALSE(
        Diagnostics::hasActiveFaults()
    );
}

void test_overheating_warning() {
    telemetry.coolantTempF.value = 235.0f;

    runFor(WARNING_MS + 30);

    TEST_ASSERT_TRUE(
        Diagnostics::isFaultActive(
            FaultCode::EngineOverheating
        )
    );

    assertSeverity(Severity::Warning);
}

void test_critical_overheating() {
    telemetry.coolantTempF.value = 260.0f;

    runFor(CRITICAL_MS + 30);

    TEST_ASSERT_TRUE(
        Diagnostics::hasCriticalFaults()
    );

    assertSeverity(Severity::Critical);
}

void test_temperature_warning_boundary() {
    telemetry.coolantTempF.value =
        config.coolantWarningF;

    runFor(WARNING_MS + 30);

    assertSeverity(Severity::Warning);
}

void test_temperature_critical_boundary() {
    telemetry.coolantTempF.value =
        config.coolantCriticalF;

    runFor(CRITICAL_MS + 30);

    assertSeverity(Severity::Critical);
}

void test_brief_temperature_spike() {
    telemetry.coolantTempF.value = 235.0f;

    evaluate();

    telemetry.coolantTempF.value = 194.0f;

    evaluate();

    runFor(WARNING_MS + 30);

    assertFaultState(
        FaultCode::EngineOverheating,
        FaultState::Inactive
    );
}

void test_abnormal_warmup() {
    telemetry.coolantTempF.value = 130.0f;
    telemetry.engineRuntimeSec.value = 1300.0f;

    runFor(WARNING_MS + 30);

    TEST_ASSERT_TRUE(
        Diagnostics::isFaultActive(
            FaultCode::AbnormalWarmup
        )
    );

    assertSeverity(Severity::Advisory);
}

// ========================================
// ELECTRICAL DIAGNOSTICS
// ========================================

void test_low_charging_voltage() {
    telemetry.controlModuleVoltage.value = 11.4f;

    runFor(WARNING_MS + 30);

    TEST_ASSERT_TRUE(
        Diagnostics::isFaultActive(
            FaultCode::LowChargingVoltage
        )
    );

    assertSeverity(Severity::Warning);
}

void test_high_charging_voltage() {
    telemetry.controlModuleVoltage.value = 15.5f;

    runFor(WARNING_MS + 30);

    TEST_ASSERT_TRUE(
        Diagnostics::isFaultActive(
            FaultCode::HighChargingVoltage
        )
    );

    assertSeverity(Severity::Warning);
}

void test_critical_high_voltage() {
    telemetry.controlModuleVoltage.value = 16.2f;

    runFor(CRITICAL_MS + 30);

    TEST_ASSERT_TRUE(
        Diagnostics::isFaultActive(
            FaultCode::HighChargingVoltage
        )
    );

    assertSeverity(Severity::Critical);
}

void test_adapter_voltage_fallback() {
    telemetry.controlModuleVoltage.status =
        SensorStatus::Unavailable;

    telemetry.adapterVoltage.value = 11.4f;

    runFor(WARNING_MS + 30);

    TEST_ASSERT_TRUE(
        Diagnostics::isFaultActive(
            FaultCode::LowChargingVoltage
        )
    );
}

void test_ecu_voltage_priority() {
    telemetry.controlModuleVoltage.value = 14.2f;
    telemetry.adapterVoltage.value = 11.4f;

    runFor(WARNING_MS + 30);

    TEST_ASSERT_FALSE(
        Diagnostics::isFaultActive(
            FaultCode::LowChargingVoltage
        )
    );
}

void test_missing_voltage_data() {
    telemetry.controlModuleVoltage.status =
        SensorStatus::Unavailable;

    telemetry.adapterVoltage.status =
        SensorStatus::Unavailable;

    runFor(WARNING_MS + 30);

    TEST_ASSERT_FALSE(
        Diagnostics::isFaultActive(
            FaultCode::LowChargingVoltage
        )
    );

    TEST_ASSERT_FALSE(
        Diagnostics::isFaultActive(
            FaultCode::HighChargingVoltage
        )
    );
}

// ========================================
// ENGINE PERFORMANCE
// ========================================

void test_excessive_rpm() {
    telemetry.engineRpm.value = 6200.0f;

    runFor(WARNING_MS + 30);

    TEST_ASSERT_TRUE(
        Diagnostics::isFaultActive(
            FaultCode::ExcessiveRPM
        )
    );

    assertSeverity(Severity::Advisory);
}

void test_sustained_high_load() {
    telemetry.engineLoadPct.value = 98.0f;

    runFor(HIGH_LOAD_MS + 30);

    TEST_ASSERT_TRUE(
        Diagnostics::isFaultActive(
            FaultCode::SustainedHighLoad
        )
    );

    assertSeverity(Severity::Advisory);
}

void test_brief_high_load() {
    telemetry.engineLoadPct.value = 98.0f;

    evaluate();

    telemetry.engineLoadPct.value = 40.0f;

    runFor(HIGH_LOAD_MS + 30);

    TEST_ASSERT_FALSE(
        Diagnostics::isFaultActive(
            FaultCode::SustainedHighLoad
        )
    );
}

// ========================================
// FUEL SYSTEM
// ========================================

void test_positive_fuel_trim() {
    telemetry.shortTermFuelTrimPct.value = 15.0f;
    telemetry.longTermFuelTrimPct.value = 12.0f;

    runFor(FUEL_TRIM_MS + 30);

    TEST_ASSERT_TRUE(
        Diagnostics::isFaultActive(
            FaultCode::LeanFuelMixture
        )
    );

    assertSeverity(Severity::Warning);
}

void test_negative_fuel_trim() {
    telemetry.shortTermFuelTrimPct.value = -15.0f;
    telemetry.longTermFuelTrimPct.value = -12.0f;

    runFor(FUEL_TRIM_MS + 30);

    TEST_ASSERT_TRUE(
        Diagnostics::isFaultActive(
            FaultCode::RichFuelMixture
        )
    );

    assertSeverity(Severity::Warning);
}

void test_open_loop_fuel_trim_ignored() {
    telemetry.fuelSystemStatus.value = 256.0f;
    telemetry.shortTermFuelTrimPct.value = 25.0f;
    telemetry.longTermFuelTrimPct.value = 20.0f;

    runFor(FUEL_TRIM_MS + 30);

    TEST_ASSERT_FALSE(
        Diagnostics::isFaultActive(
            FaultCode::LeanFuelMixture
        )
    );
}

void test_missing_fuel_trim() {
    telemetry.shortTermFuelTrimPct.status =
        SensorStatus::Unavailable;

    telemetry.longTermFuelTrimPct.value = 30.0f;

    runFor(FUEL_TRIM_MS + 30);

    TEST_ASSERT_FALSE(
        Diagnostics::isFaultActive(
            FaultCode::LeanFuelMixture
        )
    );
}

void test_fuel_pressure_rule_reserved() {
    telemetry.fuelRailGaugePressureKpa.update(
        10.0f,
        millis()
    );

    telemetry.fuelRailAbsolutePressureKpa.update(
        20.0f,
        millis()
    );

    runFor(WARNING_MS + 30);

    TEST_ASSERT_FALSE(
        Diagnostics::isFaultActive(
            FaultCode::FuelPressureAnomaly
        )
    );
}

// ========================================
// SENSOR VALIDITY
// ========================================

void test_unavailable_sensor() {
    telemetry.coolantTempF.status =
        SensorStatus::Unavailable;

    runFor(WARNING_MS + 30);

    TEST_ASSERT_TRUE(
        Diagnostics::isFaultActive(
            FaultCode::SensorUnavailable
        )
    );

    assertSeverity(Severity::Advisory);
}

void test_invalid_sensor() {
    telemetry.engineRpm.update(NAN, millis());

    runFor(WARNING_MS + 30);

    TEST_ASSERT_TRUE(
        Diagnostics::isFaultActive(
            FaultCode::SensorUnavailable
        )
    );
}

void test_unsupported_sensor_not_fault() {
    telemetry.coolantTempF.status =
        SensorStatus::Unsupported;

    runFor(WARNING_MS + 30);

    TEST_ASSERT_FALSE(
        Diagnostics::isFaultActive(
            FaultCode::SensorUnavailable
        )
    );
}

void test_stale_sensor() {
    telemetry.speedMph.status =
        SensorStatus::Stale;

    runFor(WARNING_MS + 30);

    TEST_ASSERT_TRUE(
        Diagnostics::isFaultActive(
            FaultCode::StaleTelemetry
        )
    );

    assertSeverity(Severity::Warning);
}

void test_expired_sensor_timestamp() {
    uint32_t now = millis();

    telemetry.speedMph.timestampMs =
        now - config.sensorMaxAgeMs - 100;

    // Bypass evaluate() to prevent timestamp refresh.

    Diagnostics::update(telemetry, true);

    delay(WARNING_MS + 30);

    Diagnostics::update(telemetry, true);

    TEST_ASSERT_TRUE(
        Diagnostics::isFaultActive(
            FaultCode::StaleTelemetry
        )
    );
}

// ========================================
// COMMUNICATION
// ========================================

void test_communication_failure() {
    communicationReady = false;

    runFor(WARNING_MS + 30);

    TEST_ASSERT_TRUE(
        Diagnostics::isFaultActive(
            FaultCode::CommunicationFailure
        )
    );

    assertSeverity(Severity::Warning);
}

void test_initial_disconnection_ignored() {
    Diagnostics::reset();

    communicationReady = false;

    runFor(WARNING_MS + 30);

    TEST_ASSERT_FALSE(
        Diagnostics::isFaultActive(
            FaultCode::CommunicationFailure
        )
    );
}

void test_communication_recovery() {
    communicationReady = false;

    runFor(WARNING_MS + 30);

    TEST_ASSERT_TRUE(
        Diagnostics::isFaultActive(
            FaultCode::CommunicationFailure
        )
    );

    communicationReady = true;

    runFor(RECOVERY_MS + 30);

    TEST_ASSERT_FALSE(
        Diagnostics::isFaultActive(
            FaultCode::CommunicationFailure
        )
    );
}

// ========================================
// ECU DIAGNOSTICS
// ========================================

void test_check_engine_light() {
    telemetry.malfunctionIndicator.value = 1.0f;

    evaluate();

    TEST_ASSERT_TRUE(
        Diagnostics::isFaultActive(
            FaultCode::CheckEngineLight
        )
    );

    assertSeverity(Severity::Warning);
}

void test_check_engine_light_recovery() {
    telemetry.malfunctionIndicator.value = 1.0f;

    evaluate();

    telemetry.malfunctionIndicator.value = 0.0f;

    runFor(RECOVERY_MS + 30);

    TEST_ASSERT_FALSE(
        Diagnostics::isFaultActive(
            FaultCode::CheckEngineLight
        )
    );
}

// ========================================
// FAULT LIFECYCLE
// ========================================

void test_fault_recovering_state() {
    telemetry.coolantTempF.value = 235.0f;

    runFor(WARNING_MS + 30);

    telemetry.coolantTempF.value = 194.0f;

    evaluate();

    assertFaultState(
        FaultCode::EngineOverheating,
        FaultState::Recovering
    );

    TEST_ASSERT_TRUE(
        Diagnostics::hasActiveFaults()
    );
}

void test_fault_complete_recovery() {
    telemetry.coolantTempF.value = 235.0f;

    runFor(WARNING_MS + 30);

    telemetry.coolantTempF.value = 194.0f;

    runFor(RECOVERY_MS + 30);

    assertFaultState(
        FaultCode::EngineOverheating,
        FaultState::Inactive
    );

    assertSeverity(Severity::Normal);
}

void test_recovery_interrupted() {
    telemetry.coolantTempF.value = 235.0f;

    runFor(WARNING_MS + 30);

    telemetry.coolantTempF.value = 194.0f;

    evaluate();

    telemetry.coolantTempF.value = 235.0f;

    evaluate();

    assertFaultState(
        FaultCode::EngineOverheating,
        FaultState::Active
    );
}

void test_missing_data_cannot_resolve_fault() {
    telemetry.coolantTempF.value = 260.0f;

    runFor(CRITICAL_MS + 30);

    telemetry.coolantTempF.status =
        SensorStatus::Unavailable;

    runFor(RECOVERY_MS + 30);

    TEST_ASSERT_TRUE(
        Diagnostics::isFaultActive(
            FaultCode::EngineOverheating
        )
    );

    assertSeverity(Severity::Critical);
}

void test_unknown_data_interrupts_recovery() {
    telemetry.coolantTempF.value = 235.0f;

    runFor(WARNING_MS + 30);

    telemetry.coolantTempF.value = 194.0f;

    evaluate();

    telemetry.coolantTempF.status =
        SensorStatus::Unavailable;

    evaluate();

    assertFaultState(
        FaultCode::EngineOverheating,
        FaultState::Active
    );
}

void test_severity_escalation() {
    telemetry.coolantTempF.value = 235.0f;

    runFor(WARNING_MS + 30);

    assertSeverity(Severity::Warning);

    telemetry.coolantTempF.value = 260.0f;

    runFor(CRITICAL_MS + 30);

    assertSeverity(Severity::Critical);
}

void test_critical_severity_retained() {
    telemetry.coolantTempF.value = 260.0f;

    runFor(CRITICAL_MS + 30);

    telemetry.coolantTempF.value = 235.0f;

    runFor(WARNING_MS + 30);

    assertSeverity(Severity::Critical);
}

void test_multiple_faults() {
    telemetry.coolantTempF.value = 260.0f;
    telemetry.controlModuleVoltage.value = 11.4f;
    telemetry.engineRpm.value = 6200.0f;

    runFor(WARNING_MS + 30);

    TEST_ASSERT_EQUAL_UINT8(
        3,
        Diagnostics::getActiveFaultCount()
    );

    assertSeverity(Severity::Critical);
}

void test_highest_priority_fault() {
    telemetry.coolantTempF.value = 260.0f;
    telemetry.controlModuleVoltage.value = 11.4f;

    runFor(WARNING_MS + 30);

    const DiagnosticEvent* event =
        Diagnostics::getHighestPriorityFault();

    TEST_ASSERT_NOT_NULL(event);

    TEST_ASSERT_EQUAL_INT(
        static_cast<int>(FaultCode::EngineOverheating),
        static_cast<int>(event->code)
    );
}

// ========================================
// SOURCE ISOLATION
// ========================================

void test_source_change_clears_faults() {
    telemetry.coolantTempF.value = 260.0f;

    runFor(CRITICAL_MS + 30);

    TEST_ASSERT_TRUE(
        Diagnostics::hasCriticalFaults()
    );

    setNormalTelemetry();

    telemetry.source = DataSource::Simulation;

    evaluate();

    TEST_ASSERT_FALSE(
        Diagnostics::hasActiveFaults()
    );
}

void test_vehicle_source_rejected() {
    telemetry.source = DataSource::Vehicle;
    telemetry.coolantTempF.value = 260.0f;

    runFor(CRITICAL_MS + 30);

    TEST_ASSERT_FALSE(
        Diagnostics::hasActiveFaults()
    );
}

void test_unknown_source_rejected() {
    telemetry.source = DataSource::Unknown;
    telemetry.coolantTempF.value = 260.0f;

    runFor(CRITICAL_MS + 30);

    TEST_ASSERT_FALSE(
        Diagnostics::hasActiveFaults()
    );
}

void test_simulation_without_communication() {
    telemetry.source = DataSource::Simulation;

    communicationReady = false;

    runFor(WARNING_MS + 30);

    TEST_ASSERT_FALSE(
        Diagnostics::isFaultActive(
            FaultCode::CommunicationFailure
        )
    );
}

// ========================================
// STATISTICS AND EVENTS
// ========================================

void test_fault_event_notification() {
    Diagnostics::acknowledgeEvents();

    telemetry.coolantTempF.value = 260.0f;

    runFor(CRITICAL_MS + 30);

    TEST_ASSERT_TRUE(
        Diagnostics::hasNewEvent()
    );

    Diagnostics::acknowledgeEvents();

    TEST_ASSERT_FALSE(
        Diagnostics::hasNewEvent()
    );
}

void test_fault_detection_statistics() {
    telemetry.coolantTempF.value = 235.0f;

    runFor(WARNING_MS + 30);

    const Statistics& stats =
        Diagnostics::getStatistics();

    TEST_ASSERT_EQUAL_UINT32(
        1,
        stats.faultsDetected
    );

    TEST_ASSERT_EQUAL_UINT32(
        1,
        stats.warningEvents
    );
}

void test_fault_resolution_statistics() {
    telemetry.coolantTempF.value = 235.0f;

    runFor(WARNING_MS + 30);

    telemetry.coolantTempF.value = 194.0f;

    runFor(RECOVERY_MS + 30);

    TEST_ASSERT_EQUAL_UINT32(
        1,
        Diagnostics::getStatistics().faultsResolved
    );
}

void test_fault_occurrence_count() {
    telemetry.coolantTempF.value = 235.0f;

    runFor(WARNING_MS + 30);

    telemetry.coolantTempF.value = 194.0f;

    runFor(RECOVERY_MS + 30);

    telemetry.coolantTempF.value = 235.0f;

    runFor(WARNING_MS + 30);

    const DiagnosticEvent* event =
        Diagnostics::getFault(
            FaultCode::EngineOverheating
        );

    TEST_ASSERT_NOT_NULL(event);

    TEST_ASSERT_EQUAL_UINT32(
        2,
        event->occurrenceCount
    );
}

void test_reset_statistics() {
    telemetry.coolantTempF.value = 235.0f;

    runFor(WARNING_MS + 30);

    Diagnostics::resetStatistics();

    TEST_ASSERT_EQUAL_UINT32(
        0,
        Diagnostics::getStatistics().faultsDetected
    );

    TEST_ASSERT_TRUE(
        Diagnostics::isFaultActive(
            FaultCode::EngineOverheating
        )
    );
}

void test_configuration_change_resets_faults() {
    telemetry.coolantTempF.value = 235.0f;

    runFor(WARNING_MS + 30);

    DiagnosticConfig updated = config;

    updated.coolantWarningF = 240.0f;

    Diagnostics::setConfig(updated);

    TEST_ASSERT_FALSE(
        Diagnostics::hasActiveFaults()
    );

    TEST_ASSERT_FLOAT_WITHIN(
        0.01f,
        240.0f,
        Diagnostics::getConfig().coolantWarningF
    );
}

void test_invalid_fault_code() {
    TEST_ASSERT_NULL(
        Diagnostics::getFault(FaultCode::None)
    );

    TEST_ASSERT_NULL(
        Diagnostics::getFault(FaultCode::Count)
    );

    TEST_ASSERT_NULL(
        Diagnostics::getFault(
            static_cast<FaultCode>(255)
        )
    );
}

// ========================================
// NEW EVENT QUEUE TESTS
// ========================================

// TEST 1: Empty queue behavior.

void test_event_queue_initially_empty() {
    EventRecord record;

    TEST_ASSERT_FALSE(
        Diagnostics::hasQueuedEvents()
    );

    assertQueueDepth(0);

    TEST_ASSERT_EQUAL_UINT16(
        EVENT_QUEUE_CAPACITY,
        Diagnostics::getEventQueueCapacity()
    );

    TEST_ASSERT_EQUAL_UINT16(
        64,
        Diagnostics::getEventQueueCapacity()
    );

    TEST_ASSERT_FALSE(
        Diagnostics::peekEvent(record)
    );

    TEST_ASSERT_FALSE(
        Diagnostics::popEvent(record)
    );

    TEST_ASSERT_EQUAL_UINT32(
        0,
        Diagnostics::getStatistics().eventsGenerated
    );

    TEST_ASSERT_EQUAL_UINT32(
        0,
        Diagnostics::getStatistics().eventsConsumed
    );
}

// TEST 2: Activation record contents.

void test_event_activation_record() {
    telemetry.coolantTempF.value = 235.0f;

    runFor(WARNING_MS + 30);

    assertQueueDepth(1);

    EventRecord record;

    TEST_ASSERT_TRUE(
        Diagnostics::peekEvent(record)
    );

    TEST_ASSERT_EQUAL_UINT32(
        1,
        record.eventID
    );

    assertEventType(
        record,
        EventType::Activated
    );

    assertEventFault(
        record,
        FaultCode::EngineOverheating
    );

    assertEventSeverity(
        record,
        Severity::Warning
    );

    assertEventState(
        record,
        FaultState::Active
    );

    assertPreviousState(
        record,
        FaultState::Pending
    );

    assertPreviousSeverity(
        record,
        Severity::Normal
    );

    assertEventSource(
        record,
        DataSource::Emulator
    );

    TEST_ASSERT_EQUAL_UINT32(
        0,
        record.activeDurationMs
    );

    TEST_ASSERT_TRUE(
        record.transitionValueValid
    );

    TEST_ASSERT_FLOAT_WITHIN(
        0.01f,
        235.0f,
        record.transitionValue
    );

    TEST_ASSERT_FLOAT_WITHIN(
        0.01f,
        config.coolantWarningF,
        record.fault.thresholdValue
    );

    TEST_ASSERT_EQUAL_UINT32(
        record.timestampMs,
        record.fault.activatedMs
    );

    TEST_ASSERT_EQUAL_UINT32(
        1,
        record.fault.occurrenceCount
    );

    TEST_ASSERT_EQUAL_STRING(
        "HIGH COOLANT TEMP",
        record.fault.title
    );
}

// TEST 3: Severity escalation record.

void test_event_escalation_record() {
    telemetry.coolantTempF.value = 235.0f;

    runFor(WARNING_MS + 30);

    telemetry.coolantTempF.value = 260.0f;

    runFor(CRITICAL_MS + 30);

    assertQueueDepth(2);

    EventRecord activation;
    EventRecord escalation;

    TEST_ASSERT_TRUE(
        Diagnostics::popEvent(activation)
    );

    TEST_ASSERT_TRUE(
        Diagnostics::popEvent(escalation)
    );

    assertEventType(
        escalation,
        EventType::Escalated
    );

    assertPreviousSeverity(
        escalation,
        Severity::Warning
    );

    assertEventSeverity(
        escalation,
        Severity::Critical
    );

    assertPreviousState(
        escalation,
        FaultState::Active
    );

    assertEventState(
        escalation,
        FaultState::Active
    );

    TEST_ASSERT_EQUAL_UINT32(
        activation.eventID + 1,
        escalation.eventID
    );

    TEST_ASSERT_EQUAL_UINT32(
        activation.fault.activatedMs,
        escalation.fault.activatedMs
    );

    TEST_ASSERT_TRUE(
        escalation.activeDurationMs >= CRITICAL_MS
    );

    TEST_ASSERT_TRUE(
        escalation.transitionValueValid
    );

    TEST_ASSERT_FLOAT_WITHIN(
        0.01f,
        260.0f,
        escalation.transitionValue
    );
}

// TEST 4: Recovery-started record.

void test_event_recovery_started_record() {
    telemetry.coolantTempF.value = 235.0f;

    runFor(WARNING_MS + 30);

    telemetry.coolantTempF.value = 194.0f;

    evaluate();

    assertQueueDepth(2);

    EventRecord activation;
    EventRecord recovery;

    TEST_ASSERT_TRUE(
        Diagnostics::popEvent(activation)
    );

    TEST_ASSERT_TRUE(
        Diagnostics::popEvent(recovery)
    );

    assertEventType(
        recovery,
        EventType::RecoveryStarted
    );

    assertPreviousState(
        recovery,
        FaultState::Active
    );

    assertEventState(
        recovery,
        FaultState::Recovering
    );

    TEST_ASSERT_TRUE(
        recovery.transitionValueValid
    );

    // Last abnormal measurement remains 235 F.

    TEST_ASSERT_FLOAT_WITHIN(
        0.01f,
        235.0f,
        recovery.fault.measuredValue
    );

    // Recovery was triggered by 194 F.

    TEST_ASSERT_FLOAT_WITHIN(
        0.01f,
        194.0f,
        recovery.transitionValue
    );
}

// TEST 5: Recovery interruption by abnormal data.

void test_event_recovery_interrupted_record() {
    telemetry.coolantTempF.value = 235.0f;

    runFor(WARNING_MS + 30);

    telemetry.coolantTempF.value = 194.0f;

    evaluate();

    telemetry.coolantTempF.value = 238.0f;

    evaluate();

    assertQueueDepth(3);

    EventRecord record;

    TEST_ASSERT_TRUE(
        Diagnostics::popEvent(record)
    );

    TEST_ASSERT_TRUE(
        Diagnostics::popEvent(record)
    );

    TEST_ASSERT_TRUE(
        Diagnostics::popEvent(record)
    );

    assertEventType(
        record,
        EventType::RecoveryInterrupted
    );

    assertPreviousState(
        record,
        FaultState::Recovering
    );

    assertEventState(
        record,
        FaultState::Active
    );

    TEST_ASSERT_TRUE(
        record.transitionValueValid
    );

    TEST_ASSERT_FLOAT_WITHIN(
        0.01f,
        238.0f,
        record.transitionValue
    );
}

// TEST 6: Recovery interruption by missing data.

void test_event_unknown_recovery_interruption() {
    telemetry.coolantTempF.value = 235.0f;

    runFor(WARNING_MS + 30);

    telemetry.coolantTempF.value = 194.0f;

    evaluate();

    telemetry.coolantTempF.status =
        SensorStatus::Unavailable;

    evaluate();

    assertQueueDepth(3);

    EventRecord record;

    TEST_ASSERT_TRUE(
        Diagnostics::popEvent(record)
    );

    TEST_ASSERT_TRUE(
        Diagnostics::popEvent(record)
    );

    TEST_ASSERT_TRUE(
        Diagnostics::popEvent(record)
    );

    assertEventType(
        record,
        EventType::RecoveryInterrupted
    );

    assertEventFault(
        record,
        FaultCode::EngineOverheating
    );

    TEST_ASSERT_FALSE(
        record.transitionValueValid
    );

    TEST_ASSERT_TRUE(
        isnan(record.transitionValue)
    );

    assertEventState(
        record,
        FaultState::Active
    );
}

// TEST 7: Resolved event retains historical data.

void test_event_resolved_record() {
    telemetry.coolantTempF.value = 235.0f;

    runFor(WARNING_MS + 30);

    telemetry.coolantTempF.value = 194.0f;

    runFor(RECOVERY_MS + 30);

    assertQueueDepth(3);

    EventRecord activation;
    EventRecord recovery;
    EventRecord resolved;

    TEST_ASSERT_TRUE(
        Diagnostics::popEvent(activation)
    );

    TEST_ASSERT_TRUE(
        Diagnostics::popEvent(recovery)
    );

    TEST_ASSERT_TRUE(
        Diagnostics::popEvent(resolved)
    );

    assertEventType(
        resolved,
        EventType::Resolved
    );

    assertEventState(
        resolved,
        FaultState::Inactive
    );

    assertPreviousState(
        resolved,
        FaultState::Recovering
    );

    assertEventSeverity(
        resolved,
        Severity::Warning
    );

    TEST_ASSERT_TRUE(
        resolved.transitionValueValid
    );

    TEST_ASSERT_FLOAT_WITHIN(
        0.01f,
        194.0f,
        resolved.transitionValue
    );

    TEST_ASSERT_FLOAT_WITHIN(
        0.01f,
        235.0f,
        resolved.fault.measuredValue
    );

    TEST_ASSERT_EQUAL_UINT32(
        resolved.timestampMs -
            activation.fault.activatedMs,
        resolved.activeDurationMs
    );

    TEST_ASSERT_TRUE(
        resolved.activeDurationMs >= RECOVERY_MS
    );

    TEST_ASSERT_FALSE(
        Diagnostics::hasActiveFaults()
    );

    assertQueueDepth(0);
}

// TEST 8: FIFO ordering and sequential IDs.

void test_event_fifo_ordering() {
    telemetry.coolantTempF.value = 235.0f;

    runFor(WARNING_MS + 30);

    telemetry.controlModuleVoltage.value = 11.4f;

    runFor(WARNING_MS + 30);

    telemetry.malfunctionIndicator.value = 1.0f;

    evaluate();

    assertQueueDepth(3);

    EventRecord first;
    EventRecord second;
    EventRecord third;

    TEST_ASSERT_TRUE(
        Diagnostics::popEvent(first)
    );

    TEST_ASSERT_TRUE(
        Diagnostics::popEvent(second)
    );

    TEST_ASSERT_TRUE(
        Diagnostics::popEvent(third)
    );

    assertEventFault(
        first,
        FaultCode::EngineOverheating
    );

    assertEventFault(
        second,
        FaultCode::LowChargingVoltage
    );

    assertEventFault(
        third,
        FaultCode::CheckEngineLight
    );

    TEST_ASSERT_EQUAL_UINT32(1, first.eventID);
    TEST_ASSERT_EQUAL_UINT32(2, second.eventID);
    TEST_ASSERT_EQUAL_UINT32(3, third.eventID);

    TEST_ASSERT_FALSE(
        Diagnostics::hasQueuedEvents()
    );
}

// TEST 9: Peek must not consume an event.

void test_event_peek_non_destructive() {
    generateMilActivation();

    EventRecord first;
    EventRecord second;
    EventRecord consumed;

    TEST_ASSERT_TRUE(
        Diagnostics::peekEvent(first)
    );

    TEST_ASSERT_TRUE(
        Diagnostics::peekEvent(second)
    );

    TEST_ASSERT_EQUAL_UINT32(
        first.eventID,
        second.eventID
    );

    assertQueueDepth(1);

    TEST_ASSERT_EQUAL_UINT32(
        0,
        Diagnostics::getStatistics().eventsConsumed
    );

    TEST_ASSERT_TRUE(
        Diagnostics::popEvent(consumed)
    );

    TEST_ASSERT_EQUAL_UINT32(
        first.eventID,
        consumed.eventID
    );

    TEST_ASSERT_EQUAL_UINT32(
        1,
        Diagnostics::getStatistics().eventsConsumed
    );

    assertQueueDepth(0);
}

// TEST 10: Historical snapshot independence.

void test_event_snapshot_integrity() {
    telemetry.coolantTempF.value = 235.0f;

    runFor(WARNING_MS + 30);

    telemetry.coolantTempF.value = 260.0f;

    runFor(CRITICAL_MS + 30);

    EventRecord original;
    EventRecord escalated;

    TEST_ASSERT_TRUE(
        Diagnostics::popEvent(original)
    );

    TEST_ASSERT_TRUE(
        Diagnostics::popEvent(escalated)
    );

    assertEventSeverity(
        original,
        Severity::Warning
    );

    assertEventSeverity(
        escalated,
        Severity::Critical
    );

    TEST_ASSERT_FLOAT_WITHIN(
        0.01f,
        235.0f,
        original.fault.measuredValue
    );

    TEST_ASSERT_FLOAT_WITHIN(
        0.01f,
        260.0f,
        escalated.fault.measuredValue
    );

    Diagnostics::reset();

    TEST_ASSERT_FLOAT_WITHIN(
        0.01f,
        235.0f,
        original.fault.measuredValue
    );

    TEST_ASSERT_EQUAL_STRING(
        "HIGH COOLANT TEMP",
        original.fault.title
    );
}

// TEST 11: Ordinary resets preserve the queue.

void test_event_queue_survives_reset() {
    generateMilActivation();

    assertQueueDepth(1);

    Diagnostics::reset();

    assertQueueDepth(1);

    TEST_ASSERT_FALSE(
        Diagnostics::hasActiveFaults()
    );

    TEST_ASSERT_EQUAL_UINT32(
        1,
        Diagnostics::getStatistics().eventsGenerated
    );

    generateMilActivation();

    assertQueueDepth(2);

    EventRecord first;
    EventRecord second;

    TEST_ASSERT_TRUE(
        Diagnostics::popEvent(first)
    );

    TEST_ASSERT_TRUE(
        Diagnostics::popEvent(second)
    );

    TEST_ASSERT_EQUAL_UINT32(
        1,
        first.eventID
    );

    TEST_ASSERT_EQUAL_UINT32(
        2,
        second.eventID
    );
}

// TEST 12: Source changes preserve event identity.

void test_event_queue_survives_source_change() {
    generateMilActivation();

    setNormalTelemetry();

    telemetry.source = DataSource::Simulation;

    evaluate();

    TEST_ASSERT_FALSE(
        Diagnostics::hasActiveFaults()
    );

    assertQueueDepth(1);

    telemetry.malfunctionIndicator.value = 1.0f;

    evaluate();

    assertQueueDepth(2);

    EventRecord emulator;
    EventRecord simulation;

    TEST_ASSERT_TRUE(
        Diagnostics::popEvent(emulator)
    );

    TEST_ASSERT_TRUE(
        Diagnostics::popEvent(simulation)
    );

    assertEventSource(
        emulator,
        DataSource::Emulator
    );

    assertEventSource(
        simulation,
        DataSource::Simulation
    );

    TEST_ASSERT_EQUAL_UINT32(
        emulator.eventID + 1,
        simulation.eventID
    );
}

// TEST 13: Overflow preserves existing records.

void test_event_queue_overflow() {
    uint16_t capacity =
        Diagnostics::getEventQueueCapacity();

    for (uint16_t i = 0; i < capacity; i++) {
        generateMilActivation();
    }

    assertQueueDepth(capacity);

    // These events must be rejected.

    generateMilActivation();
    generateMilActivation();
    generateMilActivation();

    assertQueueDepth(capacity);

    const Statistics& stats =
        Diagnostics::getStatistics();

    TEST_ASSERT_EQUAL_UINT32(
        capacity + 3,
        stats.eventsGenerated
    );

    TEST_ASSERT_EQUAL_UINT32(
        capacity,
        stats.eventsQueued
    );

    TEST_ASSERT_EQUAL_UINT32(
        3,
        stats.eventsDropped
    );

    TEST_ASSERT_EQUAL_UINT16(
        capacity,
        stats.peakQueueDepth
    );

    EventRecord record;

    // All original records must remain intact.

    for (uint32_t id = 1; id <= capacity; id++) {
        TEST_ASSERT_TRUE(
            Diagnostics::popEvent(record)
        );

        TEST_ASSERT_EQUAL_UINT32(
            id,
            record.eventID
        );
    }

    assertQueueDepth(0);

    // Dropped events still consume IDs.

    generateMilActivation();

    TEST_ASSERT_TRUE(
        Diagnostics::popEvent(record)
    );

    TEST_ASSERT_EQUAL_UINT32(
        capacity + 4,
        record.eventID
    );
}

// TEST 14: Circular buffer wraparound.

void test_event_queue_wraparound() {
    uint16_t capacity =
        Diagnostics::getEventQueueCapacity();

    uint16_t half = capacity / 2;

    for (uint16_t i = 0; i < capacity; i++) {
        generateMilActivation();
    }

    EventRecord record;

    // Advance the head into the middle.

    for (uint32_t id = 1; id <= half; id++) {
        TEST_ASSERT_TRUE(
            Diagnostics::popEvent(record)
        );

        TEST_ASSERT_EQUAL_UINT32(
            id,
            record.eventID
        );
    }

    assertQueueDepth(capacity - half);

    // Refill freed positions, wrapping the tail.

    for (uint16_t i = 0; i < half; i++) {
        generateMilActivation();
    }

    assertQueueDepth(capacity);

    // FIFO ordering must remain intact.

    for (
        uint32_t id = half + 1;
        id <= capacity + half;
        id++
    ) {
        TEST_ASSERT_TRUE(
            Diagnostics::popEvent(record)
        );

        TEST_ASSERT_EQUAL_UINT32(
            id,
            record.eventID
        );
    }

    assertQueueDepth(0);

    TEST_ASSERT_EQUAL_UINT32(
        0,
        Diagnostics::getStatistics().eventsDropped
    );

    TEST_ASSERT_EQUAL_UINT32(
        capacity + half,
        Diagnostics::getStatistics().eventsConsumed
    );
}

// TEST 15: Queue accounting and explicit discard.

void test_event_queue_accounting() {
    generateMilActivation();
    generateMilActivation();
    generateMilActivation();

    EventRecord record;

    TEST_ASSERT_TRUE(
        Diagnostics::popEvent(record)
    );

    assertQueueDepth(2);

    Diagnostics::clearEventQueue();

    assertQueueDepth(0);

    const Statistics& stats =
        Diagnostics::getStatistics();

    TEST_ASSERT_EQUAL_UINT32(
        3,
        stats.eventsGenerated
    );

    TEST_ASSERT_EQUAL_UINT32(
        3,
        stats.eventsQueued
    );

    TEST_ASSERT_EQUAL_UINT32(
        1,
        stats.eventsConsumed
    );

    TEST_ASSERT_EQUAL_UINT32(
        2,
        stats.eventsDiscarded
    );

    TEST_ASSERT_EQUAL_UINT32(
        0,
        stats.eventsDropped
    );

    TEST_ASSERT_EQUAL_UINT16(
        3,
        stats.peakQueueDepth
    );

    // Resetting rule statistics must preserve
    // queue accounting.

    Diagnostics::resetStatistics();

    TEST_ASSERT_EQUAL_UINT32(
        3,
        stats.eventsGenerated
    );

    TEST_ASSERT_EQUAL_UINT32(
        1,
        stats.eventsConsumed
    );

    TEST_ASSERT_EQUAL_UINT32(
        2,
        stats.eventsDiscarded
    );

    generateMilActivation();

    TEST_ASSERT_TRUE(
        Diagnostics::popEvent(record)
    );

    TEST_ASSERT_EQUAL_UINT32(
        4,
        record.eventID
    );

    TEST_ASSERT_EQUAL_UINT32(
        stats.eventsGenerated,
        stats.eventsQueued + stats.eventsDropped
    );

    TEST_ASSERT_EQUAL_UINT32(
        stats.eventsQueued,
        stats.eventsConsumed +
        stats.eventsDiscarded +
        Diagnostics::getPendingEventCount()
    );
}

// TEST 16: Notification acknowledgment must
// remain independent from queue consumption.

void test_event_acknowledgment_independence() {
    generateMilActivation();

    TEST_ASSERT_TRUE(
        Diagnostics::hasNewEvent()
    );

    assertQueueDepth(1);

    Diagnostics::acknowledgeEvents();

    TEST_ASSERT_FALSE(
        Diagnostics::hasNewEvent()
    );

    TEST_ASSERT_TRUE(
        Diagnostics::hasQueuedEvents()
    );

    assertQueueDepth(1);

    EventRecord record;

    TEST_ASSERT_TRUE(
        Diagnostics::popEvent(record)
    );

    assertQueueDepth(0);

    generateMilActivation();

    TEST_ASSERT_TRUE(
        Diagnostics::hasNewEvent()
    );

    TEST_ASSERT_TRUE(
        Diagnostics::popEvent(record)
    );

    // Consuming the historical record does not
    // acknowledge the legacy notification.

    TEST_ASSERT_TRUE(
        Diagnostics::hasNewEvent()
    );

    Diagnostics::acknowledgeEvents();

    TEST_ASSERT_FALSE(
        Diagnostics::hasNewEvent()
    );

    assertQueueDepth(0);
}

// ========================================

// ========================================
// SESSION ASSOCIATION TESTS
// ========================================

void test_session_id_capture() {

    Diagnostics::setSessionContext(
        42,
        DataSource::Emulator
    );

    telemetry.malfunctionIndicator.value = 1.0f;

    evaluate();

    EventRecord record;

    TEST_ASSERT_TRUE(
        Diagnostics::popEvent(record)
    );

    TEST_ASSERT_EQUAL_UINT32(
        42,
        record.associatedSessionID
    );

    assertEventSource(
        record,
        DataSource::Emulator
    );

    assertEventType(
        record,
        EventType::Activated
    );
}

void test_session_without_recording() {

    Diagnostics::setSessionContext(
        0,
        DataSource::Unknown
    );

    telemetry.malfunctionIndicator.value = 1.0f;

    evaluate();

    EventRecord record;

    TEST_ASSERT_TRUE(
        Diagnostics::popEvent(record)
    );

    TEST_ASSERT_EQUAL_UINT32(
        0,
        record.associatedSessionID
    );
}

void test_session_source_mismatch() {

    Diagnostics::setSessionContext(
        42,
        DataSource::Simulation
    );

    // Telemetry remains Emulator.

    telemetry.malfunctionIndicator.value = 1.0f;

    evaluate();

    EventRecord record;

    TEST_ASSERT_TRUE(
        Diagnostics::popEvent(record)
    );

    TEST_ASSERT_EQUAL_UINT32(
        0,
        record.associatedSessionID
    );

    assertEventSource(
        record,
        DataSource::Emulator
    );
}

void test_session_invalid_id() {

    Diagnostics::setSessionContext(
        100000,
        DataSource::Emulator
    );

    telemetry.malfunctionIndicator.value = 1.0f;

    evaluate();

    EventRecord record;

    TEST_ASSERT_TRUE(
        Diagnostics::popEvent(record)
    );

    TEST_ASSERT_EQUAL_UINT32(
        0,
        record.associatedSessionID
    );
}

void test_session_maximum_valid_id() {

    Diagnostics::setSessionContext(
        99999,
        DataSource::Emulator
    );

    telemetry.malfunctionIndicator.value = 1.0f;

    evaluate();

    EventRecord record;

    TEST_ASSERT_TRUE(
        Diagnostics::popEvent(record)
    );

    TEST_ASSERT_EQUAL_UINT32(
        99999,
        record.associatedSessionID
    );
}

void test_session_change_preserves_history() {

    Diagnostics::setSessionContext(
        10,
        DataSource::Emulator
    );

    telemetry.malfunctionIndicator.value = 1.0f;

    evaluate();

    Diagnostics::setSessionContext(
        20,
        DataSource::Emulator
    );

    telemetry.coolantTempF.value = 235.0f;

    runFor(WARNING_MS + 30);

    assertQueueDepth(2);

    EventRecord first;
    EventRecord second;

    TEST_ASSERT_TRUE(
        Diagnostics::popEvent(first)
    );

    TEST_ASSERT_TRUE(
        Diagnostics::popEvent(second)
    );

    TEST_ASSERT_EQUAL_UINT32(
        10,
        first.associatedSessionID
    );

    TEST_ASSERT_EQUAL_UINT32(
        20,
        second.associatedSessionID
    );

    assertEventFault(
        first,
        FaultCode::CheckEngineLight
    );

    assertEventFault(
        second,
        FaultCode::EngineOverheating
    );
}

void test_session_context_cleared_by_reset() {

    Diagnostics::setSessionContext(
        35,
        DataSource::Emulator
    );

    telemetry.malfunctionIndicator.value = 1.0f;

    evaluate();

    Diagnostics::reset();

    setNormalTelemetry();

    telemetry.malfunctionIndicator.value = 1.0f;

    evaluate();

    assertQueueDepth(2);

    EventRecord first;
    EventRecord second;

    TEST_ASSERT_TRUE(
        Diagnostics::popEvent(first)
    );

    TEST_ASSERT_TRUE(
        Diagnostics::popEvent(second)
    );

    TEST_ASSERT_EQUAL_UINT32(
        35,
        first.associatedSessionID
    );

    TEST_ASSERT_EQUAL_UINT32(
        0,
        second.associatedSessionID
    );
}

void test_session_fault_lifecycle_across_sessions() {

    Diagnostics::setSessionContext(
        101,
        DataSource::Emulator
    );

    telemetry.malfunctionIndicator.value = 1.0f;

    evaluate();

    // A different recording session begins
    // before the fault recovers.

    Diagnostics::setSessionContext(
        102,
        DataSource::Emulator
    );

    telemetry.malfunctionIndicator.value = 0.0f;

    runFor(RECOVERY_MS + 30);

    assertQueueDepth(3);

    EventRecord activation;
    EventRecord recovery;
    EventRecord resolution;

    TEST_ASSERT_TRUE(
        Diagnostics::popEvent(activation)
    );

    TEST_ASSERT_TRUE(
        Diagnostics::popEvent(recovery)
    );

    TEST_ASSERT_TRUE(
        Diagnostics::popEvent(resolution)
    );

    assertEventType(
        activation,
        EventType::Activated
    );

    assertEventType(
        recovery,
        EventType::RecoveryStarted
    );

    assertEventType(
        resolution,
        EventType::Resolved
    );

    TEST_ASSERT_EQUAL_UINT32(
        101,
        activation.associatedSessionID
    );

    TEST_ASSERT_EQUAL_UINT32(
        102,
        recovery.associatedSessionID
    );

    TEST_ASSERT_EQUAL_UINT32(
        102,
        resolution.associatedSessionID
    );

    TEST_ASSERT_EQUAL_UINT32(
        activation.fault.activatedMs,
        resolution.fault.activatedMs
    );
}

void test_session_recording_stopped_during_fault() {

    Diagnostics::setSessionContext(
        55,
        DataSource::Emulator
    );

    telemetry.malfunctionIndicator.value = 1.0f;

    evaluate();

    // Recording stops while diagnostics continue.

    Diagnostics::setSessionContext(
        0,
        DataSource::Unknown
    );

    telemetry.malfunctionIndicator.value = 0.0f;

    runFor(RECOVERY_MS + 30);

    assertQueueDepth(3);

    EventRecord activation;
    EventRecord recovery;
    EventRecord resolution;

    TEST_ASSERT_TRUE(
        Diagnostics::popEvent(activation)
    );

    TEST_ASSERT_TRUE(
        Diagnostics::popEvent(recovery)
    );

    TEST_ASSERT_TRUE(
        Diagnostics::popEvent(resolution)
    );

    TEST_ASSERT_EQUAL_UINT32(
        55,
        activation.associatedSessionID
    );

    TEST_ASSERT_EQUAL_UINT32(
        0,
        recovery.associatedSessionID
    );

    TEST_ASSERT_EQUAL_UINT32(
        0,
        resolution.associatedSessionID
    );
}

void test_session_snapshot_immutability() {

    Diagnostics::setSessionContext(
        77,
        DataSource::Emulator
    );

    telemetry.malfunctionIndicator.value = 1.0f;

    evaluate();

    EventRecord before;
    EventRecord after;

    TEST_ASSERT_TRUE(
        Diagnostics::peekEvent(before)
    );

    Diagnostics::setSessionContext(
        88,
        DataSource::Emulator
    );

    Diagnostics::reset();

    TEST_ASSERT_TRUE(
        Diagnostics::peekEvent(after)
    );

    TEST_ASSERT_EQUAL_UINT32(
        before.eventID,
        after.eventID
    );

    TEST_ASSERT_EQUAL_UINT32(
        77,
        before.associatedSessionID
    );

    TEST_ASSERT_EQUAL_UINT32(
        77,
        after.associatedSessionID
    );

    assertQueueDepth(1);
}

void test_session_simulation_association() {

    telemetry.source = DataSource::Simulation;

    evaluate();

    Diagnostics::setSessionContext(
        64,
        DataSource::Simulation
    );

    telemetry.malfunctionIndicator.value = 1.0f;

    evaluate();

    EventRecord record;

    TEST_ASSERT_TRUE(
        Diagnostics::popEvent(record)
    );

    TEST_ASSERT_EQUAL_UINT32(
        64,
        record.associatedSessionID
    );

    assertEventSource(
        record,
        DataSource::Simulation
    );
}

void test_session_vehicle_context_rejected() {

    Diagnostics::setSessionContext(
        90,
        DataSource::Vehicle
    );

    telemetry.malfunctionIndicator.value = 1.0f;

    evaluate();

    EventRecord record;

    TEST_ASSERT_TRUE(
        Diagnostics::popEvent(record)
    );

    TEST_ASSERT_EQUAL_UINT32(
        0,
        record.associatedSessionID
    );
}

// TEST RUNNER
// ========================================

void setup() {
    Serial.begin(115200);

    delay(2000);

    UNITY_BEGIN();

    // Normal operation

    RUN_TEST(test_normal_telemetry);
    RUN_TEST(test_engine_off_low_voltage);
    RUN_TEST(test_normal_engine_warmup);

    // Thermal diagnostics

    RUN_TEST(test_overheating_pending);
    RUN_TEST(test_overheating_warning);
    RUN_TEST(test_critical_overheating);
    RUN_TEST(test_temperature_warning_boundary);
    RUN_TEST(test_temperature_critical_boundary);
    RUN_TEST(test_brief_temperature_spike);
    RUN_TEST(test_abnormal_warmup);

    // Electrical diagnostics

    RUN_TEST(test_low_charging_voltage);
    RUN_TEST(test_high_charging_voltage);
    RUN_TEST(test_critical_high_voltage);
    RUN_TEST(test_adapter_voltage_fallback);
    RUN_TEST(test_ecu_voltage_priority);
    RUN_TEST(test_missing_voltage_data);

    // Engine performance

    RUN_TEST(test_excessive_rpm);
    RUN_TEST(test_sustained_high_load);
    RUN_TEST(test_brief_high_load);

    // Fuel system

    RUN_TEST(test_positive_fuel_trim);
    RUN_TEST(test_negative_fuel_trim);
    RUN_TEST(test_open_loop_fuel_trim_ignored);
    RUN_TEST(test_missing_fuel_trim);
    RUN_TEST(test_fuel_pressure_rule_reserved);

    // Sensor validity

    RUN_TEST(test_unavailable_sensor);
    RUN_TEST(test_invalid_sensor);
    RUN_TEST(test_unsupported_sensor_not_fault);
    RUN_TEST(test_stale_sensor);
    RUN_TEST(test_expired_sensor_timestamp);

    // Communication

    RUN_TEST(test_communication_failure);
    RUN_TEST(test_initial_disconnection_ignored);
    RUN_TEST(test_communication_recovery);

    // ECU diagnostics

    RUN_TEST(test_check_engine_light);
    RUN_TEST(test_check_engine_light_recovery);

    // Fault lifecycle

    RUN_TEST(test_fault_recovering_state);
    RUN_TEST(test_fault_complete_recovery);
    RUN_TEST(test_recovery_interrupted);
    RUN_TEST(test_missing_data_cannot_resolve_fault);
    RUN_TEST(test_unknown_data_interrupts_recovery);
    RUN_TEST(test_severity_escalation);
    RUN_TEST(test_critical_severity_retained);
    RUN_TEST(test_multiple_faults);
    RUN_TEST(test_highest_priority_fault);

    // Source isolation

    RUN_TEST(test_source_change_clears_faults);
    RUN_TEST(test_vehicle_source_rejected);
    RUN_TEST(test_unknown_source_rejected);
    RUN_TEST(test_simulation_without_communication);

    // Statistics and events

    RUN_TEST(test_fault_event_notification);
    RUN_TEST(test_fault_detection_statistics);
    RUN_TEST(test_fault_resolution_statistics);
    RUN_TEST(test_fault_occurrence_count);
    RUN_TEST(test_reset_statistics);
    RUN_TEST(test_configuration_change_resets_faults);
    RUN_TEST(test_invalid_fault_code);

    // Event queue

    RUN_TEST(test_event_queue_initially_empty);
    RUN_TEST(test_event_activation_record);
    RUN_TEST(test_event_escalation_record);
    RUN_TEST(test_event_recovery_started_record);
    RUN_TEST(test_event_recovery_interrupted_record);
    RUN_TEST(test_event_unknown_recovery_interruption);
    RUN_TEST(test_event_resolved_record);
    RUN_TEST(test_event_fifo_ordering);
    RUN_TEST(test_event_peek_non_destructive);
    RUN_TEST(test_event_snapshot_integrity);
    RUN_TEST(test_event_queue_survives_reset);
    RUN_TEST(test_event_queue_survives_source_change);
    RUN_TEST(test_event_queue_overflow);
    RUN_TEST(test_event_queue_wraparound);
    RUN_TEST(test_event_queue_accounting);
    RUN_TEST(test_event_acknowledgment_independence);


    // Session association

    RUN_TEST(test_session_id_capture);
    RUN_TEST(test_session_without_recording);
    RUN_TEST(test_session_source_mismatch);
    RUN_TEST(test_session_invalid_id);
    RUN_TEST(test_session_maximum_valid_id);
    RUN_TEST(test_session_change_preserves_history);
    RUN_TEST(test_session_context_cleared_by_reset);
    RUN_TEST(test_session_fault_lifecycle_across_sessions);
    RUN_TEST(test_session_recording_stopped_during_fault);
    RUN_TEST(test_session_snapshot_immutability);
    RUN_TEST(test_session_simulation_association);
    RUN_TEST(test_session_vehicle_context_rejected);


    UNITY_END();
}

void loop() {
    delay(1000);
}
