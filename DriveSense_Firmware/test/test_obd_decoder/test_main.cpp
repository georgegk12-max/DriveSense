
#include <Arduino.h>
#include <unity.h>
#include "telemetry.h"
#include "obd_decoder.h"

Telemetry telemetry;

constexpr uint32_t TEST_TIME = 1000;

void setUp() {
    telemetry = Telemetry{};
}

void tearDown() {
}

void expectSuccess(
    uint8_t pid,
    const char* response,
    uint32_t timestamp = TEST_TIME
) {
    TEST_ASSERT_EQUAL_INT(
        static_cast<int>(OBD::DecodeResult::Success),
        static_cast<int>(
            OBD::decodeResponse(
                pid, response, telemetry, timestamp
            )
        )
    );
}

// ========================================
// ENGINE PERFORMANCE
// ========================================

void test_engine_rpm() {
    expectSuccess(0x0C, "41 0C 1F 40\r>");

    TEST_ASSERT_FLOAT_WITHIN(
        0.01f, 2000.0f, telemetry.engineRpm.value
    );

    TEST_ASSERT_TRUE(telemetry.engineRpm.isValid());
}

void test_vehicle_speed() {
    expectSuccess(0x0D, "41 0D 64\r>");

    TEST_ASSERT_FLOAT_WITHIN(
        0.01f, 62.1371f, telemetry.speedMph.value
    );
}

void test_engine_load() {
    expectSuccess(0x04, "41 04 80\r>");

    TEST_ASSERT_FLOAT_WITHIN(
        0.01f, 50.196f, telemetry.engineLoadPct.value
    );
}

void test_throttle_position() {
    expectSuccess(0x11, "41 11 FF\r>");

    TEST_ASSERT_EQUAL_FLOAT(
        100.0f, telemetry.throttlePositionPct.value
    );
}

void test_timing_advance() {
    expectSuccess(0x0E, "41 0E 99\r>");

    TEST_ASSERT_EQUAL_FLOAT(
        12.5f, telemetry.timingAdvanceDeg.value
    );
}

void test_engine_runtime() {
    expectSuccess(0x1F, "41 1F 01 2C\r>");

    TEST_ASSERT_EQUAL_FLOAT(
        300.0f, telemetry.engineRuntimeSec.value
    );
}

// ========================================
// TEMPERATURE
// ========================================

void test_coolant_temperature() {
    expectSuccess(0x05, "41 05 82\r>");

    TEST_ASSERT_FLOAT_WITHIN(
        0.01f, 194.0f, telemetry.coolantTempF.value
    );
}

void test_intake_temperature() {
    expectSuccess(0x0F, "41 0F 3C\r>");

    TEST_ASSERT_FLOAT_WITHIN(
        0.01f, 68.0f, telemetry.intakeAirTempF.value
    );
}

void test_ambient_temperature() {
    expectSuccess(0x46, "41 46 32\r>");

    TEST_ASSERT_FLOAT_WITHIN(
        0.01f, 50.0f, telemetry.ambientTempF.value
    );
}

void test_catalyst_temperature() {
    expectSuccess(0x3C, "41 3C 15 18\r>");

    TEST_ASSERT_FLOAT_WITHIN(
        0.01f, 932.0f, telemetry.catalystTempF.value
    );
}

// ========================================
// ELECTRICAL SYSTEM
// ========================================

void test_adapter_voltage() {
    OBD::DecodeResult result =
        OBD::decodeAdapterVoltage(
            "ATRV\r10.7V\r>",
            telemetry,
            TEST_TIME
        );

    TEST_ASSERT_EQUAL_INT(
        static_cast<int>(OBD::DecodeResult::Success),
        static_cast<int>(result)
    );

    TEST_ASSERT_FLOAT_WITHIN(
        0.01f, 10.7f, telemetry.adapterVoltage.value
    );
}

void test_control_module_voltage() {
    expectSuccess(0x42, "41 42 35 F4\r>");

    TEST_ASSERT_FLOAT_WITHIN(
        0.001f,
        13.812f,
        telemetry.controlModuleVoltage.value
    );
}

void test_voltage_sources_independent() {
    OBD::decodeAdapterVoltage(
        "10.7V\r>", telemetry, TEST_TIME
    );

    expectSuccess(0x42, "41 42 35 F4\r>");

    TEST_ASSERT_FLOAT_WITHIN(
        0.01f, 10.7f, telemetry.adapterVoltage.value
    );

    TEST_ASSERT_FLOAT_WITHIN(
        0.001f,
        13.812f,
        telemetry.controlModuleVoltage.value
    );
}

// ========================================
// AIR INTAKE
// ========================================

void test_manifold_pressure() {
    expectSuccess(0x0B, "41 0B 64\r>");

    TEST_ASSERT_EQUAL_FLOAT(
        100.0f, telemetry.manifoldPressureKpa.value
    );
}

void test_mass_airflow() {
    expectSuccess(0x10, "41 10 01 F4\r>");

    TEST_ASSERT_EQUAL_FLOAT(
        5.0f, telemetry.massAirflowGps.value
    );
}

// ========================================
// FUEL SYSTEM
// ========================================

void test_fuel_level() {
    expectSuccess(0x2F, "41 2F 33\r>");

    TEST_ASSERT_FLOAT_WITHIN(
        0.01f, 20.0f, telemetry.fuelLevelPct.value
    );
}

void test_positive_fuel_trim() {
    expectSuccess(0x06, "41 06 90\r>");

    TEST_ASSERT_EQUAL_FLOAT(
        12.5f, telemetry.shortTermFuelTrimPct.value
    );
}

void test_negative_fuel_trim() {
    expectSuccess(0x07, "41 07 70\r>");

    TEST_ASSERT_EQUAL_FLOAT(
        -12.5f, telemetry.longTermFuelTrimPct.value
    );
}

void test_fuel_rail_gauge_pressure() {
    expectSuccess(0x23, "41 23 03 E8\r>");

    TEST_ASSERT_EQUAL_FLOAT(
        10000.0f,
        telemetry.fuelRailGaugePressureKpa.value
    );

    TEST_ASSERT_TRUE(
        telemetry.fuelRailGaugePressureKpa.isValid()
    );

    TEST_ASSERT_FALSE(
        telemetry.fuelRailAbsolutePressureKpa.isValid()
    );

    TEST_ASSERT_TRUE(
        isnan(telemetry.fuelRailAbsolutePressureKpa.value)
    );
}

void test_fuel_rail_absolute_pressure() {
    expectSuccess(0x59, "41 59 03 E8\r>");

    TEST_ASSERT_EQUAL_FLOAT(
        10000.0f,
        telemetry.fuelRailAbsolutePressureKpa.value
    );

    TEST_ASSERT_TRUE(
        telemetry.fuelRailAbsolutePressureKpa.isValid()
    );

    TEST_ASSERT_FALSE(
        telemetry.fuelRailGaugePressureKpa.isValid()
    );

    TEST_ASSERT_TRUE(
        isnan(telemetry.fuelRailGaugePressureKpa.value)
    );
}

// Regression test 1:
// Independent pressure values and timestamps.

void test_fuel_pressure_sources_independent() {

    expectSuccess(
        0x23, "41 23 02 EE\r>", 1000
    );

    expectSuccess(
        0x59, "41 59 02 F8\r>", 2000
    );

    TEST_ASSERT_EQUAL_FLOAT(
        7500.0f,
        telemetry.fuelRailGaugePressureKpa.value
    );

    TEST_ASSERT_EQUAL_FLOAT(
        7600.0f,
        telemetry.fuelRailAbsolutePressureKpa.value
    );

    TEST_ASSERT_EQUAL_UINT32(
        1000,
        telemetry.fuelRailGaugePressureKpa.timestampMs
    );

    TEST_ASSERT_EQUAL_UINT32(
        2000,
        telemetry.fuelRailAbsolutePressureKpa.timestampMs
    );

    // Update gauge pressure again.

    expectSuccess(
        0x23, "41 23 03 20\r>", 3000
    );

    TEST_ASSERT_EQUAL_FLOAT(
        8000.0f,
        telemetry.fuelRailGaugePressureKpa.value
    );

    TEST_ASSERT_EQUAL_FLOAT(
        7600.0f,
        telemetry.fuelRailAbsolutePressureKpa.value
    );

    TEST_ASSERT_EQUAL_UINT32(
        3000,
        telemetry.fuelRailGaugePressureKpa.timestampMs
    );

    TEST_ASSERT_EQUAL_UINT32(
        2000,
        telemetry.fuelRailAbsolutePressureKpa.timestampMs
    );

    TEST_ASSERT_TRUE(
        telemetry.fuelRailGaugePressureKpa.isValid()
    );

    TEST_ASSERT_TRUE(
        telemetry.fuelRailAbsolutePressureKpa.isValid()
    );

    TEST_ASSERT_EQUAL_UINT32(
        3000, telemetry.timestampMs
    );

    TEST_ASSERT_FALSE(
        telemetry.commandedFuelPressureKpa.isValid()
    );
}

// Regression test 2:
// Each pressure measurement ages independently.

void test_fuel_pressure_freshness_independent() {

    expectSuccess(
        0x23, "41 23 02 EE\r>", 1000
    );

    expectSuccess(
        0x59, "41 59 02 F8\r>", 5000
    );

    constexpr uint32_t NOW = 7000;
    constexpr uint32_t MAX_AGE = 5000;

    TEST_ASSERT_FALSE(
        telemetry.fuelRailGaugePressureKpa.isFresh(
            NOW, MAX_AGE
        )
    );

    TEST_ASSERT_TRUE(
        telemetry.fuelRailAbsolutePressureKpa.isFresh(
            NOW, MAX_AGE
        )
    );

    // Simulate the polling manager marking
    // the older gauge measurement stale.

    telemetry.fuelRailGaugePressureKpa.status =
        SensorStatus::Stale;

    TEST_ASSERT_FALSE(
        telemetry.fuelRailGaugePressureKpa.isValid()
    );

    TEST_ASSERT_TRUE(
        telemetry.fuelRailAbsolutePressureKpa.isValid()
    );

    // A new gauge response restores its validity.

    expectSuccess(
        0x23, "41 23 03 20\r>", 8000
    );

    TEST_ASSERT_TRUE(
        telemetry.fuelRailGaugePressureKpa.isValid()
    );

    TEST_ASSERT_TRUE(
        telemetry.fuelRailAbsolutePressureKpa.isValid()
    );

    TEST_ASSERT_EQUAL_UINT32(
        5000,
        telemetry.fuelRailAbsolutePressureKpa.timestampMs
    );
}

// Regression test 3:
// Failed decoding must not corrupt either reading.

void test_fuel_pressure_failed_response_isolated() {

    expectSuccess(
        0x23, "41 23 02 EE\r>", 1000
    );

    expectSuccess(
        0x59, "41 59 02 F8\r>", 2000
    );

    OBD::DecodeResult result =
        OBD::decodeResponse(
            0x23,
            "41 23 ZZ EE\r>",
            telemetry,
            3000
        );

    TEST_ASSERT_EQUAL_INT(
        static_cast<int>(
            OBD::DecodeResult::InvalidResponse
        ),
        static_cast<int>(result)
    );

    TEST_ASSERT_EQUAL_FLOAT(
        7500.0f,
        telemetry.fuelRailGaugePressureKpa.value
    );

    TEST_ASSERT_EQUAL_FLOAT(
        7600.0f,
        telemetry.fuelRailAbsolutePressureKpa.value
    );

    TEST_ASSERT_EQUAL_UINT32(
        1000,
        telemetry.fuelRailGaugePressureKpa.timestampMs
    );

    TEST_ASSERT_EQUAL_UINT32(
        2000,
        telemetry.fuelRailAbsolutePressureKpa.timestampMs
    );

    // A NO DATA response must also leave
    // the retained measurements unchanged.

    result = OBD::decodeResponse(
        0x59,
        "NO DATA\r>",
        telemetry,
        4000
    );

    TEST_ASSERT_EQUAL_INT(
        static_cast<int>(
            OBD::DecodeResult::NoData
        ),
        static_cast<int>(result)
    );

    TEST_ASSERT_EQUAL_FLOAT(
        7500.0f,
        telemetry.fuelRailGaugePressureKpa.value
    );

    TEST_ASSERT_EQUAL_FLOAT(
        7600.0f,
        telemetry.fuelRailAbsolutePressureKpa.value
    );

    TEST_ASSERT_EQUAL_UINT32(
        1000,
        telemetry.fuelRailGaugePressureKpa.timestampMs
    );

    TEST_ASSERT_EQUAL_UINT32(
        2000,
        telemetry.fuelRailAbsolutePressureKpa.timestampMs
    );

    TEST_ASSERT_EQUAL_UINT32(
        2000, telemetry.timestampMs
    );

    // The decoder preserves retained readings.
    // The polling manager handles failure statuses.

    TEST_ASSERT_TRUE(
        telemetry.fuelRailGaugePressureKpa.isValid()
    );

    TEST_ASSERT_TRUE(
        telemetry.fuelRailAbsolutePressureKpa.isValid()
    );
}

void test_fuel_rate() {
    expectSuccess(0x5E, "41 5E 00 64\r>");

    TEST_ASSERT_EQUAL_FLOAT(
        5.0f, telemetry.fuelRateLph.value
    );
}

void test_fuel_system_status() {
    expectSuccess(0x03, "41 03 02 00\r>");

    TEST_ASSERT_EQUAL_FLOAT(
        512.0f, telemetry.fuelSystemStatus.value
    );
}

// ========================================
// ENGINE TORQUE
// ========================================

void test_requested_torque() {
    expectSuccess(0x61, "41 61 AF\r>");

    TEST_ASSERT_EQUAL_FLOAT(
        50.0f, telemetry.requestedTorquePct.value
    );
}

void test_actual_torque() {
    expectSuccess(0x62, "41 62 96\r>");

    TEST_ASSERT_EQUAL_FLOAT(
        25.0f, telemetry.actualTorquePct.value
    );
}

void test_reference_torque() {
    expectSuccess(0x63, "41 63 00 E0\r>");

    TEST_ASSERT_EQUAL_FLOAT(
        224.0f, telemetry.referenceTorqueNm.value
    );
}

// ========================================
// EMISSIONS AND DIAGNOSTICS
// ========================================

void test_commanded_egr() {
    expectSuccess(0x2C, "41 2C FF\r>");

    TEST_ASSERT_EQUAL_FLOAT(
        100.0f, telemetry.commandedEgrPct.value
    );
}

void test_egr_error() {
    expectSuccess(0x2D, "41 2D 80\r>");

    TEST_ASSERT_EQUAL_FLOAT(
        0.0f, telemetry.egrErrorPct.value
    );
}

void test_mil_and_dtc_count() {
    expectSuccess(0x01, "41 01 83 07 00 00\r>");

    TEST_ASSERT_EQUAL_FLOAT(
        1.0f, telemetry.malfunctionIndicator.value
    );

    TEST_ASSERT_EQUAL_FLOAT(
        3.0f, telemetry.troubleCodeCount.value
    );

    TEST_ASSERT_TRUE(telemetry.readinessValid);

    TEST_ASSERT_EQUAL_HEX32(
        0x83070000, telemetry.readinessBits
    );
}

void test_no_reported_faults() {
    expectSuccess(0x01, "41 01 00 07 00 00\r>");

    TEST_ASSERT_EQUAL_FLOAT(
        0.0f, telemetry.malfunctionIndicator.value
    );

    TEST_ASSERT_EQUAL_FLOAT(
        0.0f, telemetry.troubleCodeCount.value
    );
}

// ========================================
// VEHICLE HISTORY
// ========================================

void test_odometer() {
    expectSuccess(0xA6, "41 A6 00 03 D0 90\r>");

    TEST_ASSERT_FLOAT_WITHIN(
        0.01f, 25000.0f, telemetry.odometerKm.value
    );
}

void test_distance_since_clear() {
    expectSuccess(0x31, "41 31 03 E8\r>");

    TEST_ASSERT_EQUAL_FLOAT(
        1000.0f, telemetry.distanceSinceClearKm.value
    );
}

void test_warmup_cycles() {
    expectSuccess(0x30, "41 30 FF\r>");

    TEST_ASSERT_EQUAL_FLOAT(
        255.0f, telemetry.warmupCyclesSinceClear.value
    );
}

void test_distance_with_mil() {
    expectSuccess(0x21, "41 21 00 64\r>");

    TEST_ASSERT_EQUAL_FLOAT(
        100.0f, telemetry.distanceWithMilKm.value
    );
}

// ========================================
// RESPONSE FORMATTING
// ========================================

void test_command_echo() {
    expectSuccess(
        0x0C, "010C\r41 0C 1F 40\r>"
    );

    TEST_ASSERT_EQUAL_FLOAT(
        2000.0f, telemetry.engineRpm.value
    );
}

void test_searching_message() {
    expectSuccess(
        0x0C, "SEARCHING...\r41 0C 1F 40\r>"
    );
}

void test_compact_response() {
    expectSuccess(0x0C, "410C1F40\r>");
}

void test_lowercase_response() {
    expectSuccess(0x0C, "41 0c 1f 40\r>");
}

// ========================================
// ERROR HANDLING
// ========================================

void test_no_data() {
    TEST_ASSERT_EQUAL_INT(
        static_cast<int>(OBD::DecodeResult::NoData),
        static_cast<int>(
            OBD::decodeResponse(
                0x0C, "NO DATA\r>",
                telemetry, TEST_TIME
            )
        )
    );

    TEST_ASSERT_FALSE(telemetry.engineRpm.isValid());
}

void test_wrong_pid() {
    TEST_ASSERT_EQUAL_INT(
        static_cast<int>(
            OBD::DecodeResult::UnexpectedPID
        ),
        static_cast<int>(
            OBD::decodeResponse(
                0x0C, "41 0D 64\r>",
                telemetry, TEST_TIME
            )
        )
    );
}

void test_invalid_hexadecimal() {
    TEST_ASSERT_EQUAL_INT(
        static_cast<int>(
            OBD::DecodeResult::InvalidResponse
        ),
        static_cast<int>(
            OBD::decodeResponse(
                0x0C, "41 0C ZZ 40\r>",
                telemetry, TEST_TIME
            )
        )
    );
}

void test_truncated_response() {
    TEST_ASSERT_EQUAL_INT(
        static_cast<int>(
            OBD::DecodeResult::InvalidResponse
        ),
        static_cast<int>(
            OBD::decodeResponse(
                0x0C, "41 0C 1F\r>",
                telemetry, TEST_TIME
            )
        )
    );
}

void test_multiple_ecu_responses() {
    TEST_ASSERT_EQUAL_INT(
        static_cast<int>(
            OBD::DecodeResult::InvalidResponse
        ),
        static_cast<int>(
            OBD::decodeResponse(
                0x0C,
                "41 0C 1F 40\r41 0C 20 00\r>",
                telemetry, TEST_TIME
            )
        )
    );
}

void test_adapter_error() {
    TEST_ASSERT_EQUAL_INT(
        static_cast<int>(
            OBD::DecodeResult::AdapterError
        ),
        static_cast<int>(
            OBD::decodeResponse(
                0x0C, "CAN ERROR\r>",
                telemetry, TEST_TIME
            )
        )
    );
}

void test_unsupported_pid() {
    TEST_ASSERT_EQUAL_INT(
        static_cast<int>(
            OBD::DecodeResult::UnsupportedPID
        ),
        static_cast<int>(
            OBD::decodeResponse(
                0xFF, "41 FF 00\r>",
                telemetry, TEST_TIME
            )
        )
    );
}

void test_invalid_voltage() {
    TEST_ASSERT_EQUAL_INT(
        static_cast<int>(
            OBD::DecodeResult::InvalidResponse
        ),
        static_cast<int>(
            OBD::decodeAdapterVoltage(
                "INVALID\r>", telemetry, TEST_TIME
            )
        )
    );
}

// ========================================
// SENSOR VALIDITY
// ========================================

void test_unknown_sensor() {
    TEST_ASSERT_FALSE(telemetry.engineRpm.isValid());
    TEST_ASSERT_TRUE(isnan(telemetry.engineRpm.value));
}

void test_valid_zero_rpm() {
    expectSuccess(0x0C, "41 0C 00 00\r>");

    TEST_ASSERT_TRUE(telemetry.engineRpm.isValid());

    TEST_ASSERT_EQUAL_FLOAT(
        0.0f, telemetry.engineRpm.value
    );
}

void test_fresh_reading() {
    expectSuccess(0x0C, "41 0C 1F 40\r>");

    TEST_ASSERT_TRUE(
        telemetry.engineRpm.isFresh(2000, 5000)
    );
}

void test_stale_reading() {
    expectSuccess(0x0C, "41 0C 1F 40\r>");

    TEST_ASSERT_FALSE(
        telemetry.engineRpm.isFresh(7000, 5000)
    );
}

void test_invalid_numeric_value() {
    telemetry.engineRpm.update(NAN, TEST_TIME);

    TEST_ASSERT_FALSE(telemetry.engineRpm.isValid());
}

void test_timestamp() {
    expectSuccess(0x0C, "41 0C 1F 40\r>");

    TEST_ASSERT_EQUAL_UINT32(
        TEST_TIME, telemetry.engineRpm.timestampMs
    );

    TEST_ASSERT_EQUAL_UINT32(
        TEST_TIME, telemetry.timestampMs
    );
}

// ========================================
// TEST RUNNER
// ========================================

void setup() {
    delay(2000);

    UNITY_BEGIN();

    RUN_TEST(test_engine_rpm);
    RUN_TEST(test_vehicle_speed);
    RUN_TEST(test_engine_load);
    RUN_TEST(test_throttle_position);
    RUN_TEST(test_timing_advance);
    RUN_TEST(test_engine_runtime);

    RUN_TEST(test_coolant_temperature);
    RUN_TEST(test_intake_temperature);
    RUN_TEST(test_ambient_temperature);
    RUN_TEST(test_catalyst_temperature);

    RUN_TEST(test_adapter_voltage);
    RUN_TEST(test_control_module_voltage);
    RUN_TEST(test_voltage_sources_independent);

    RUN_TEST(test_manifold_pressure);
    RUN_TEST(test_mass_airflow);

    RUN_TEST(test_fuel_level);
    RUN_TEST(test_positive_fuel_trim);
    RUN_TEST(test_negative_fuel_trim);
    RUN_TEST(test_fuel_rail_gauge_pressure);
    RUN_TEST(test_fuel_rail_absolute_pressure);

    // New fuel pressure regression tests.

    RUN_TEST(test_fuel_pressure_sources_independent);
    RUN_TEST(test_fuel_pressure_freshness_independent);
    RUN_TEST(test_fuel_pressure_failed_response_isolated);

    RUN_TEST(test_fuel_rate);
    RUN_TEST(test_fuel_system_status);

    RUN_TEST(test_requested_torque);
    RUN_TEST(test_actual_torque);
    RUN_TEST(test_reference_torque);

    RUN_TEST(test_commanded_egr);
    RUN_TEST(test_egr_error);
    RUN_TEST(test_mil_and_dtc_count);
    RUN_TEST(test_no_reported_faults);

    RUN_TEST(test_odometer);
    RUN_TEST(test_distance_since_clear);
    RUN_TEST(test_warmup_cycles);
    RUN_TEST(test_distance_with_mil);

    RUN_TEST(test_command_echo);
    RUN_TEST(test_searching_message);
    RUN_TEST(test_compact_response);
    RUN_TEST(test_lowercase_response);

    RUN_TEST(test_no_data);
    RUN_TEST(test_wrong_pid);
    RUN_TEST(test_invalid_hexadecimal);
    RUN_TEST(test_truncated_response);
    RUN_TEST(test_multiple_ecu_responses);
    RUN_TEST(test_adapter_error);
    RUN_TEST(test_unsupported_pid);
    RUN_TEST(test_invalid_voltage);

    RUN_TEST(test_unknown_sensor);
    RUN_TEST(test_valid_zero_rpm);
    RUN_TEST(test_fresh_reading);
    RUN_TEST(test_stale_reading);
    RUN_TEST(test_invalid_numeric_value);
    RUN_TEST(test_timestamp);

    UNITY_END();
}

void loop() {
}
