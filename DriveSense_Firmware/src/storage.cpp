
#include <Arduino.h>
#include <SPI.h>
#include <SD.h>
#include <FS.h>
#include <math.h>

#include "config.h"
#include "storage.h"
#include "telemetry.h"
#include "diagnostics.h"

namespace {

using Storage::StorageState;

StorageState state = StorageState::Uninitialized;

Storage::Statistics statistics;

File sessionFile;
File eventFile;

DataSource sessionSource = DataSource::Unknown;

uint32_t sessionID = 0;
uint32_t sessionRecords = 0;

uint32_t eventLogID = 0;
uint32_t eventRecords = 0;

bool cardMounted = false;
bool eventLogReady = false;

char filename[40] = {};
char lastError[128] = {};

char eventFilename[40] = {};
char eventLastError[128] = {};

constexpr uint32_t MAX_SESSION_ID = 99999;
constexpr uint32_t MAX_EVENT_LOG_ID = 99999;

constexpr uint64_t MIN_FREE_SPACE =
    1024ULL * 1024ULL;

// ========================================
// TELEMETRY CSV SCHEMA
// ========================================

struct SensorColumn {
    const char* name;
    SensorReading Telemetry::* reading;
};

const SensorColumn sensorColumns[] = {

    // Engine

    {"speed_mph", &Telemetry::speedMph},
    {"engine_rpm", &Telemetry::engineRpm},
    {"engine_load_pct", &Telemetry::engineLoadPct},
    {"throttle_pct", &Telemetry::throttlePositionPct},
    {"timing_advance_deg", &Telemetry::timingAdvanceDeg},
    {"engine_runtime_sec", &Telemetry::engineRuntimeSec},

    // Temperature

    {"coolant_temp_f", &Telemetry::coolantTempF},
    {"intake_air_temp_f", &Telemetry::intakeAirTempF},
    {"ambient_temp_f", &Telemetry::ambientTempF},
    {"catalyst_temp_f", &Telemetry::catalystTempF},

    // Electrical

    {"adapter_voltage", &Telemetry::adapterVoltage},
    {"ecu_voltage", &Telemetry::controlModuleVoltage},

    // Air intake

    {"manifold_pressure_kpa", &Telemetry::manifoldPressureKpa},
    {"mass_airflow_gps", &Telemetry::massAirflowGps},

    // Fuel

    {"fuel_level_pct", &Telemetry::fuelLevelPct},
    {"short_term_fuel_trim_pct", &Telemetry::shortTermFuelTrimPct},
    {"long_term_fuel_trim_pct", &Telemetry::longTermFuelTrimPct},

    {"fuel_rail_gauge_kpa", &Telemetry::fuelRailGaugePressureKpa},
    {"fuel_rail_absolute_kpa", &Telemetry::fuelRailAbsolutePressureKpa},
    {"commanded_fuel_pressure_kpa", &Telemetry::commandedFuelPressureKpa},

    {"fuel_rate_lph", &Telemetry::fuelRateLph},
    {"fuel_system_status", &Telemetry::fuelSystemStatus},

    // Torque

    {"reference_torque_nm", &Telemetry::referenceTorqueNm},
    {"actual_torque_pct", &Telemetry::actualTorquePct},
    {"requested_torque_pct", &Telemetry::requestedTorquePct},

    // Emissions

    {"commanded_egr_pct", &Telemetry::commandedEgrPct},
    {"egr_error_pct", &Telemetry::egrErrorPct},

    // Diagnostics

    {"mil", &Telemetry::malfunctionIndicator},
    {"trouble_code_count", &Telemetry::troubleCodeCount},

    // Vehicle history

    {"odometer_km", &Telemetry::odometerKm},
    {"distance_since_clear_km", &Telemetry::distanceSinceClearKm},
    {"warmup_cycles_since_clear", &Telemetry::warmupCyclesSinceClear},
    {"distance_with_mil_km", &Telemetry::distanceWithMilKm}
};

constexpr size_t SENSOR_COUNT =
    sizeof(sensorColumns) /
    sizeof(sensorColumns[0]);

constexpr size_t METADATA_COLUMN_COUNT = 8;
constexpr size_t READINESS_COLUMN_COUNT = 3;

constexpr size_t CSV_COLUMN_COUNT =
    METADATA_COLUMN_COUNT +
    SENSOR_COUNT * 3 +
    READINESS_COLUMN_COUNT;

static_assert(
    Storage::CSV_SCHEMA_VERSION == 3,
    "Storage requires telemetry CSV schema V3"
);

static_assert(
    SENSOR_COUNT == 33,
    "Unexpected telemetry sensor count"
);

static_assert(
    CSV_COLUMN_COUNT == 110,
    "Unexpected telemetry CSV column count"
);

// ========================================
// DIAGNOSTIC EVENT CSV SCHEMA
// ========================================

constexpr char EVENT_CSV_HEADER[] =
    "schema_version,"
    "event_log_id,"
    "event_id,"
    "event_uptime_ms,"
    "write_uptime_ms,"
    "source,"
    "session_id,"
    "session_filename,"
    "event_type,"
    "fault_code,"
    "severity,"
    "previous_severity,"
    "fault_state,"
    "previous_state,"
    "first_detected_ms,"
    "activated_ms,"
    "last_detected_ms,"
    "active_duration_ms,"
    "occurrence_count,"
    "measured_value,"
    "threshold_value,"
    "transition_value,"
    "transition_value_valid,"
    "title,"
    "description,"
    "recommendation\n";

constexpr size_t countCsvColumns(
    const char* text,
    size_t count = 1
) {
    return *text == '\0'
        ? count
        : countCsvColumns(
            text + 1,
            count + (*text == ',' ? 1 : 0)
        );
}

constexpr size_t EVENT_CSV_COLUMN_COUNT =
    countCsvColumns(EVENT_CSV_HEADER);

static_assert(
    Storage::EVENT_CSV_SCHEMA_VERSION == 1,
    "Storage requires event CSV schema V1"
);

static_assert(
    EVENT_CSV_COLUMN_COUNT == 26,
    "Unexpected diagnostic CSV column count"
);

// ========================================
// SOURCE AND STATUS LABELS
// ========================================

bool permittedSource(DataSource source) {
    return source == DataSource::Simulation ||
           source == DataSource::Emulator;
}

const char* sourceName(DataSource source) {
    switch (source) {

        case DataSource::Simulation:
            return "simulation";

        case DataSource::Emulator:
            return "emulator";

        case DataSource::Vehicle:
            return "vehicle";

        default:
            return "unknown";
    }
}

const char* sourcePrefix(DataSource source) {
    switch (source) {

        case DataSource::Simulation:
            return "SIM";

        case DataSource::Emulator:
            return "EMU";

        case DataSource::Vehicle:
            return "TRIP";

        default:
            return "UNKNOWN";
    }
}

const char* statusName(SensorStatus status) {
    switch (status) {

        case SensorStatus::Valid:
            return "valid";

        case SensorStatus::Unsupported:
            return "unsupported";

        case SensorStatus::Unavailable:
            return "unavailable";

        case SensorStatus::Stale:
            return "stale";

        case SensorStatus::Invalid:
            return "invalid";

        default:
            return "unknown";
    }
}

const char* engineStateName(
    EngineState engineState
) {
    switch (engineState) {

        case EngineState::EngineOff:
            return "off";

        case EngineState::Starting:
            return "starting";

        case EngineState::WarmingUp:
            return "warming_up";

        case EngineState::Idling:
            return "idling";

        case EngineState::Running:
            return "running";

        default:
            return "unknown";
    }
}

// ========================================
// ERROR HANDLING
// ========================================

void setError(const char* message) {

    snprintf(
        lastError,
        sizeof(lastError),
        "%s",
        message
    );

    Serial.printf(
        "[SD ERROR] %s\n",
        lastError
    );
}

void setEventError(const char* message) {

    snprintf(
        eventLastError,
        sizeof(eventLastError),
        "%s",
        message
    );

    Serial.printf(
        "[EVENT SD ERROR] %s\n",
        eventLastError
    );
}

void failWrite(const char* message) {

    statistics.failedWrites++;

    setError(message);

    if (sessionFile) {
        sessionFile.close();
    }

    state = StorageState::Error;
}

void failEventWrite(const char* message) {

    statistics.eventWriteFailures++;

    setEventError(message);

    if (eventFile) {
        eventFile.close();
    }

    eventLogReady = false;

    // Do not change the telemetry state.
    // Both files share the physical card,
    // but their logical states are separate.
}

// ========================================
// LOW-LEVEL FILE WRITING
// ========================================

bool writeLine(const String& line) {

    if (!sessionFile) {
        failWrite("Session file unavailable");
        return false;
    }

    size_t expected = line.length();

    size_t written = sessionFile.write(
        reinterpret_cast<const uint8_t*>(
            line.c_str()
        ),
        expected
    );

    statistics.bytesWritten += written;

    if (
        written != expected ||
        sessionFile.getWriteError()
    ) {
        failWrite("Incomplete SD write");
        return false;
    }

    statistics.lastWriteMs = millis();

    return true;
}

bool writeEventLine(
    const char* line,
    size_t length
) {
    if (!eventFile) {
        failEventWrite("Event file unavailable");
        return false;
    }

    size_t written = eventFile.write(
        reinterpret_cast<const uint8_t*>(line),
        length
    );

    statistics.eventBytesWritten += written;

    if (
        written != length ||
        eventFile.getWriteError()
    ) {
        failEventWrite("Incomplete event write");
        return false;
    }

    statistics.lastEventWriteMs = millis();

    return true;
}

// ========================================
// FILENAME ALLOCATION
// ========================================

bool findSessionFilename(DataSource source) {

    for (
        uint32_t id = 1;
        id <= MAX_SESSION_ID;
        id++
    ) {
        snprintf(
            filename,
            sizeof(filename),
            "/%s_%05lu.csv",
            sourcePrefix(source),
            static_cast<unsigned long>(id)
        );

        if (!SD.exists(filename)) {

            sessionID = id;

            return true;
        }
    }

    filename[0] = '\0';
    sessionID = 0;

    return false;
}

bool findEventFilename() {

    for (
        uint32_t id = 1;
        id <= MAX_EVENT_LOG_ID;
        id++
    ) {
        snprintf(
            eventFilename,
            sizeof(eventFilename),
            "/EVT_%05lu.csv",
            static_cast<unsigned long>(id)
        );

        if (!SD.exists(eventFilename)) {

            eventLogID = id;

            return true;
        }
    }

    eventFilename[0] = '\0';
    eventLogID = 0;

    return false;
}

// ========================================
// TELEMETRY CSV SERIALIZATION
// ========================================

bool writeHeader() {

    String header;

    if (!header.reserve(8192)) {

        failWrite(
            "CSV header allocation failed"
        );

        return false;
    }

    header =
        "schema_version,"
        "session_id,"
        "elapsed_ms,"
        "sample_uptime_ms,"
        "telemetry_timestamp_ms,"
        "sequence_number,"
        "source,"
        "engine_state";

    for (size_t i = 0; i < SENSOR_COUNT; i++) {

        header += ",";
        header += sensorColumns[i].name;

        header += ",";
        header += sensorColumns[i].name;
        header += "_status";

        header += ",";
        header += sensorColumns[i].name;
        header += "_age_ms";
    }

    header +=
        ",readiness_bits"
        ",readiness_valid"
        ",readiness_age_ms\n";

    return writeLine(header);
}

void appendSensor(
    String& row,
    const SensorReading& reading,
    uint32_t now
) {
    row += ",";

    if (reading.isValid()) {
        row += String(reading.value, 4);
    }

    row += ",";
    row += statusName(reading.status);

    row += ",";

    // Age refers to the last retained
    // measurement, not a failed request.

    if (isfinite(reading.value)) {

        row += String(
            static_cast<unsigned long>(
                now - reading.timestampMs
            )
        );
    }
}

// ========================================
// DIAGNOSTIC CSV SERIALIZATION
// ========================================

// Fixed-size buffer with checked writes.
//
// Avoids dynamically allocating a String
// for each diagnostic event.

class CsvBuilder {

public:

    static constexpr size_t CAPACITY = 2048;

    bool appendChar(char value) {

        if (length_ >= CAPACITY - 1) {
            valid_ = false;
            return false;
        }

        buffer_[length_++] = value;
        buffer_[length_] = '\0';

        return true;
    }

    bool appendText(const char* value) {

        if (value == nullptr) {
            return true;
        }

        while (*value != '\0') {

            if (!appendChar(*value++)) {
                return false;
            }
        }

        return true;
    }

    void separator() {
        appendChar(',');
    }

    void number(uint32_t value) {

        char temp[16];

        snprintf(
            temp,
            sizeof(temp),
            "%lu",
            static_cast<unsigned long>(value)
        );

        appendText(temp);
    }

    void decimal(float value) {

        if (!isfinite(value)) {
            return;
        }

        char temp[64];

        int written = snprintf(
            temp,
            sizeof(temp),
            "%.4f",
            static_cast<double>(value)
        );

        if (
            written < 0 ||
            static_cast<size_t>(written) >= sizeof(temp)
        ) {
            valid_ = false;
            return;
        }

        appendText(temp);
    }

    void quoted(const char* value) {

        appendChar('"');

        if (value != nullptr) {

            while (*value != '\0') {

                // CSV escaping:
                // double quotes inside quoted fields.

                if (*value == '"') {
                    appendChar('"');
                }

                if (!appendChar(*value++)) {
                    return;
                }
            }
        }

        appendChar('"');
    }

    bool valid() const {
        return valid_;
    }

    const char* data() const {
        return buffer_;
    }

    size_t length() const {
        return length_;
    }

private:

    char buffer_[CAPACITY] = {};

    size_t length_ = 0;

    bool valid_ = true;
};

// ========================================
// STORAGE CAPACITY
// ========================================

bool readCapacity() {

    if (!cardMounted) {
        return false;
    }

    uint64_t total = SD.totalBytes();
    uint64_t used = SD.usedBytes();

    statistics.cardCapacityBytes =
        SD.cardSize();

    if (total == 0 || used > total) {
        return false;
    }

    statistics.usedSpaceBytes = used;
    statistics.freeSpaceBytes = total - used;

    return true;
}

}

// ========================================
// PUBLIC STORAGE INTERFACE
// ========================================

namespace Storage {

bool begin() {

    if (isReady()) {
        return true;
    }

    if (sessionFile) {
        sessionFile.close();
    }

    if (eventFile) {
        endEventLog();
    }

    eventLogReady = false;
    cardMounted = false;

    SD.end();

    SPI.begin(
        Config::SD_SCK,
        Config::SD_MISO,
        Config::SD_MOSI,
        Config::SD_CS
    );

    if (!SD.begin(Config::SD_CS, SPI)) {

        setError("SD initialization failed");

        state = StorageState::Unavailable;

        return false;
    }

    if (SD.cardType() == CARD_NONE) {

        setError("No microSD card detected");

        SD.end();

        state = StorageState::Unavailable;

        return false;
    }

    cardMounted = true;

    state = StorageState::Ready;

    if (!refreshCapacity()) {

        state = StorageState::Error;

        return false;
    }

    lastError[0] = '\0';

    Serial.printf(
        "[SD] Card capacity: %.2f GB\n",
        statistics.cardCapacityBytes /
            1000000000.0
    );

    Serial.printf(
        "[SD] Free space: %.2f GB\n",
        statistics.freeSpaceBytes /
            1000000000.0
    );

    Serial.printf(
        "[SD] Telemetry CSV schema: %u\n",
        static_cast<unsigned int>(
            CSV_SCHEMA_VERSION
        )
    );

    Serial.printf(
        "[SD] Telemetry sensor fields: %u\n",
        static_cast<unsigned int>(
            SENSOR_COUNT
        )
    );

    Serial.printf(
        "[SD] Telemetry CSV columns: %u\n",
        static_cast<unsigned int>(
            CSV_COLUMN_COUNT
        )
    );

    Serial.printf(
        "[SD] Event CSV schema: %u\n",
        static_cast<unsigned int>(
            EVENT_CSV_SCHEMA_VERSION
        )
    );

    Serial.printf(
        "[SD] Event CSV columns: %u\n",
        static_cast<unsigned int>(
            EVENT_CSV_COLUMN_COUNT
        )
    );

    // Event logging is initialized explicitly
    // by the application layer.

    return true;
}

// ========================================
// TELEMETRY SESSION MANAGEMENT
// ========================================

bool startSession(DataSource source) {

    if (state != StorageState::Ready) {
        return false;
    }

    // Bench-test restriction.

    if (!permittedSource(source)) {

        setError("Data source not permitted");

        return false;
    }

    if (!refreshCapacity()) {

        state = StorageState::Error;

        return false;
    }

    if (
        statistics.freeSpaceBytes <
        MIN_FREE_SPACE
    ) {
        setError("Insufficient SD space");

        state = StorageState::Error;

        return false;
    }

    if (!findSessionFilename(source)) {

        setError("No available session filename");

        state = StorageState::Error;

        return false;
    }

    sessionFile = SD.open(
        filename,
        FILE_WRITE
    );

    if (!sessionFile) {

        setError("Could not create session file");

        state = StorageState::Error;

        return false;
    }

    sessionFile.clearWriteError();

    sessionSource = source;
    sessionRecords = 0;

    statistics.sessionStartMs = millis();
    statistics.lastFlushMs = millis();

    state = StorageState::Recording;

    if (!writeHeader()) {
        return false;
    }

    if (!flush()) {
        return false;
    }

    statistics.sessionsStarted++;

    lastError[0] = '\0';

    Serial.printf(
        "[SD] Session %lu started: %s\n",
        static_cast<unsigned long>(sessionID),
        filename
    );

    return true;
}

bool logTelemetry(
    uint32_t elapsedMs,
    const Telemetry& telemetry
) {
    if (!isRecording()) {
        return false;
    }

    if (telemetry.source != sessionSource) {

        setError("Telemetry source mismatch");

        return false;
    }

    uint32_t now = millis();

    String row;

    if (!row.reserve(4096)) {

        failWrite("CSV row allocation failed");

        return false;
    }

    row += String(CSV_SCHEMA_VERSION);

    row += ",";
    row += String(
        static_cast<unsigned long>(sessionID)
    );

    row += ",";
    row += String(
        static_cast<unsigned long>(elapsedMs)
    );

    row += ",";
    row += String(
        static_cast<unsigned long>(now)
    );

    row += ",";
    row += String(
        static_cast<unsigned long>(
            telemetry.timestampMs
        )
    );

    row += ",";
    row += String(
        static_cast<unsigned long>(
            telemetry.sequenceNumber
        )
    );

    row += ",";
    row += sourceName(telemetry.source);

    row += ",";
    row += engineStateName(
        telemetry.engineState
    );

    for (size_t i = 0; i < SENSOR_COUNT; i++) {

        const SensorReading& reading =
            telemetry.*(
                sensorColumns[i].reading
            );

        appendSensor(row, reading, now);
    }

    row += ",";

    if (telemetry.readinessValid) {

        char readiness[11];

        snprintf(
            readiness,
            sizeof(readiness),
            "0x%08lX",
            static_cast<unsigned long>(
                telemetry.readinessBits
            )
        );

        row += readiness;
    }

    row += ",";

    row += telemetry.readinessValid
        ? "1"
        : "0";

    row += ",";

    if (telemetry.readinessValid) {

        row += String(
            static_cast<unsigned long>(
                now -
                telemetry.readinessTimestampMs
            )
        );
    }

    row += "\n";

    if (!writeLine(row)) {
        return false;
    }

    sessionRecords++;
    statistics.recordsWritten++;

    return true;
}

bool flush() {

    if (!isRecording() || !sessionFile) {
        return false;
    }

    sessionFile.flush();

    if (sessionFile.getWriteError()) {

        failWrite("SD flush reported an error");

        return false;
    }

    statistics.flushCount++;

    statistics.lastFlushMs = millis();

    return true;
}

void endSession() {

    if (!isRecording()) {
        return;
    }

    if (!flush()) {
        return;
    }

    sessionFile.close();

    statistics.sessionsCompleted++;

    state = StorageState::Ready;

    Serial.printf(
        "[SD] Session closed: %s\n",
        filename
    );

    Serial.printf(
        "[SD] Records written: %lu\n",
        static_cast<unsigned long>(
            sessionRecords
        )
    );

    if (!refreshCapacity()) {

        state = StorageState::Error;
    }
}

// ========================================
// DIAGNOSTIC EVENT FILE MANAGEMENT
// ========================================

bool beginEventLog() {

    if (isEventLogReady()) {
        return true;
    }

    if (!cardMounted) {

        setEventError("SD card unavailable");

        return false;
    }

    if (eventFile) {
        eventFile.close();
    }

    eventLogReady = false;

    if (!readCapacity()) {

        setEventError(
            "Could not verify event storage capacity"
        );

        return false;
    }

    if (
        statistics.freeSpaceBytes <
        MIN_FREE_SPACE
    ) {
        setEventError(
            "Insufficient event storage space"
        );

        return false;
    }

    if (!findEventFilename()) {

        setEventError(
            "No available event filename"
        );

        return false;
    }

    eventFile = SD.open(
        eventFilename,
        FILE_WRITE
    );

    if (!eventFile) {

        setEventError(
            "Could not create event file"
        );

        return false;
    }

    eventFile.clearWriteError();

    eventRecords = 0;

    statistics.lastEventFlushMs = millis();
    statistics.lastWrittenEventID = 0;

    eventLogReady = true;

    if (
        !writeEventLine(
            EVENT_CSV_HEADER,
            sizeof(EVENT_CSV_HEADER) - 1
        )
    ) {
        return false;
    }

    if (!flushEvents()) {
        return false;
    }

    statistics.eventFilesCreated++;

    eventLastError[0] = '\0';

    Serial.printf(
        "[EVENT SD] Log %lu opened: %s\n",
        static_cast<unsigned long>(eventLogID),
        eventFilename
    );

    return true;
}

bool flushEvents() {

    if (!isEventLogReady()) {
        return false;
    }

    eventFile.flush();

    if (eventFile.getWriteError()) {

        failEventWrite(
            "Event flush reported an error"
        );

        return false;
    }

    statistics.eventFlushCount++;

    statistics.lastEventFlushMs = millis();

    return true;
}

void endEventLog() {

    if (!eventFile) {

        eventLogReady = false;

        return;
    }

    if (eventLogReady) {

        if (!flushEvents()) {
            return;
        }
    }

    eventFile.close();

    eventLogReady = false;

    Serial.printf(
        "[EVENT SD] Log closed: %s\n",
        eventFilename
    );

    Serial.printf(
        "[EVENT SD] Records written: %lu\n",
        static_cast<unsigned long>(
            eventRecords
        )
    );
}

// ========================================
// DIAGNOSTIC EVENT RECORDING
// ========================================

bool logDiagnosticEvent(
    const Diagnostics::EventRecord& event,
    uint32_t associatedSessionID
) {
    if (!isEventLogReady()) {
        return false;
    }

    // Only synthetic sources are allowed.

    if (!permittedSource(event.fault.source)) {

        setEventError(
            "Diagnostic source not permitted"
        );

        return false;
    }

    if (
        event.eventID == 0 ||
        event.fault.code ==
            Diagnostics::FaultCode::None ||
        static_cast<uint8_t>(event.fault.code) >=
            static_cast<uint8_t>(
                Diagnostics::FaultCode::Count
            )
    ) {
        setEventError(
            "Invalid diagnostic event record"
        );

        return false;
    }

    if (associatedSessionID > MAX_SESSION_ID) {

        setEventError(
            "Invalid associated session ID"
        );

        return false;
    }

    // Reconstruct the associated telemetry
    // filename from the captured source and ID.
    //
    // Do not use the currently active session:
    // this event may have been queued earlier.

    char associatedFilename[40] = {};

    if (associatedSessionID != 0) {

        snprintf(
            associatedFilename,
            sizeof(associatedFilename),
            "/%s_%05lu.csv",
            sourcePrefix(event.fault.source),
            static_cast<unsigned long>(
                associatedSessionID
            )
        );
    }

    const Diagnostics::DiagnosticEvent& fault =
        event.fault;

    bool transitionValid =
        event.transitionValueValid &&
        isfinite(event.transitionValue);

    CsvBuilder row;

    // 1. Schema version

    row.number(EVENT_CSV_SCHEMA_VERSION);

    // 2. Event log ID

    row.separator();
    row.number(eventLogID);

    // 3. Event ID

    row.separator();
    row.number(event.eventID);

    // 4. Event generation uptime

    row.separator();
    row.number(event.timestampMs);

    // 5. SD write uptime

    row.separator();
    row.number(millis());

    // 6. Original data source

    row.separator();
    row.quoted(sourceName(fault.source));

    // 7. Associated telemetry session

    row.separator();
    row.number(associatedSessionID);

    // 8. Associated telemetry filename

    row.separator();
    row.quoted(associatedFilename);

    // 9. Event transition type

    row.separator();
    row.quoted(
        Diagnostics::eventTypeName(event.type)
    );

    // 10. Diagnostic fault code

    row.separator();
    row.quoted(
        Diagnostics::faultCodeName(fault.code)
    );

    // 11. Current severity

    row.separator();
    row.quoted(
        Diagnostics::severityName(
            fault.severity
        )
    );

    // 12. Previous severity

    row.separator();
    row.quoted(
        Diagnostics::severityName(
            event.previousSeverity
        )
    );

    // 13. Current fault state

    row.separator();
    row.quoted(
        Diagnostics::faultStateName(
            fault.state
        )
    );

    // 14. Previous fault state

    row.separator();
    row.quoted(
        Diagnostics::faultStateName(
            event.previousState
        )
    );

    // 15. First abnormal detection

    row.separator();
    row.number(fault.firstDetectedMs);

    // 16. Fault activation timestamp

    row.separator();
    row.number(fault.activatedMs);

    // 17. Last abnormal detection

    row.separator();
    row.number(fault.lastDetectedMs);

    // 18. Active fault duration

    row.separator();
    row.number(event.activeDurationMs);

    // 19. Fault occurrence count

    row.separator();
    row.number(fault.occurrenceCount);

    // 20. Last abnormal measurement

    row.separator();
    row.decimal(fault.measuredValue);

    // 21. Diagnostic threshold

    row.separator();
    row.decimal(fault.thresholdValue);

    // 22. Transition measurement

    row.separator();

    if (transitionValid) {
        row.decimal(event.transitionValue);
    }

    // 23. Transition measurement validity

    row.separator();
    row.number(transitionValid ? 1 : 0);

    // 24. Fault title

    row.separator();
    row.quoted(fault.title);

    // 25. Fault description

    row.separator();
    row.quoted(fault.description);

    // 26. Recommended action

    row.separator();
    row.quoted(fault.recommendation);

    row.appendChar('\n');

    if (!row.valid()) {

        statistics.eventWriteFailures++;

        setEventError(
            "Diagnostic CSV row exceeds buffer"
        );

        return false;
    }

    if (
        !writeEventLine(
            row.data(),
            row.length()
        )
    ) {
        return false;
    }

    // Diagnostic events are relatively rare.
    // Flush each event before reporting success.
    //
    // This reduces buffered data exposure,
    // but does not guarantee power-loss durability.

    if (!flushEvents()) {
        return false;
    }

    eventRecords++;

    statistics.eventsWritten++;

    statistics.lastWrittenEventID =
        event.eventID;

    Serial.printf(
        "[EVENT SD] Event %lu saved: %s / %s\n",
        static_cast<unsigned long>(
            event.eventID
        ),
        Diagnostics::faultCodeName(
            fault.code
        ),
        Diagnostics::eventTypeName(
            event.type
        )
    );

    return true;
}

// ========================================
// PERIODIC STORAGE MAINTENANCE
// ========================================

void update() {

    uint32_t now = millis();

    if (isRecording()) {

        if (
            now - statistics.lastFlushMs >=
            Config::SD_FLUSH_INTERVAL_MS
        ) {
            flush();
        }
    }

    // Event storage maintenance must not
    // depend on telemetry recording.

    if (isEventLogReady()) {

        if (
            now - statistics.lastEventFlushMs >=
            Config::SD_FLUSH_INTERVAL_MS
        ) {
            flushEvents();
        }
    }
}

// ========================================
// EVENT STORAGE STATUS
// ========================================

bool isEventLogReady() {

    return cardMounted &&
           eventLogReady &&
           static_cast<bool>(eventFile);
}

const char* getEventFilename() {

    return eventFilename;
}

const char* getEventLastError() {

    return eventLastError;
}

uint32_t getEventLogID() {

    return eventLogID;
}

uint32_t getEventRecordCount() {

    return eventRecords;
}

// ========================================
// TELEMETRY STORAGE STATUS
// ========================================

bool isReady() {

    return cardMounted &&
        (
            state == StorageState::Ready ||
            state == StorageState::Recording
        );
}

bool isRecording() {

    return state == StorageState::Recording &&
           static_cast<bool>(sessionFile);
}

StorageState getState() {

    return state;
}

const char* getStateName() {

    switch (state) {

        case StorageState::Uninitialized:
            return "Uninitialized";

        case StorageState::Unavailable:
            return "Unavailable";

        case StorageState::Ready:
            return "Ready";

        case StorageState::Recording:
            return "Recording";

        case StorageState::Error:
            return "Error";

        default:
            return "Unknown";
    }
}

const char* getLastError() {

    return lastError;
}

const char* getFilename() {

    return filename;
}

uint32_t getSessionID() {

    return sessionID;
}

uint32_t getRecordCount() {

    return sessionRecords;
}

DataSource getSessionSource() {

    return sessionSource;
}

// ========================================
// STORAGE CAPACITY
// ========================================

uint64_t getCardCapacity() {

    return statistics.cardCapacityBytes;
}

uint64_t getUsedSpace() {

    return statistics.usedSpaceBytes;
}

uint64_t getFreeSpace() {

    return statistics.freeSpaceBytes;
}

bool refreshCapacity() {

    if (!readCapacity()) {

        setError(
            "Invalid SD capacity information"
        );

        return false;
    }

    return true;
}

// ========================================
// STORAGE STATISTICS
// ========================================

const Statistics& getStatistics() {

    return statistics;
}

void resetStatistics() {

    Statistics previous = statistics;

    statistics = Statistics{};

    // Preserve capacity information.

    statistics.cardCapacityBytes =
        previous.cardCapacityBytes;

    statistics.usedSpaceBytes =
        previous.usedSpaceBytes;

    statistics.freeSpaceBytes =
        previous.freeSpaceBytes;

    // Preserve telemetry timing.

    statistics.sessionStartMs =
        previous.sessionStartMs;

    statistics.lastWriteMs =
        previous.lastWriteMs;

    statistics.lastFlushMs =
        previous.lastFlushMs;

    // Preserve event timing and identity.

    statistics.lastEventWriteMs =
        previous.lastEventWriteMs;

    statistics.lastEventFlushMs =
        previous.lastEventFlushMs;

    statistics.lastWrittenEventID =
        previous.lastWrittenEventID;
}

}
