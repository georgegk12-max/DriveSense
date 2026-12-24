
import sqlite3
import math

from pathlib import Path
from contextlib import closing
from datetime import datetime


DB_PATH = Path(__file__).resolve().parent / "drivesense.db"

DATABASE_SCHEMA_VERSION = 2

TELEMETRY_CSV_VERSION = 3
EVENT_CSV_VERSION = 1


# ========================================
# DATA DEFINITIONS
# ========================================

DATA_SOURCES = (
    "Unknown",
    "Simulation",
    "Emulator",
    "Vehicle",
)

ENGINE_STATES = (
    "Unknown",
    "EngineOff",
    "Starting",
    "WarmingUp",
    "Idling",
    "Running",
)

SENSOR_STATUSES = (
    "Unknown",
    "Valid",
    "Unsupported",
    "Unavailable",
    "Stale",
    "Invalid",
)

DIAGNOSTIC_SEVERITIES = (
    "Normal",
    "Advisory",
    "Warning",
    "Critical",
)

DIAGNOSTIC_EVENT_TYPES = (
    "Activated",
    "Escalated",
    "RecoveryStarted",
    "RecoveryInterrupted",
    "Resolved",
)

FAULT_STATES = (
    "Inactive",
    "Pending",
    "Active",
    "Recovering",
)

# All 33 firmware sensor measurements.
#
# Names are normalized for Python.
# CSV import mappings will be added later.

SENSOR_FIELDS = (
    # Engine
    "speed_mph",
    "engine_rpm",
    "engine_load_pct",
    "throttle_position_pct",
    "timing_advance_deg",
    "engine_runtime_sec",

    # Temperature
    "coolant_temp_f",
    "intake_air_temp_f",
    "ambient_temp_f",
    "catalyst_temp_f",

    # Electrical
    "adapter_voltage",
    "control_module_voltage",

    # Air intake
    "manifold_pressure_kpa",
    "mass_airflow_gps",

    # Fuel
    "fuel_level_pct",
    "short_term_fuel_trim_pct",
    "long_term_fuel_trim_pct",
    "fuel_rail_gauge_pressure_kpa",
    "fuel_rail_absolute_pressure_kpa",
    "commanded_fuel_pressure_kpa",
    "fuel_rate_lph",
    "fuel_system_status",

    # Torque
    "reference_torque_nm",
    "actual_torque_pct",
    "requested_torque_pct",

    # Emissions
    "commanded_egr_pct",
    "egr_error_pct",

    # Diagnostics
    "malfunction_indicator",
    "trouble_code_count",

    # Vehicle history
    "odometer_km",
    "distance_since_clear_km",
    "warmup_cycles_since_clear",
    "distance_with_mil_km",
)

assert len(SENSOR_FIELDS) == 33


# ========================================
# DATABASE CONNECTION
# ========================================

def connect_database():

    connection = sqlite3.connect(
        DB_PATH,
        timeout=10
    )

    connection.row_factory = sqlite3.Row

    connection.execute(
        "PRAGMA foreign_keys = ON"
    )

    return connection


# ========================================
# VALIDATION HELPERS
# ========================================

def normalize_choice(value, choices):

    if value is None:
        return "Unknown"

    normalized = (
        str(value)
        .strip()
        .replace("_", "")
        .replace(" ", "")
        .lower()
    )

    for choice in choices:

        candidate = (
            choice
            .replace("_", "")
            .replace(" ", "")
            .lower()
        )

        if normalized == candidate:
            return choice

    raise ValueError(
        f"Invalid value: {value}"
    )


def normalize_source(value):

    return normalize_choice(
        value,
        DATA_SOURCES
    )


def normalize_engine_state(value):

    return normalize_choice(
        value,
        ENGINE_STATES
    )


def normalize_sensor_status(value):

    return normalize_choice(
        value,
        SENSOR_STATUSES
    )


def finite_number(value):

    if value is None:
        return None

    if isinstance(value, bool):
        raise ValueError(
            "Boolean is not a sensor measurement."
        )

    number = float(value)

    if not math.isfinite(number):
        return None

    return number


def optional_uint(value, maximum=4294967295):

    if value is None:
        return None

    if isinstance(value, bool):
        raise ValueError("Expected integer.")

    number = int(value)

    if float(value) != number:
        raise ValueError("Expected whole number.")

    if number < 0 or number > maximum:

        raise ValueError(
            f"Integer outside valid range: {number}"
        )

    return number


# ========================================
# SCHEMA MIGRATION
# ========================================

def get_table_columns(connection, table):

    allowed_tables = (
        "telemetry",
        "trips",
        "diagnostic_events",
        "sensor_readings",
    )

    if table not in allowed_tables:
        raise ValueError("Invalid table name.")

    rows = connection.execute(
        f"PRAGMA table_info({table})"
    ).fetchall()

    return {
        row["name"] for row in rows
    }


def add_missing_columns(
    connection,
    table,
    definitions
):

    existing = get_table_columns(
        connection,
        table
    )

    for name, definition in definitions.items():

        if name in existing:
            continue

        connection.execute(
            f"ALTER TABLE {table} "
            f"ADD COLUMN {name} {definition}"
        )

        print(
            f"Migration: added {table}.{name}"
        )


def initialize_database():

    with closing(connect_database()) as connection:

        connection.execute(
            "PRAGMA journal_mode = WAL"
        )

        version = connection.execute(
            "PRAGMA user_version"
        ).fetchone()[0]

        if version > DATABASE_SCHEMA_VERSION:

            raise RuntimeError(
                "Database was created by a newer "
                "DriveSense version."
            )

        with connection:

            connection.execute(
                "BEGIN IMMEDIATE"
            )

            # Preserve original trip structure.

            connection.execute("""
                CREATE TABLE IF NOT EXISTS trips (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    start_time TEXT NOT NULL,
                    end_time TEXT,
                    status TEXT NOT NULL DEFAULT 'active',
                    source TEXT NOT NULL DEFAULT 'Unknown'
                )
            """)

            # Preserve original telemetry structure.

            connection.execute("""
                CREATE TABLE IF NOT EXISTS telemetry (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    speed_mph REAL,
                    engine_rpm INTEGER,
                    coolant_temp_f REAL,
                    battery_voltage REAL,
                    engine_load_pct REAL,
                    driving_mode TEXT DEFAULT 'Unknown',
                    trip_id INTEGER REFERENCES trips(id)
                )
            """)

            add_missing_columns(
                connection,
                "trips",
                {
                    "source":
                        "TEXT NOT NULL DEFAULT 'Unknown'"
                }
            )

            telemetry_columns = {
                "driving_mode":
                    "TEXT DEFAULT 'Unknown'",

                "trip_id":
                    "INTEGER REFERENCES trips(id)",

                "source":
                    "TEXT NOT NULL DEFAULT 'Unknown'",

                "engine_state":
                    "TEXT NOT NULL DEFAULT 'Unknown'",

                "sequence_number":
                    "INTEGER",

                "sample_uptime_ms":
                    "INTEGER",

                "telemetry_timestamp_ms":
                    "INTEGER",

                "firmware_session_id":
                    "INTEGER",

                "firmware_schema_version":
                    "INTEGER",

                "elapsed_ms":
                    "INTEGER",

                "import_batch_id":
                    "TEXT",

                "readiness_bits":
                    "INTEGER",

                "readiness_valid":
                    "INTEGER NOT NULL DEFAULT 0",

                "readiness_age_ms":
                    "INTEGER",
            }

            for field in SENSOR_FIELDS:

                telemetry_columns.setdefault(
                    field,
                    "REAL"
                )

            add_missing_columns(
                connection,
                "telemetry",
                telemetry_columns
            )

            # Individual sensor validity and age.

            connection.execute("""
                CREATE TABLE IF NOT EXISTS sensor_readings (
                    telemetry_id INTEGER NOT NULL
                        REFERENCES telemetry(id)
                        ON DELETE CASCADE,

                    sensor_name TEXT NOT NULL,

                    status TEXT NOT NULL
                        DEFAULT 'Unknown',

                    age_ms INTEGER,

                    PRIMARY KEY (
                        telemetry_id,
                        sensor_name
                    )
                )
            """)

            # Historical diagnostic transitions.

            connection.execute("""
                CREATE TABLE IF NOT EXISTS diagnostic_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,

                    timestamp TEXT,

                    source TEXT NOT NULL
                        DEFAULT 'Unknown',

                    trip_id INTEGER
                        REFERENCES trips(id),

                    firmware_session_id INTEGER,
                    session_filename TEXT,

                    event_log_id INTEGER,
                    event_id INTEGER,

                    event_uptime_ms INTEGER,
                    write_uptime_ms INTEGER,

                    event_type TEXT NOT NULL,
                    fault_code TEXT NOT NULL,

                    severity TEXT NOT NULL,
                    previous_severity TEXT,

                    fault_state TEXT NOT NULL,
                    previous_state TEXT,

                    first_detected_ms INTEGER,
                    activated_ms INTEGER,
                    last_detected_ms INTEGER,

                    active_duration_ms INTEGER,
                    occurrence_count INTEGER,

                    measured_value REAL,
                    threshold_value REAL,

                    transition_value REAL,

                    transition_value_valid INTEGER
                        NOT NULL DEFAULT 0,

                    title TEXT,
                    description TEXT,
                    recommendation TEXT,

                    firmware_schema_version INTEGER,
                    import_batch_id TEXT
                )
            """)

            # Existing indexes.

            connection.execute("""
                CREATE INDEX IF NOT EXISTS idx_telemetry_trip
                ON telemetry(trip_id, id)
            """)

            connection.execute("""
                CREATE UNIQUE INDEX IF NOT EXISTS idx_active_trip
                ON trips(status)
                WHERE status = 'active'
            """)

            # New indexes.

            connection.execute("""
                CREATE INDEX IF NOT EXISTS idx_telemetry_source
                ON telemetry(source, id)
            """)

            connection.execute("""
                CREATE INDEX IF NOT EXISTS idx_telemetry_session
                ON telemetry(
                    import_batch_id,
                    source,
                    firmware_session_id
                )
            """)

            connection.execute("""
                CREATE INDEX IF NOT EXISTS idx_diagnostic_source
                ON diagnostic_events(source, id)
            """)

            connection.execute("""
                CREATE INDEX IF NOT EXISTS idx_diagnostic_trip
                ON diagnostic_events(trip_id, id)
            """)

            connection.execute("""
                CREATE INDEX IF NOT EXISTS idx_diagnostic_session
                ON diagnostic_events(
                    import_batch_id,
                    source,
                    firmware_session_id
                )
            """)

            connection.execute(
                f"PRAGMA user_version = "
                f"{DATABASE_SCHEMA_VERSION}"
            )


# ========================================
# TELEMETRY PREPARATION
# ========================================

def prepare_telemetry(data):

    timestamp = data["timestamp"]

    if not isinstance(timestamp, str):

        raise ValueError(
            "Timestamp must be an ISO datetime string."
        )

    parsed = datetime.fromisoformat(timestamp)

    if parsed.tzinfo is not None:

        raise ValueError(
            "Live telemetry must use the existing "
            "local-time timestamp convention."
        )

    prepared = {
        "timestamp": parsed.isoformat(),

        "source": normalize_source(
            data.get("source")
        ),

        "engine_state": normalize_engine_state(
            data.get("engine_state")
        ),

        "driving_mode": data.get(
            "driving_mode",
            "Unknown"
        ),

        "sequence_number": optional_uint(
            data.get("sequence_number")
        ),

        "sample_uptime_ms": optional_uint(
            data.get("sample_uptime_ms")
        ),

        "telemetry_timestamp_ms": optional_uint(
            data.get("telemetry_timestamp_ms")
        ),

        "elapsed_ms": optional_uint(
            data.get("elapsed_ms")
        ),

        "firmware_session_id": optional_uint(
            data.get("firmware_session_id"),
            99999
        ),

        "firmware_schema_version": optional_uint(
            data.get("firmware_schema_version"),
            65535
        ),

        "import_batch_id": data.get(
            "import_batch_id"
        ),

        "readiness_bits": optional_uint(
            data.get("readiness_bits")
        ),

        "readiness_valid": int(
            data.get("readiness_valid", False)
            is True
        ),

        "readiness_age_ms": optional_uint(
            data.get("readiness_age_ms")
        ),
    }

    if prepared["source"] == "Vehicle":

        raise ValueError(
            "Real vehicle ingestion is disabled "
            "during bench development."
        )

    metadata = data.get(
        "sensor_metadata",
        {}
    )

    if not isinstance(metadata, dict):

        raise ValueError(
            "sensor_metadata must be a dictionary."
        )

    sensor_metadata = {}

    for field in SENSOR_FIELDS:

        raw_value = data.get(field)

        # Maintain compatibility with the
        # original five-field simulator.

        if (
            field == "adapter_voltage"
            and field not in data
        ):

            raw_value = data.get(
                "battery_voltage"
            )

        value = finite_number(raw_value)

        field_metadata = metadata.get(
            field,
            {}
        )

        if not isinstance(field_metadata, dict):

            raise ValueError(
                f"Invalid metadata for {field}"
            )

        default_status = (
            "Valid"
            if value is not None
            else "Unknown"
        )

        status = normalize_sensor_status(
            field_metadata.get(
                "status",
                default_status
            )
        )

        age_ms = optional_uint(
            field_metadata.get("age_ms")
        )

        if status == "Valid" and value is None:

            status = "Invalid"

        # Do not present unavailable or stale
        # measurements as current sensor values.

        if status != "Valid":

            value = None

        prepared[field] = value

        sensor_metadata[field] = {
            "status": status,
            "age_ms": age_ms,
        }

    # Legacy voltage field remains available
    # for the existing dashboard and trip manager.

    prepared["battery_voltage"] = (
        prepared["adapter_voltage"]
    )

    return prepared, sensor_metadata


# ========================================
# TELEMETRY STORAGE
# ========================================

def save_telemetry(data):

    prepared, metadata = prepare_telemetry(data)

    with closing(connect_database()) as connection:

        with connection:

            connection.execute(
                "BEGIN IMMEDIATE"
            )

            active_trip = connection.execute("""
                SELECT id, start_time, source
                FROM trips
                WHERE status = 'active'
                LIMIT 1
            """).fetchone()

            trip_id = None

            if active_trip:

                sample_time = datetime.fromisoformat(
                    prepared["timestamp"]
                )

                trip_start = datetime.fromisoformat(
                    active_trip["start_time"]
                )

                source_matches = (
                    active_trip["source"]
                    == prepared["source"]
                )

                if (
                    sample_time >= trip_start
                    and source_matches
                    and prepared["import_batch_id"] is None
                ):

                    trip_id = active_trip["id"]

            prepared["trip_id"] = trip_id

            columns = list(prepared.keys())

            placeholders = ", ".join(
                "?" for _ in columns
            )

            column_sql = ", ".join(columns)

            cursor = connection.execute(
                f"INSERT INTO telemetry "
                f"({column_sql}) "
                f"VALUES ({placeholders})",
                tuple(
                    prepared[column]
                    for column in columns
                )
            )

            telemetry_id = cursor.lastrowid

            connection.executemany("""
                INSERT INTO sensor_readings (
                    telemetry_id,
                    sensor_name,
                    status,
                    age_ms
                )
                VALUES (?, ?, ?, ?)
            """, [
                (
                    telemetry_id,
                    field,
                    details["status"],
                    details["age_ms"]
                )
                for field, details
                in metadata.items()
            ])

            return telemetry_id


# ========================================
# TELEMETRY RETRIEVAL
# ========================================

def get_recent_telemetry(limit=10, source=None):

    with closing(connect_database()) as connection:

        if source is None:

            rows = connection.execute("""
                SELECT *
                FROM telemetry
                ORDER BY id DESC
                LIMIT ?
            """, (limit,)).fetchall()

        else:

            source = normalize_source(source)

            rows = connection.execute("""
                SELECT *
                FROM telemetry
                WHERE source = ?
                ORDER BY id DESC
                LIMIT ?
            """, (
                source,
                limit
            )).fetchall()

        return [dict(row) for row in rows]


def get_sensor_metadata(telemetry_id):

    with closing(connect_database()) as connection:

        rows = connection.execute("""
            SELECT sensor_name, status, age_ms
            FROM sensor_readings
            WHERE telemetry_id = ?
        """, (
            telemetry_id,
        )).fetchall()

        result = {
            field: {
                "status": "Unknown",
                "age_ms": None,
            }
            for field in SENSOR_FIELDS
        }

        for row in rows:

            result[row["sensor_name"]] = {
                "status": row["status"],
                "age_ms": row["age_ms"],
            }

        return result


def get_total_readings(source=None):

    with closing(connect_database()) as connection:

        if source is None:

            result = connection.execute("""
                SELECT COUNT(*) FROM telemetry
            """).fetchone()

        else:

            source = normalize_source(source)

            result = connection.execute("""
                SELECT COUNT(*)
                FROM telemetry
                WHERE source = ?
            """, (
                source,
            )).fetchone()

        return result[0]


# ========================================
# TRIP MANAGEMENT
# ========================================

def start_trip(source="Unknown"):

    source = normalize_source(source)

    if source == "Vehicle":

        raise ValueError(
            "Vehicle recording is not enabled."
        )

    with closing(connect_database()) as connection:

        with connection:

            connection.execute(
                "BEGIN IMMEDIATE"
            )

            existing = connection.execute("""
                SELECT id
                FROM trips
                WHERE status = 'active'
            """).fetchone()

            if existing:

                raise ValueError(
                    "A trip is already active."
                )

            cursor = connection.execute("""
                INSERT INTO trips (
                    start_time,
                    status,
                    source
                )
                VALUES (?, 'active', ?)
            """, (
                datetime.now().isoformat(),
                source
            ))

            return cursor.lastrowid


def end_trip():

    with closing(connect_database()) as connection:

        with connection:

            connection.execute(
                "BEGIN IMMEDIATE"
            )

            active_trip = connection.execute("""
                SELECT id
                FROM trips
                WHERE status = 'active'
            """).fetchone()

            if not active_trip:

                raise ValueError(
                    "No active trip found."
                )

            trip_id = active_trip["id"]

            connection.execute("""
                UPDATE trips
                SET end_time = ?,
                    status = 'completed'
                WHERE id = ?
            """, (
                datetime.now().isoformat(),
                trip_id
            ))

            return trip_id


def get_active_trip():

    with closing(connect_database()) as connection:

        row = connection.execute("""
            SELECT *
            FROM trips
            WHERE status = 'active'
            LIMIT 1
        """).fetchone()

        return dict(row) if row else None


def get_trip(trip_id):

    with closing(connect_database()) as connection:

        row = connection.execute("""
            SELECT *
            FROM trips
            WHERE id = ?
        """, (
            trip_id,
        )).fetchone()

        return dict(row) if row else None


def get_all_trips(source=None):

    with closing(connect_database()) as connection:

        if source is None:

            rows = connection.execute("""
                SELECT *
                FROM trips
                ORDER BY id DESC
            """).fetchall()

        else:

            source = normalize_source(source)

            rows = connection.execute("""
                SELECT *
                FROM trips
                WHERE source = ?
                ORDER BY id DESC
            """, (
                source,
            )).fetchall()

        return [dict(row) for row in rows]


def get_trip_telemetry(trip_id):

    with closing(connect_database()) as connection:

        rows = connection.execute("""
            SELECT *
            FROM telemetry
            WHERE trip_id = ?
            ORDER BY id ASC
        """, (
            trip_id,
        )).fetchall()

        return [dict(row) for row in rows]


# ========================================
# DIAGNOSTIC EVENT RETRIEVAL
# ========================================

def get_diagnostic_events(
    limit=100,
    source=None,
    trip_id=None
):

    conditions = []
    parameters = []

    if source is not None:

        conditions.append("source = ?")

        parameters.append(
            normalize_source(source)
        )

    if trip_id is not None:

        conditions.append("trip_id = ?")
        parameters.append(trip_id)

    query = "SELECT * FROM diagnostic_events"

    if conditions:

        query += (
            " WHERE "
            + " AND ".join(conditions)
        )

    query += " ORDER BY id DESC LIMIT ?"

    parameters.append(limit)

    with closing(connect_database()) as connection:

        rows = connection.execute(
            query,
            parameters
        ).fetchall()

        return [dict(row) for row in rows]


def get_diagnostic_event_count():

    with closing(connect_database()) as connection:

        row = connection.execute("""
            SELECT COUNT(*)
            FROM diagnostic_events
        """).fetchone()

        return row[0]


# ========================================
# DATABASE STATISTICS
# ========================================

def get_database_statistics():

    with closing(connect_database()) as connection:

        schema_version = connection.execute(
            "PRAGMA user_version"
        ).fetchone()[0]

        tables = (
            "telemetry",
            "trips",
            "sensor_readings",
            "diagnostic_events",
        )

        counts = {}

        for table in tables:

            row = connection.execute(
                f"SELECT COUNT(*) FROM {table}"
            ).fetchone()

            counts[table] = row[0]

        source_counts = {
            source: 0
            for source in DATA_SOURCES
        }

        rows = connection.execute("""
            SELECT source, COUNT(*) AS count
            FROM telemetry
            GROUP BY source
        """).fetchall()

        for row in rows:

            source_counts[row["source"]] = (
                row["count"]
            )

        return {
            "schema_version": schema_version,
            "supported_sensor_fields": len(SENSOR_FIELDS),
            "telemetry_records": counts["telemetry"],
            "trip_records": counts["trips"],
            "sensor_metadata_records": counts["sensor_readings"],
            "diagnostic_events": counts["diagnostic_events"],
            "source_counts": source_counts,
        }


def check_database_integrity():

    with closing(connect_database()) as connection:

        rows = connection.execute(
            "PRAGMA integrity_check"
        ).fetchall()

        return [row[0] for row in rows]


# ========================================
# STANDALONE DATABASE VERIFICATION
# ========================================

if __name__ == "__main__":

    initialize_database()

    stats = get_database_statistics()

    print("=" * 60)
    print("DriveSense V1 - Database System")
    print("=" * 60)

    print(f"Database location: {DB_PATH}")

    print(
        f"Schema version: "
        f"{stats['schema_version']}"
    )

    print(
        f"Supported sensor fields: "
        f"{stats['supported_sensor_fields']}"
    )

    print(
        f"Total readings: "
        f"{stats['telemetry_records']}"
    )

    print(
        f"Total trips: "
        f"{stats['trip_records']}"
    )

    print(
        f"Sensor metadata records: "
        f"{stats['sensor_metadata_records']}"
    )

    print(
        f"Diagnostic events: "
        f"{stats['diagnostic_events']}"
    )

    print(f"Active trip: {get_active_trip()}")

    print("\nData sources:")

    for source, count in stats["source_counts"].items():

        print(f"  {source}: {count}")

    print("\nDatabase integrity:")

    for result in check_database_integrity():

        print(f"  {result}")

    print("\nLatest reading:")

    for reading in get_recent_telemetry(1):

        print(reading)

    print("\nDatabase ready.")
