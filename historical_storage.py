
import sqlite3
import uuid

from contextlib import closing
from datetime import datetime, timezone

from database import connect_database


HISTORICAL_SCHEMA_VERSION = 1


# ========================================
# HISTORICAL DATABASE INITIALIZATION
# ========================================

def initialize_historical_storage():

    with closing(connect_database()) as connection:

        with connection:

            connection.execute("BEGIN IMMEDIATE")

            connection.execute("""
                CREATE TABLE IF NOT EXISTS historical_schema (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    version INTEGER NOT NULL
                )
            """)

            connection.execute("""
                INSERT OR IGNORE INTO historical_schema (
                    id, version
                )
                VALUES (1, ?)
            """, (HISTORICAL_SCHEMA_VERSION,))

            version = connection.execute("""
                SELECT version
                FROM historical_schema
                WHERE id = 1
            """).fetchone()[0]

            if version != HISTORICAL_SCHEMA_VERSION:
                raise RuntimeError(
                    f"Unsupported historical schema: {version}"
                )

            # Track individual import operations.

            connection.execute("""
                CREATE TABLE IF NOT EXISTS historical_import_batches (
                    id TEXT PRIMARY KEY,
                    imported_at TEXT NOT NULL,
                    directory TEXT NOT NULL
                )
            """)

            # Track imported files and prevent duplicates.

            connection.execute("""
                CREATE TABLE IF NOT EXISTS historical_import_files (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,

                    batch_id TEXT NOT NULL
                        REFERENCES historical_import_batches(id),

                    filename TEXT NOT NULL,
                    sha256 TEXT NOT NULL,
                    file_type TEXT NOT NULL,
                    record_count INTEGER NOT NULL,

                    UNIQUE(filename, sha256)
                )
            """)

            # Each telemetry CSV represents one recording.

            connection.execute("""
                CREATE TABLE IF NOT EXISTS historical_sessions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,

                    import_file_id INTEGER NOT NULL UNIQUE
                        REFERENCES historical_import_files(id),

                    firmware_session_id INTEGER NOT NULL,
                    firmware_schema_version INTEGER NOT NULL,

                    source TEXT NOT NULL
                        CHECK (
                            source IN ('Simulation', 'Emulator')
                        ),

                    filename TEXT NOT NULL,

                    recording_start_time TEXT,
                    recording_end_time TEXT,

                    first_uptime_ms INTEGER,
                    last_uptime_ms INTEGER,

                    duration_ms INTEGER NOT NULL DEFAULT 0,
                    sample_count INTEGER NOT NULL DEFAULT 0
                )
            """)

            # Store individual telemetry snapshots.
            # No fabricated calendar timestamps.

            connection.execute("""
                CREATE TABLE IF NOT EXISTS historical_telemetry (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,

                    session_id INTEGER NOT NULL
                        REFERENCES historical_sessions(id)
                        ON DELETE CASCADE,

                    elapsed_ms INTEGER NOT NULL,
                    sample_uptime_ms INTEGER NOT NULL,
                    telemetry_timestamp_ms INTEGER NOT NULL,
                    sequence_number INTEGER NOT NULL,

                    engine_state TEXT NOT NULL,

                    readiness_bits INTEGER,
                    readiness_valid INTEGER NOT NULL DEFAULT 0,
                    readiness_age_ms INTEGER,

                    UNIQUE(session_id, elapsed_ms)
                )
            """)

            # Store all sensor measurements and metadata.

            connection.execute("""
                CREATE TABLE IF NOT EXISTS historical_sensor_readings (
                    telemetry_id INTEGER NOT NULL
                        REFERENCES historical_telemetry(id)
                        ON DELETE CASCADE,

                    sensor_name TEXT NOT NULL,
                    value REAL,
                    status TEXT NOT NULL,
                    age_ms INTEGER,

                    PRIMARY KEY (
                        telemetry_id,
                        sensor_name
                    )
                )
            """)

            # Store diagnostic transitions independently
            # from live diagnostic events.

            connection.execute("""
                CREATE TABLE IF NOT EXISTS historical_diagnostic_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,

                    import_file_id INTEGER NOT NULL
                        REFERENCES historical_import_files(id),

                    session_id INTEGER
                        REFERENCES historical_sessions(id),

                    firmware_schema_version INTEGER NOT NULL,
                    firmware_session_id INTEGER,

                    session_filename TEXT,

                    event_log_id INTEGER NOT NULL,
                    event_id INTEGER NOT NULL,

                    event_uptime_ms INTEGER NOT NULL,
                    write_uptime_ms INTEGER NOT NULL,

                    source TEXT NOT NULL,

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

                    UNIQUE(import_file_id, event_id)
                )
            """)

            # Indexes for historical queries.

            connection.execute("""
                CREATE INDEX IF NOT EXISTS
                    idx_historical_session_source
                ON historical_sessions(source, id)
            """)

            connection.execute("""
                CREATE INDEX IF NOT EXISTS
                    idx_historical_telemetry_session
                ON historical_telemetry(
                    session_id,
                    elapsed_ms
                )
            """)

            connection.execute("""
                CREATE INDEX IF NOT EXISTS
                    idx_historical_event_session
                ON historical_diagnostic_events(
                    session_id,
                    event_uptime_ms
                )
            """)

            connection.execute("""
                CREATE INDEX IF NOT EXISTS
                    idx_historical_event_fault
                ON historical_diagnostic_events(
                    fault_code,
                    severity
                )
            """)


# ========================================
# IMPORT BATCH MANAGEMENT
# ========================================

def create_import_batch(connection, directory):

    batch_id = uuid.uuid4().hex

    imported_at = datetime.now(
        timezone.utc
    ).isoformat()

    connection.execute("""
        INSERT INTO historical_import_batches (
            id,
            imported_at,
            directory
        )
        VALUES (?, ?, ?)
    """, (
        batch_id,
        imported_at,
        str(directory)
    ))

    return batch_id


def find_imported_file(connection, filename, sha256):

    row = connection.execute("""
        SELECT *
        FROM historical_import_files
        WHERE filename = ?
          AND sha256 = ?
    """, (
        filename,
        sha256
    )).fetchone()

    return dict(row) if row else None


# ========================================
# HISTORICAL DATABASE STATISTICS
# ========================================

def get_historical_statistics():

    tables = {
        "import_batches":
            "historical_import_batches",

        "imported_files":
            "historical_import_files",

        "recording_sessions":
            "historical_sessions",

        "telemetry_records":
            "historical_telemetry",

        "sensor_readings":
            "historical_sensor_readings",

        "diagnostic_events":
            "historical_diagnostic_events",
    }

    statistics = {}

    with closing(connect_database()) as connection:

        for label, table in tables.items():

            count = connection.execute(
                f"SELECT COUNT(*) FROM {table}"
            ).fetchone()[0]

            statistics[label] = count

        rows = connection.execute("""
            SELECT source, COUNT(*) AS count
            FROM historical_sessions
            GROUP BY source
        """).fetchall()

        statistics["session_sources"] = {
            row["source"]: row["count"]
            for row in rows
        }

    return statistics


# ========================================
# DATABASE INTEGRITY
# ========================================

def verify_historical_integrity():

    with closing(connect_database()) as connection:

        integrity = connection.execute(
            "PRAGMA integrity_check"
        ).fetchall()

        foreign_key_errors = connection.execute(
            "PRAGMA foreign_key_check"
        ).fetchall()

        return {
            "integrity": [
                row[0] for row in integrity
            ],

            "foreign_key_errors": [
                tuple(row)
                for row in foreign_key_errors
            ],
        }


# ========================================
# STANDALONE VERIFICATION
# ========================================

def main():

    print("=" * 65)
    print("DriveSense V1 - Historical Storage")
    print("=" * 65)

    try:

        initialize_historical_storage()

        print("[PASS] Historical schema initialized")
        print(
            f"Historical schema version: "
            f"{HISTORICAL_SCHEMA_VERSION}"
        )

        statistics = get_historical_statistics()

        print()
        print("HISTORICAL DATABASE STATISTICS")
        print("-" * 65)

        for label, value in statistics.items():

            print(
                f"{label.replace('_', ' ').title():<28}"
                f"{value}"
            )

        verification = verify_historical_integrity()

        print()
        print("DATABASE VERIFICATION")
        print("-" * 65)

        integrity_ok = (
            verification["integrity"] == ["ok"]
        )

        foreign_keys_ok = (
            len(
                verification["foreign_key_errors"]
            ) == 0
        )

        print(
            "SQLite integrity: "
            + ("PASS" if integrity_ok else "FAIL")
        )

        print(
            "Foreign key integrity: "
            + ("PASS" if foreign_keys_ok else "FAIL")
        )

        print("Historical records imported: NO")
        print("Existing live records modified: NO")

        if integrity_ok and foreign_keys_ok:

            print()
            print("HISTORICAL STORAGE READY")

            return 0

        print()
        print("DATABASE VERIFICATION FAILED")

        return 1

    except (sqlite3.Error, RuntimeError) as error:

        print(f"[ERROR] {error}")

        return 1

    finally:

        print("=" * 65)


if __name__ == "__main__":

    raise SystemExit(main())
