
import argparse
import sqlite3

from pathlib import Path
from contextlib import closing

from database import (
    connect_database,
    SENSOR_FIELDS,
)

from sd_importer import (
    IMPORT_DIRECTORY,
    validate_file,
    validate_associations,
)

from historical_storage import (
    initialize_historical_storage,
    create_import_batch,
    find_imported_file,
    get_historical_statistics,
    verify_historical_integrity,
)


# ========================================
# VALIDATE ALL INPUT FILES
# ========================================

def load_recordings(directory):

    if not directory.is_dir():
        raise ValueError(
            f"Directory not found: {directory}"
        )

    files = sorted(directory.glob("*.csv"))

    if not files:
        raise ValueError("No CSV files found")

    results = []

    for path in files:

        try:

            result = validate_file(path)

            results.append(result)

            print(
                f"[VALIDATED] {path.name:<18}"
                f" {len(result['records']):>5} records"
            )

        except Exception as error:

            raise ValueError(
                f"{path.name}: {error}"
            ) from error

    linked, unlinked, warnings = (
        validate_associations(results)
    )

    for warning in warnings:
        print(f"[WARNING] {warning}")

    print()
    print(f"Validated files: {len(results)}")
    print(f"Linked events:   {linked}")
    print(f"Unlinked events: {unlinked}")

    return results


# ========================================
# FILE REGISTRATION
# ========================================

def register_file(
    connection,
    batch_id,
    result
):

    cursor = connection.execute("""
        INSERT INTO historical_import_files (
            batch_id,
            filename,
            sha256,
            file_type,
            record_count
        )
        VALUES (?, ?, ?, ?, ?)
    """, (
        batch_id,
        result["filename"],
        result["sha256"],
        result["prefix"],
        len(result["records"])
    ))

    return cursor.lastrowid


# ========================================
# RECORDING SESSION INSERTION
# ========================================

def insert_session(
    connection,
    import_file_id,
    result
):

    records = result["records"]

    if not records:
        return None

    first = records[0]
    last = records[-1]

    cursor = connection.execute("""
        INSERT INTO historical_sessions (
            import_file_id,
            firmware_session_id,
            firmware_schema_version,
            source,
            filename,
            recording_start_time,
            recording_end_time,
            first_uptime_ms,
            last_uptime_ms,
            duration_ms,
            sample_count
        )
        VALUES (
            ?, ?, ?, ?, ?,
            NULL, NULL,
            ?, ?, ?, ?
        )
    """, (
        import_file_id,
        first["firmware_session_id"],
        first["firmware_schema_version"],
        first["source"],
        result["filename"],
        first["sample_uptime_ms"],
        last["sample_uptime_ms"],
        last["elapsed_ms"],
        len(records)
    ))

    return cursor.lastrowid


# ========================================
# TELEMETRY INSERTION
# ========================================

def insert_telemetry(
    connection,
    session_id,
    record
):

    cursor = connection.execute("""
        INSERT INTO historical_telemetry (
            session_id,
            elapsed_ms,
            sample_uptime_ms,
            telemetry_timestamp_ms,
            sequence_number,
            engine_state,
            readiness_bits,
            readiness_valid,
            readiness_age_ms
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        session_id,
        record["elapsed_ms"],
        record["sample_uptime_ms"],
        record["telemetry_timestamp_ms"],
        record["sequence_number"],
        record["engine_state"],
        record["readiness_bits"],
        int(record["readiness_valid"]),
        record["readiness_age_ms"]
    ))

    telemetry_id = cursor.lastrowid

    sensor_rows = []

    for field in SENSOR_FIELDS:

        metadata = record["sensor_metadata"][field]

        sensor_rows.append((
            telemetry_id,
            field,
            record[field],
            metadata["status"],
            metadata["age_ms"]
        ))

    connection.executemany("""
        INSERT INTO historical_sensor_readings (
            telemetry_id,
            sensor_name,
            value,
            status,
            age_ms
        )
        VALUES (?, ?, ?, ?, ?)
    """, sensor_rows)

    return len(sensor_rows)


# ========================================
# EXISTING SESSION LOOKUP
# ========================================

def get_session_for_file(
    connection,
    import_file_id
):

    row = connection.execute("""
        SELECT id
        FROM historical_sessions
        WHERE import_file_id = ?
    """, (
        import_file_id,
    )).fetchone()

    return row["id"] if row else None


# ========================================
# DIAGNOSTIC EVENT INSERTION
# ========================================

def insert_diagnostic_event(
    connection,
    import_file_id,
    session_id,
    event
):

    connection.execute("""
        INSERT INTO historical_diagnostic_events (
            import_file_id,
            session_id,
            firmware_schema_version,
            firmware_session_id,
            session_filename,
            event_log_id,
            event_id,
            event_uptime_ms,
            write_uptime_ms,
            source,
            event_type,
            fault_code,
            severity,
            previous_severity,
            fault_state,
            previous_state,
            first_detected_ms,
            activated_ms,
            last_detected_ms,
            active_duration_ms,
            occurrence_count,
            measured_value,
            threshold_value,
            transition_value,
            transition_value_valid,
            title,
            description,
            recommendation
        )
        VALUES (
            ?, ?, ?, ?, ?, ?, ?,
            ?, ?, ?, ?, ?, ?, ?,
            ?, ?, ?, ?, ?, ?, ?,
            ?, ?, ?, ?, ?, ?, ?
        )
    """, (
        import_file_id,
        session_id,
        event["firmware_schema_version"],
        event["firmware_session_id"],
        event["session_filename"],
        event["event_log_id"],
        event["event_id"],
        event["event_uptime_ms"],
        event["write_uptime_ms"],
        event["source"],
        event["event_type"],
        event["fault_code"],
        event["severity"],
        event["previous_severity"],
        event["fault_state"],
        event["previous_state"],
        event["first_detected_ms"],
        event["activated_ms"],
        event["last_detected_ms"],
        event["active_duration_ms"],
        event["occurrence_count"],
        event["measured_value"],
        event["threshold_value"],
        event["transition_value"],
        int(event["transition_value_valid"]),
        event["title"],
        event["description"],
        event["recommendation"]
    ))


# ========================================
# TRANSACTIONAL IMPORT
# ========================================

def import_recordings(directory, results):

    counters = {
        "files_imported": 0,
        "files_skipped": 0,
        "sessions_created": 0,
        "telemetry_records": 0,
        "sensor_readings": 0,
        "diagnostic_events": 0,
        "linked_events": 0,
        "unlinked_events": 0,
    }

    session_map = {}

    initialize_historical_storage()

    with closing(connect_database()) as connection:

        with connection:

            connection.execute("BEGIN IMMEDIATE")

            new_files = []

            # Check for previously imported files.

            for result in results:

                existing = find_imported_file(
                    connection,
                    result["filename"],
                    result["sha256"]
                )

                if existing:

                    counters["files_skipped"] += 1

                    print(
                        f"[SKIPPED] {result['filename']} "
                        "already imported"
                    )

                    if result["prefix"] != "EVT":

                        session_id = get_session_for_file(
                            connection,
                            existing["id"]
                        )

                        if session_id is not None:

                            session_map[
                                result["filename"].upper()
                            ] = session_id

                    continue

                # Do not silently import a changed
                # version of an existing filename.

                conflict = connection.execute("""
                    SELECT id
                    FROM historical_import_files
                    WHERE UPPER(filename) = UPPER(?)
                """, (
                    result["filename"],
                )).fetchone()

                if conflict:

                    raise ValueError(
                        "Filename already imported with "
                        "different contents: "
                        f"{result['filename']}. "
                        "Import stopped to prevent "
                        "ambiguous session associations."
                    )

                new_files.append(result)

            if not new_files:

                print()
                print("No new files to import.")

                return counters

            batch_id = create_import_batch(
                connection,
                directory
            )

            print()
            print(f"Import batch: {batch_id}")
            print()

            # Import telemetry before diagnostic events
            # so all available sessions can be linked.

            telemetry_files = [
                result
                for result in new_files
                if result["prefix"] != "EVT"
            ]

            event_files = [
                result
                for result in new_files
                if result["prefix"] == "EVT"
            ]

            # ----------------------------
            # TELEMETRY FILES
            # ----------------------------

            for result in telemetry_files:

                import_file_id = register_file(
                    connection,
                    batch_id,
                    result
                )

                counters["files_imported"] += 1

                session_id = insert_session(
                    connection,
                    import_file_id,
                    result
                )

                if session_id is None:

                    print(
                        f"[IMPORTED] {result['filename']} "
                        "(empty recording)"
                    )

                    continue

                session_map[
                    result["filename"].upper()
                ] = session_id

                counters["sessions_created"] += 1

                for record in result["records"]:

                    sensor_count = insert_telemetry(
                        connection,
                        session_id,
                        record
                    )

                    counters["telemetry_records"] += 1

                    counters["sensor_readings"] += (
                        sensor_count
                    )

                print(
                    f"[IMPORTED] {result['filename']}: "
                    f"{len(result['records'])} samples"
                )

            # ----------------------------
            # DIAGNOSTIC EVENT FILES
            # ----------------------------

            for result in event_files:

                import_file_id = register_file(
                    connection,
                    batch_id,
                    result
                )

                counters["files_imported"] += 1

                for event in result["records"]:

                    filename = (
                        event["session_filename"].upper()
                    )

                    session_id = session_map.get(
                        filename
                    )

                    insert_diagnostic_event(
                        connection,
                        import_file_id,
                        session_id,
                        event
                    )

                    counters["diagnostic_events"] += 1

                    if session_id is not None:

                        counters["linked_events"] += 1

                    else:

                        counters["unlinked_events"] += 1

                print(
                    f"[IMPORTED] {result['filename']}: "
                    f"{len(result['records'])} events"
                )

            # ----------------------------
            # PRE-COMMIT VERIFICATION
            # ----------------------------

            expected_sensor_count = (
                counters["telemetry_records"]
                * len(SENSOR_FIELDS)
            )

            if (
                counters["sensor_readings"]
                != expected_sensor_count
            ):

                raise RuntimeError(
                    "Sensor record count mismatch"
                )

            foreign_key_errors = connection.execute(
                "PRAGMA foreign_key_check"
            ).fetchall()

            if foreign_key_errors:

                raise RuntimeError(
                    "Foreign key verification failed"
                )

            integrity = connection.execute(
                "PRAGMA integrity_check"
            ).fetchall()

            if [row[0] for row in integrity] != ["ok"]:

                raise RuntimeError(
                    "SQLite integrity verification failed"
                )

            print()
            print("[PASS] Pre-commit verification")

        # Transaction committed successfully.

    return counters


# ========================================
# IMPORT REPORT
# ========================================

def print_import_report(counters):

    print()
    print("=" * 65)
    print("IMPORT SUMMARY")
    print("=" * 65)

    for label, value in counters.items():

        print(
            f"{label.replace('_', ' ').title():<28}"
            f"{value}"
        )


def print_database_report():

    statistics = get_historical_statistics()

    print()
    print("HISTORICAL DATABASE TOTALS")
    print("-" * 65)

    for label, value in statistics.items():

        print(
            f"{label.replace('_', ' ').title():<28}"
            f"{value}"
        )

    verification = verify_historical_integrity()

    integrity_ok = (
        verification["integrity"] == ["ok"]
    )

    foreign_keys_ok = (
        not verification["foreign_key_errors"]
    )

    print()
    print(
        "SQLite integrity: "
        + ("PASS" if integrity_ok else "FAIL")
    )

    print(
        "Foreign key integrity: "
        + ("PASS" if foreign_keys_ok else "FAIL")
    )

    return integrity_ok and foreign_keys_ok


# ========================================
# COMMAND LINE ENTRY POINT
# ========================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Import DriveSense SD card recordings"
        )
    )

    parser.add_argument(
        "--directory",
        type=Path,
        default=IMPORT_DIRECTORY
    )

    parser.add_argument(
        "--commit",
        action="store_true",
        help="Write validated recordings to SQLite"
    )

    args = parser.parse_args()

    print("=" * 65)
    print("DriveSense V1 - Historical Recording Import")
    print("=" * 65)

    print(f"Directory: {args.directory}")

    print(
        "Mode: "
        + (
            "DATABASE IMPORT"
            if args.commit
            else "DRY RUN"
        )
    )

    print()

    committed = False

    try:

        results = load_recordings(
            args.directory
        )

        if not args.commit:

            print()
            print("Validation successful.")
            print("Database modified: NO")
            print("Use --commit to import recordings.")

            return 0

        counters = import_recordings(
            args.directory,
            results
        )

        committed = True

        print_import_report(counters)

        success = print_database_report()

        print()

        if success:

            print("IMPORT SUCCESSFUL")
            print("Original CSV files modified: NO")
            print("Existing live records modified: NO")

            return 0

        print("POST-IMPORT VERIFICATION FAILED")
        print("Import transaction already committed.")

        return 1

    except (
        ValueError,
        OSError,
        sqlite3.Error,
        RuntimeError
    ) as error:

        print()
        print(f"[ERROR] {error}")

        if committed:

            print(
                "Import committed before "
                "reporting failure."
            )

        else:

            print("IMPORT FAILED")
            print(
                "Recording transaction not committed."
            )

        return 1

    finally:

        print("=" * 65)


if __name__ == "__main__":

    raise SystemExit(main())
