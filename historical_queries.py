
"""
DriveSense V1
Historical Data Query Engine

Provides read-only access to imported telemetry,
recording sessions, sensor measurements and
diagnostic events.

Also serves as a foundation for future machine
learning and historical data analysis.
"""

import csv
import io

from contextlib import closing

from database import (
    connect_database,
    SENSOR_FIELDS,
)

from historical_storage import (
    get_historical_statistics,
    verify_historical_integrity,
)


ALLOWED_SOURCES = (
    "Simulation",
    "Emulator",
)


# ==========================================
# INPUT VALIDATION
# ==========================================

def validate_source(source):

    if source is None:
        return None

    for allowed in ALLOWED_SOURCES:

        if source.lower() == allowed.lower():
            return allowed

    raise ValueError(
        f"Unsupported historical source: {source}"
    )


def validate_limit(limit, maximum=100000):

    if not isinstance(limit, int):
        raise ValueError("Limit must be an integer")

    if not 1 <= limit <= maximum:

        raise ValueError(
            f"Limit must be between 1 and {maximum}"
        )

    return limit


def validate_offset(offset):

    if not isinstance(offset, int) or offset < 0:
        raise ValueError("Invalid offset")

    return offset


# ==========================================
# HISTORICAL SUMMARY
# ==========================================

def get_historical_summary():

    statistics = get_historical_statistics()

    with closing(connect_database()) as connection:

        duration = connection.execute("""
            SELECT
                COALESCE(SUM(duration_ms), 0)
            FROM historical_sessions
        """).fetchone()[0]

        severity_rows = connection.execute("""
            SELECT
                severity,
                COUNT(*) AS count
            FROM historical_diagnostic_events
            GROUP BY severity
        """).fetchall()

        fault_rows = connection.execute("""
            SELECT
                fault_code,
                COUNT(*) AS count
            FROM historical_diagnostic_events
            GROUP BY fault_code
            ORDER BY count DESC
        """).fetchall()

    statistics["total_duration_ms"] = duration

    statistics["total_duration_seconds"] = (
        round(duration / 1000, 2)
    )

    statistics["severity_counts"] = {
        row["severity"]: row["count"]
        for row in severity_rows
    }

    statistics["fault_event_counts"] = {
        row["fault_code"]: row["count"]
        for row in fault_rows
    }

    return statistics


# ==========================================
# RECORDING SESSIONS
# ==========================================

def get_historical_sessions(
    source=None,
    limit=100,
    offset=0
):

    source = validate_source(source)
    limit = validate_limit(limit)
    offset = validate_offset(offset)

    conditions = []
    parameters = []

    if source is not None:

        conditions.append("s.source = ?")
        parameters.append(source)

    where = ""

    if conditions:

        where = (
            "WHERE " + " AND ".join(conditions)
        )

    query = f"""
        SELECT
            s.*,
            f.sha256,
            f.batch_id,
            b.imported_at,

            (
                SELECT COUNT(*)
                FROM historical_diagnostic_events e
                WHERE e.session_id = s.id
            ) AS diagnostic_event_count

        FROM historical_sessions s

        JOIN historical_import_files f
            ON f.id = s.import_file_id

        JOIN historical_import_batches b
            ON b.id = f.batch_id

        {where}

        ORDER BY s.id DESC

        LIMIT ? OFFSET ?
    """

    parameters.extend([limit, offset])

    with closing(connect_database()) as connection:

        rows = connection.execute(
            query,
            parameters
        ).fetchall()

    return [dict(row) for row in rows]


def get_historical_session(session_id):

    with closing(connect_database()) as connection:

        row = connection.execute("""
            SELECT
                s.*,
                f.sha256,
                f.batch_id,
                b.imported_at,

                (
                    SELECT COUNT(*)
                    FROM historical_diagnostic_events e
                    WHERE e.session_id = s.id
                ) AS diagnostic_event_count

            FROM historical_sessions s

            JOIN historical_import_files f
                ON f.id = s.import_file_id

            JOIN historical_import_batches b
                ON b.id = f.batch_id

            WHERE s.id = ?
        """, (
            session_id,
        )).fetchone()

    return dict(row) if row else None


def require_session(session_id):

    session = get_historical_session(session_id)

    if session is None:

        raise LookupError(
            f"Historical session {session_id} not found"
        )

    return session


# ==========================================
# TELEMETRY RETRIEVAL
# ==========================================

def get_historical_telemetry(
    session_id,
    limit=10000,
    offset=0,
    include_metadata=True
):

    require_session(session_id)

    limit = validate_limit(limit)
    offset = validate_offset(offset)

    with closing(connect_database()) as connection:

        telemetry_rows = connection.execute("""
            SELECT *
            FROM historical_telemetry
            WHERE session_id = ?
            ORDER BY elapsed_ms ASC
            LIMIT ? OFFSET ?
        """, (
            session_id,
            limit,
            offset
        )).fetchall()

        if not telemetry_rows:
            return []

        records = {}

        for row in telemetry_rows:

            record = dict(row)

            record["elapsed_seconds"] = round(
                record["elapsed_ms"] / 1000,
                3
            )

            record["readiness_valid"] = bool(
                record["readiness_valid"]
            )

            for field in SENSOR_FIELDS:
                record[field] = None

            if include_metadata:

                record["sensor_metadata"] = {
                    field: {
                        "status": "Unknown",
                        "age_ms": None
                    }
                    for field in SENSOR_FIELDS
                }

            records[row["id"]] = record

        sensor_rows = connection.execute("""
            SELECT
                r.telemetry_id,
                r.sensor_name,
                r.value,
                r.status,
                r.age_ms

            FROM historical_sensor_readings r

            JOIN (
                SELECT id
                FROM historical_telemetry
                WHERE session_id = ?
                ORDER BY elapsed_ms ASC
                LIMIT ? OFFSET ?
            ) t

                ON t.id = r.telemetry_id

            ORDER BY r.telemetry_id
        """, (
            session_id,
            limit,
            offset
        )).fetchall()

        for row in sensor_rows:

            record = records[row["telemetry_id"]]
            field = row["sensor_name"]

            if field not in SENSOR_FIELDS:
                continue

            record[field] = row["value"]

            if include_metadata:

                record["sensor_metadata"][field] = {
                    "status": row["status"],
                    "age_ms": row["age_ms"]
                }

    return list(records.values())


# ==========================================
# INDIVIDUAL SENSOR HISTORY
# ==========================================

def get_historical_sensor_history(
    session_id,
    sensor_name,
    limit=10000,
    offset=0
):

    require_session(session_id)

    if sensor_name not in SENSOR_FIELDS:

        raise ValueError(
            f"Unknown sensor: {sensor_name}"
        )

    limit = validate_limit(limit)
    offset = validate_offset(offset)

    with closing(connect_database()) as connection:

        rows = connection.execute("""
            SELECT
                t.elapsed_ms,
                t.sample_uptime_ms,
                t.sequence_number,
                t.engine_state,
                r.value,
                r.status,
                r.age_ms

            FROM historical_telemetry t

            JOIN historical_sensor_readings r
                ON r.telemetry_id = t.id

            WHERE t.session_id = ?
                AND r.sensor_name = ?

            ORDER BY t.elapsed_ms ASC

            LIMIT ? OFFSET ?
        """, (
            session_id,
            sensor_name,
            limit,
            offset
        )).fetchall()

    return [dict(row) for row in rows]


# ==========================================
# DIAGNOSTIC EVENT HISTORY
# ==========================================

def get_historical_events(
    session_id=None,
    source=None,
    severity=None,
    fault_code=None,
    limit=1000,
    offset=0
):

    source = validate_source(source)
    limit = validate_limit(limit)
    offset = validate_offset(offset)

    conditions = []
    parameters = []

    if session_id is not None:

        require_session(session_id)

        conditions.append("e.session_id = ?")
        parameters.append(session_id)

    if source is not None:

        conditions.append("e.source = ?")
        parameters.append(source)

    if severity is not None:

        conditions.append(
            "LOWER(e.severity) = LOWER(?)"
        )

        parameters.append(severity)

    if fault_code is not None:

        conditions.append(
            "UPPER(e.fault_code) = UPPER(?)"
        )

        parameters.append(fault_code)

    where = ""

    if conditions:

        where = (
            "WHERE " + " AND ".join(conditions)
        )

    query = f"""
        SELECT
            e.*,
            f.filename AS event_filename,
            s.filename AS recording_filename

        FROM historical_diagnostic_events e

        JOIN historical_import_files f
            ON f.id = e.import_file_id

        LEFT JOIN historical_sessions s
            ON s.id = e.session_id

        {where}

        ORDER BY
            e.import_file_id ASC,
            e.event_uptime_ms ASC,
            e.event_id ASC

        LIMIT ? OFFSET ?
    """

    parameters.extend([limit, offset])

    with closing(connect_database()) as connection:

        rows = connection.execute(
            query,
            parameters
        ).fetchall()

    events = []

    for row in rows:

        event = dict(row)

        event["transition_value_valid"] = bool(
            event["transition_value_valid"]
        )

        events.append(event)

    return events


# ==========================================
# SESSION SENSOR STATISTICS
# ==========================================

def get_historical_sensor_statistics(session_id):

    require_session(session_id)

    with closing(connect_database()) as connection:

        rows = connection.execute("""
            SELECT
                r.sensor_name,

                COUNT(*) AS total_samples,

                SUM(
                    CASE
                        WHEN r.status = 'Valid'
                            AND r.value IS NOT NULL
                        THEN 1
                        ELSE 0
                    END
                ) AS valid_samples,

                MIN(
                    CASE
                        WHEN r.status = 'Valid'
                        THEN r.value
                    END
                ) AS minimum,

                MAX(
                    CASE
                        WHEN r.status = 'Valid'
                        THEN r.value
                    END
                ) AS maximum,

                AVG(
                    CASE
                        WHEN r.status = 'Valid'
                        THEN r.value
                    END
                ) AS average

            FROM historical_sensor_readings r

            JOIN historical_telemetry t
                ON t.id = r.telemetry_id

            WHERE t.session_id = ?

            GROUP BY r.sensor_name
        """, (
            session_id,
        )).fetchall()

    statistics = {}

    for row in rows:

        item = dict(row)

        total = item["total_samples"]
        valid = item["valid_samples"]

        item["availability_pct"] = (
            round(valid / total * 100, 2)
            if total else 0.0
        )

        for key in (
            "minimum",
            "maximum",
            "average"
        ):

            if item[key] is not None:

                item[key] = round(item[key], 4)

        statistics[item["sensor_name"]] = item

    return statistics


# ==========================================
# SESSION PERFORMANCE STATISTICS
# ==========================================

def get_historical_session_statistics(session_id):

    session = require_session(session_id)

    sensors = get_historical_sensor_statistics(
        session_id
    )

    with closing(connect_database()) as connection:

        speed_rows = connection.execute("""
            SELECT
                t.elapsed_ms,
                t.engine_state,
                r.value AS speed_mph,
                r.status AS speed_status

            FROM historical_telemetry t

            LEFT JOIN historical_sensor_readings r
                ON r.telemetry_id = t.id
                AND r.sensor_name = 'speed_mph'

            WHERE t.session_id = ?

            ORDER BY t.elapsed_ms ASC
        """, (
            session_id,
        )).fetchall()

        state_rows = connection.execute("""
            SELECT
                engine_state,
                COUNT(*) AS count

            FROM historical_telemetry

            WHERE session_id = ?

            GROUP BY engine_state
        """, (
            session_id,
        )).fetchall()

        event_rows = connection.execute("""
            SELECT
                severity,
                COUNT(*) AS count

            FROM historical_diagnostic_events

            WHERE session_id = ?

            GROUP BY severity
        """, (
            session_id,
        )).fetchall()

    distance_miles = 0.0
    idle_seconds = 0.0
    moving_seconds = 0.0
    covered_seconds = 0.0
    excluded_seconds = 0.0

    for index in range(1, len(speed_rows)):

        previous = speed_rows[index - 1]
        current = speed_rows[index]

        delta_seconds = (
            current["elapsed_ms"]
            - previous["elapsed_ms"]
        ) / 1000

        if delta_seconds <= 0:
            continue

        if delta_seconds > 5:

            excluded_seconds += delta_seconds
            continue

        if (
            previous["speed_status"] != "Valid"
            or current["speed_status"] != "Valid"
            or previous["speed_mph"] is None
            or current["speed_mph"] is None
            or previous["speed_mph"] < 0
            or current["speed_mph"] < 0
        ):

            excluded_seconds += delta_seconds
            continue

        average_speed = (
            previous["speed_mph"]
            + current["speed_mph"]
        ) / 2

        distance_miles += (
            average_speed
            * delta_seconds
            / 3600
        )

        covered_seconds += delta_seconds

        if average_speed >= 1:

            moving_seconds += delta_seconds

        elif (
            previous["engine_state"] == "Idling"
            and current["engine_state"] == "Idling"
        ):

            idle_seconds += delta_seconds

    observed_seconds = (
        covered_seconds + excluded_seconds
    )

    coverage_pct = (
        covered_seconds / observed_seconds * 100
        if observed_seconds else 0.0
    )

    average_speed_mph = (
        distance_miles / (covered_seconds / 3600)
        if covered_seconds else None
    )

    return {
        "session_id": session_id,
        "filename": session["filename"],
        "source": session["source"],

        "sample_count": session["sample_count"],

        "duration_seconds": round(
            session["duration_ms"] / 1000,
            3
        ),

        "distance_miles": round(
            distance_miles,
            4
        ),

        "average_speed_mph": (
            round(average_speed_mph, 2)
            if average_speed_mph is not None
            else None
        ),

        "moving_seconds": round(
            moving_seconds,
            3
        ),

        "idle_seconds": round(
            idle_seconds,
            3
        ),

        "covered_seconds": round(
            covered_seconds,
            3
        ),

        "excluded_seconds": round(
            excluded_seconds,
            3
        ),

        "coverage_pct": round(
            coverage_pct,
            2
        ),

        "engine_state_counts": {
            row["engine_state"]: row["count"]
            for row in state_rows
        },

        "diagnostic_severity_counts": {
            row["severity"]: row["count"]
            for row in event_rows
        },

        "diagnostic_event_count": (
            session["diagnostic_event_count"]
        ),

        "sensor_statistics": sensors,
    }


# ==========================================
# CSV EXPORT
# ==========================================

def export_historical_session_csv(session_id):

    session = require_session(session_id)

    columns = [
        "session_id",
        "source",
        "elapsed_ms",
        "sample_uptime_ms",
        "telemetry_timestamp_ms",
        "sequence_number",
        "engine_state",
    ]

    for field in SENSOR_FIELDS:

        columns.extend([
            field,
            f"{field}_status",
            f"{field}_age_ms",
        ])

    columns.extend([
        "readiness_bits",
        "readiness_valid",
        "readiness_age_ms",
    ])

    output = io.StringIO(newline="")

    writer = csv.DictWriter(
        output,
        fieldnames=columns
    )

    writer.writeheader()

    offset = 0
    page_size = 1000

    while True:

        records = get_historical_telemetry(
            session_id,
            limit=page_size,
            offset=offset,
            include_metadata=True
        )

        if not records:
            break

        for record in records:

            row = {
                "session_id": session_id,
                "source": session["source"],

                "elapsed_ms": record["elapsed_ms"],

                "sample_uptime_ms": (
                    record["sample_uptime_ms"]
                ),

                "telemetry_timestamp_ms": (
                    record["telemetry_timestamp_ms"]
                ),

                "sequence_number": (
                    record["sequence_number"]
                ),

                "engine_state": record["engine_state"],

                "readiness_bits": (
                    record["readiness_bits"]
                ),

                "readiness_valid": int(
                    record["readiness_valid"]
                ),

                "readiness_age_ms": (
                    record["readiness_age_ms"]
                ),
            }

            for field in SENSOR_FIELDS:

                metadata = (
                    record["sensor_metadata"][field]
                )

                row[field] = record[field]

                row[f"{field}_status"] = (
                    metadata["status"]
                )

                row[f"{field}_age_ms"] = (
                    metadata["age_ms"]
                )

            writer.writerow(row)

        offset += len(records)

        if len(records) < page_size:
            break

    return output.getvalue()


# ==========================================
# SELF-TEST
# ==========================================

def main():

    print("=" * 65)
    print("DriveSense V1 - Historical Query Engine")
    print("=" * 65)

    summary = get_historical_summary()

    print()
    print("HISTORICAL SUMMARY")
    print("-" * 65)

    for key, value in summary.items():

        print(
            f"{key.replace('_', ' ').title():<28}"
            f"{value}"
        )

    sessions = get_historical_sessions()

    print()
    print("RECORDING SESSIONS")
    print("-" * 65)

    for session in sessions:

        print(
            f"ID: {session['id']:<3} "
            f"{session['filename']:<16} "
            f"{session['source']:<12} "
            f"Samples: {session['sample_count']:<5} "
            f"Events: {session['diagnostic_event_count']}"
        )

    if not sessions:

        print()
        print("No historical sessions available.")

        return 1

    # Select the longest recording by sample count.

    selected = max(
        sessions,
        key=lambda item: item["sample_count"]
    )

    session_id = selected["id"]

    print()
    print("SESSION ANALYSIS")
    print("-" * 65)

    statistics = get_historical_session_statistics(
        session_id
    )

    for key, value in statistics.items():

        if key == "sensor_statistics":
            continue

        print(
            f"{key.replace('_', ' ').title():<28}"
            f"{value}"
        )

    print()
    print("SENSOR STATISTICS")
    print("-" * 65)

    important_sensors = [
        "speed_mph",
        "engine_rpm",
        "coolant_temp_f",
        "adapter_voltage",
        "engine_load_pct",
    ]

    for field in important_sensors:

        sensor = statistics[
            "sensor_statistics"
        ].get(field)

        if sensor is None:
            continue

        print(
            f"{field:<22} "
            f"Min: {str(sensor['minimum']):<9} "
            f"Max: {str(sensor['maximum']):<9} "
            f"Avg: {sensor['average']}"
        )

    telemetry = get_historical_telemetry(
        session_id,
        limit=5
    )

    print()
    print("TELEMETRY RETRIEVAL TEST")
    print("-" * 65)

    for record in telemetry:

        print(
            f"Time: {record['elapsed_seconds']:>8.3f}s "
            f"RPM: {str(record['engine_rpm']):<10} "
            f"Speed: {record['speed_mph']}"
        )

    sensor_history = get_historical_sensor_history(
        session_id,
        "coolant_temp_f",
        limit=5
    )

    print()
    print("INDIVIDUAL SENSOR QUERY")
    print("-" * 65)

    print(
        f"Coolant samples retrieved: "
        f"{len(sensor_history)}"
    )

    events = get_historical_events()

    print()
    print("DIAGNOSTIC EVENT HISTORY")
    print("-" * 65)

    for event in events:

        print(
            f"{event['event_filename']:<16} "
            f"{event['fault_code']:<25} "
            f"{event['severity']:<10} "
            f"{event['event_type']}"
        )

    csv_content = export_historical_session_csv(
        session_id
    )

    exported_rows = list(
        csv.DictReader(io.StringIO(csv_content))
    )

    print()
    print("CSV EXPORT TEST")
    print("-" * 65)

    print(
        f"Exported rows: {len(exported_rows)}"
    )

    print(
        f"Expected rows: {selected['sample_count']}"
    )

    export_ok = (
        len(exported_rows)
        == selected["sample_count"]
    )

    telemetry_ok = (
        len(telemetry)
        == min(5, selected["sample_count"])
    )

    sensor_query_ok = (
        len(sensor_history)
        == min(5, selected["sample_count"])
    )

    statistics_ok = (
        len(statistics["sensor_statistics"])
        == len(SENSOR_FIELDS)
    )

    verification = verify_historical_integrity()

    integrity_ok = (
        verification["integrity"] == ["ok"]
    )

    foreign_keys_ok = (
        not verification["foreign_key_errors"]
    )

    checks = {
        "Telemetry retrieval": telemetry_ok,
        "Sensor history": sensor_query_ok,
        "Sensor statistics": statistics_ok,
        "CSV export": export_ok,
        "SQLite integrity": integrity_ok,
        "Foreign key integrity": foreign_keys_ok,
    }

    print()
    print("FINAL VERIFICATION")
    print("-" * 65)

    for label, passed in checks.items():

        print(
            f"{label:<28}"
            f"{'PASS' if passed else 'FAIL'}"
        )

    print()

    if all(checks.values()):

        print("HISTORICAL QUERY ENGINE READY")
        print("Database records modified: NO")
        print("=" * 65)

        return 0

    print("HISTORICAL QUERY ENGINE TEST FAILED")
    print("=" * 65)

    return 1


if __name__ == "__main__":

    raise SystemExit(main())
