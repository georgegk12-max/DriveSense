
import argparse
import csv
import math
import re
import hashlib

from pathlib import Path

from database import (
    SENSOR_FIELDS,
    ENGINE_STATES,
    SENSOR_STATUSES,
    DIAGNOSTIC_SEVERITIES,
    DIAGNOSTIC_EVENT_TYPES,
    FAULT_STATES,
    TELEMETRY_CSV_VERSION,
    EVENT_CSV_VERSION,
    normalize_choice,
    normalize_source,
    normalize_engine_state,
    normalize_sensor_status,
)


# ========================================
# CONFIGURATION
# ========================================

IMPORT_DIRECTORY = (
    Path(__file__).resolve().parent / "sd_imports"
)

ALLOWED_SOURCES = (
    "Simulation",
    "Emulator",
)

FILENAME_PATTERN = re.compile(
    r"^(SIM|EMU|EVT)_(\d{5})\.csv$",
    re.IGNORECASE
)


# Firmware CSV names that differ from
# Python database sensor names.

CSV_SENSOR_ALIASES = {
    "throttle_position_pct": "throttle_pct",
    "control_module_voltage": "ecu_voltage",
    "fuel_rail_gauge_pressure_kpa": "fuel_rail_gauge_kpa",
    "fuel_rail_absolute_pressure_kpa": "fuel_rail_absolute_kpa",
    "malfunction_indicator": "mil",
}

SENSOR_MAPPING = {
    field: CSV_SENSOR_ALIASES.get(field, field)
    for field in SENSOR_FIELDS
}


# ========================================
# CSV SCHEMAS
# ========================================

TELEMETRY_COLUMNS = [
    "schema_version",
    "session_id",
    "elapsed_ms",
    "sample_uptime_ms",
    "telemetry_timestamp_ms",
    "sequence_number",
    "source",
    "engine_state",
]

for csv_field in SENSOR_MAPPING.values():

    TELEMETRY_COLUMNS.extend([
        csv_field,
        f"{csv_field}_status",
        f"{csv_field}_age_ms",
    ])

TELEMETRY_COLUMNS.extend([
    "readiness_bits",
    "readiness_valid",
    "readiness_age_ms",
])


EVENT_COLUMNS = [
    "schema_version",
    "event_log_id",
    "event_id",
    "event_uptime_ms",
    "write_uptime_ms",
    "source",
    "session_id",
    "session_filename",
    "event_type",
    "fault_code",
    "severity",
    "previous_severity",
    "fault_state",
    "previous_state",
    "first_detected_ms",
    "activated_ms",
    "last_detected_ms",
    "active_duration_ms",
    "occurrence_count",
    "measured_value",
    "threshold_value",
    "transition_value",
    "transition_value_valid",
    "title",
    "description",
    "recommendation",
]

assert len(TELEMETRY_COLUMNS) == 110
assert len(EVENT_COLUMNS) == 26


# ========================================
# VALUE VALIDATION
# ========================================

def parse_uint(
    value,
    maximum=4294967295,
    optional=False,
    allow_hex=False
):

    value = str(value).strip()

    if not value:

        if optional:
            return None

        raise ValueError("Missing integer value")

    base = 10

    if allow_hex and value.lower().startswith("0x"):
        base = 16

    number = int(value, base)

    if number < 0 or number > maximum:
        raise ValueError(
            f"Integer outside valid range: {number}"
        )

    return number


def parse_float(value):

    value = str(value).strip()

    if not value:
        return None

    number = float(value)

    if not math.isfinite(number):
        raise ValueError(
            f"Non-finite measurement: {value}"
        )

    return number


def parse_boolean(value):

    value = str(value).strip().lower()

    if value in ("1", "true"):
        return True

    if value in ("0", "false"):
        return False

    raise ValueError(
        f"Invalid boolean: {value}"
    )


def parse_source(value):

    source = normalize_source(value)

    if source not in ALLOWED_SOURCES:
        raise ValueError(
            f"Unsupported import source: {source}"
        )

    return source


# ========================================
# FILE IDENTIFICATION
# ========================================

def identify_file(path):

    match = FILENAME_PATTERN.fullmatch(path.name)

    if not match:
        raise ValueError(
            f"Unsupported filename: {path.name}"
        )

    prefix = match.group(1).upper()
    file_id = int(match.group(2))

    if file_id == 0:
        raise ValueError("File ID cannot be zero")

    return prefix, file_id


def calculate_file_hash(path):

    digest = hashlib.sha256()

    with path.open("rb") as file:

        for chunk in iter(
            lambda: file.read(65536),
            b""
        ):
            digest.update(chunk)

    return digest.hexdigest()


# ========================================
# TELEMETRY PARSING
# ========================================

def parse_telemetry_row(row, prefix, file_id):

    version = parse_uint(
        row["schema_version"],
        maximum=65535
    )

    if version != TELEMETRY_CSV_VERSION:
        raise ValueError(
            f"Unsupported telemetry schema: {version}"
        )

    session_id = parse_uint(
        row["session_id"],
        maximum=99999
    )

    if session_id != file_id:
        raise ValueError("Session ID mismatch")

    source = parse_source(row["source"])

    expected_source = (
        "Simulation"
        if prefix == "SIM"
        else "Emulator"
    )

    if source != expected_source:
        raise ValueError("Filename/source mismatch")

    data = {
        "firmware_schema_version": version,
        "firmware_session_id": session_id,
        "source": source,

       "engine_state": normalize_engine_state(
    "EngineOff"
    if row["engine_state"].strip().lower() == "off"
    else row["engine_state"]
),

        "elapsed_ms": parse_uint(
            row["elapsed_ms"]
        ),

        "sample_uptime_ms": parse_uint(
            row["sample_uptime_ms"]
        ),

        "telemetry_timestamp_ms": parse_uint(
            row["telemetry_timestamp_ms"]
        ),

        "sequence_number": parse_uint(
            row["sequence_number"]
        ),

        "readiness_bits": parse_uint(
            row["readiness_bits"],
            optional=True,
            allow_hex=True
        ),

        "readiness_valid": parse_boolean(
            row["readiness_valid"]
        ),

        "readiness_age_ms": parse_uint(
            row["readiness_age_ms"],
            optional=True
        ),

        "sensor_metadata": {},
    }

    if data["readiness_valid"]:

        if data["readiness_bits"] is None:
            raise ValueError(
                "Missing valid readiness bits"
            )

        if data["readiness_age_ms"] is None:
            raise ValueError(
                "Missing readiness age"
            )

    for field, csv_field in SENSOR_MAPPING.items():

        value = parse_float(
            row[csv_field]
        )

        status = normalize_sensor_status(
            row[f"{csv_field}_status"]
        )

        age = parse_uint(
            row[f"{csv_field}_age_ms"],
            optional=True
        )

        if status == "Valid":

            if value is None:
                raise ValueError(
                    f"Missing valid measurement: {field}"
                )

            if age is None:
                raise ValueError(
                    f"Missing sensor age: {field}"
                )

        data[field] = value

        data["sensor_metadata"][field] = {
            "status": status,
            "age_ms": age,
        }

    return data


# ========================================
# DIAGNOSTIC EVENT PARSING
# ========================================

def parse_event_row(row, file_id):

    version = parse_uint(
        row["schema_version"],
        maximum=65535
    )

    if version != EVENT_CSV_VERSION:
        raise ValueError(
            f"Unsupported event schema: {version}"
        )

    event_log_id = parse_uint(
        row["event_log_id"],
        maximum=99999
    )

    if event_log_id != file_id:
        raise ValueError("Event log ID mismatch")

    data = {
        "firmware_schema_version": version,
        "event_log_id": event_log_id,

        "source": parse_source(
            row["source"]
        ),

        "firmware_session_id": parse_uint(
            row["session_id"],
            maximum=99999,
            optional=True
        ),

        "session_filename": (
            row["session_filename"]
            .strip()
            .lstrip("/")
        ),

        "event_type": normalize_choice(
            row["event_type"],
            DIAGNOSTIC_EVENT_TYPES
        ),

        "fault_code": row["fault_code"].strip(),

        "severity": normalize_choice(
            row["severity"],
            DIAGNOSTIC_SEVERITIES
        ),

        "previous_severity": normalize_choice(
            row["previous_severity"],
            DIAGNOSTIC_SEVERITIES
        ),

        "fault_state": normalize_choice(
            row["fault_state"],
            FAULT_STATES
        ),

        "previous_state": normalize_choice(
            row["previous_state"],
            FAULT_STATES
        ),

        "transition_value_valid": parse_boolean(
            row["transition_value_valid"]
        ),

        "title": row["title"],
        "description": row["description"],
        "recommendation": row["recommendation"],
    }

    integer_fields = (
        "event_id",
        "event_uptime_ms",
        "write_uptime_ms",
        "first_detected_ms",
        "activated_ms",
        "last_detected_ms",
        "active_duration_ms",
        "occurrence_count",
    )

    for field in integer_fields:

        data[field] = parse_uint(
            row[field]
        )

    float_fields = (
        "measured_value",
        "threshold_value",
        "transition_value",
    )

    for field in float_fields:

        data[field] = parse_float(
            row[field]
        )

    if not data["fault_code"]:
        raise ValueError("Missing fault code")

    if (
        data["transition_value_valid"]
        and data["transition_value"] is None
    ):
        raise ValueError(
            "Missing valid transition measurement"
        )

    return data


# ========================================
# FILE VALIDATION
# ========================================

def validate_file(path):

    prefix, file_id = identify_file(path)

    expected_columns = (
        EVENT_COLUMNS
        if prefix == "EVT"
        else TELEMETRY_COLUMNS
    )

    records = []
    previous_elapsed = None
    event_ids = set()

    with path.open(
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        reader = csv.DictReader(
            file,
            strict=True
        )

        if reader.fieldnames != expected_columns:

            raise ValueError(
                "CSV header does not match "
                "the expected firmware schema"
            )

        for row in reader:

            try:

                if None in row or any(
                    value is None
                    for value in row.values()
                ):
                    raise ValueError(
                        "Incorrect column count"
                    )

                if prefix == "EVT":

                    data = parse_event_row(
                        row,
                        file_id
                    )

                    event_id = data["event_id"]

                    if event_id in event_ids:
                        raise ValueError(
                            f"Duplicate event ID: {event_id}"
                        )

                    event_ids.add(event_id)

                else:

                    data = parse_telemetry_row(
                        row,
                        prefix,
                        file_id
                    )

                    elapsed = data["elapsed_ms"]

                    if (
                        previous_elapsed is not None
                        and elapsed <= previous_elapsed
                    ):
                        raise ValueError(
                            "Non-increasing elapsed time"
                        )

                    previous_elapsed = elapsed

                records.append(data)

            except (ValueError, TypeError) as error:

                raise ValueError(
                    f"Line {reader.line_num}: {error}"
                ) from error

    return {
        "filename": path.name,
        "prefix": prefix,
        "file_id": file_id,
        "sha256": calculate_file_hash(path),
        "records": records,
    }


# ========================================
# SESSION ASSOCIATION VALIDATION
# ========================================

def validate_associations(results):

    sessions = {
        result["filename"].upper(): result
        for result in results
        if result["prefix"] != "EVT"
    }

    linked = 0
    unlinked = 0
    warnings = []

    for result in results:

        if result["prefix"] != "EVT":
            continue

        for event in result["records"]:

            filename = event["session_filename"]

            if not filename:

                unlinked += 1
                continue

            session = sessions.get(
                filename.upper()
            )

            if session is None:

                warnings.append(
                    f"{result['filename']}: "
                    f"Missing session {filename}"
                )

                unlinked += 1
                continue

            if (
                event["firmware_session_id"]
                != session["file_id"]
            ):
                raise ValueError(
                    f"Event/session ID mismatch: "
                    f"{result['filename']}"
                )

            expected_source = (
                "Simulation"
                if session["prefix"] == "SIM"
                else "Emulator"
            )

            if event["source"] != expected_source:
                raise ValueError(
                    f"Event/session source mismatch: "
                    f"{result['filename']}"
                )

            linked += 1

    return linked, unlinked, warnings


# ========================================
# DIRECTORY VALIDATION
# ========================================

def validate_directory(directory):

    if not directory.is_dir():
        raise ValueError(
            f"Directory not found: {directory}"
        )

    files = sorted(directory.glob("*.csv"))

    if not files:
        raise ValueError("No CSV files found")

    results = []
    errors = []

    print("=" * 65)
    print("DriveSense V1 - SD Card Import Validator")
    print("=" * 65)

    print(f"Directory: {directory}")
    print(f"CSV files found: {len(files)}")
    print("Mode: DRY RUN")
    print()

    for path in files:

        try:

            result = validate_file(path)

            results.append(result)

            count = len(result["records"])

            print(
                f"[PASS] {path.name:<18}"
                f" {count:>5} records"
            )

        except (ValueError, OSError, csv.Error) as error:

            errors.append(
                f"{path.name}: {error}"
            )

            print(
                f"[FAIL] {path.name}: {error}"
            )

    telemetry_files = [
        result
        for result in results
        if result["prefix"] != "EVT"
    ]

    event_files = [
        result
        for result in results
        if result["prefix"] == "EVT"
    ]

    telemetry_count = sum(
        len(result["records"])
        for result in telemetry_files
    )

    event_count = sum(
        len(result["records"])
        for result in event_files
    )

    try:

        linked, unlinked, warnings = (
            validate_associations(results)
        )

    except ValueError as error:

        errors.append(str(error))
        linked = 0
        unlinked = 0
        warnings = []

    print()
    print("=" * 65)
    print("VALIDATION SUMMARY")
    print("=" * 65)

    print(f"Files discovered:       {len(files)}")
    print(f"Files validated:        {len(results)}")
    print(f"Telemetry files:        {len(telemetry_files)}")
    print(f"Diagnostic files:       {len(event_files)}")
    print(f"Telemetry records:      {telemetry_count}")
    print(f"Diagnostic events:      {event_count}")
    print(f"Linked events:          {linked}")
    print(f"Unlinked events:        {unlinked}")
    print(f"Validation errors:      {len(errors)}")
    print(f"Warnings:               {len(warnings)}")

    for warning in warnings:
        print(f"[WARNING] {warning}")

    for error in errors:
        print(f"[ERROR] {error}")

    print()

    if errors:

        print("VALIDATION FAILED")

    else:

        print("VALIDATION SUCCESSFUL")

    print("Database modified: NO")
    print("Original CSV files modified: NO")
    print("=" * 65)

    return not errors


# ========================================
# COMMAND LINE ENTRY POINT
# ========================================

def main():

    parser = argparse.ArgumentParser(
        description="DriveSense SD card validator"
    )

    parser.add_argument(
        "--directory",
        type=Path,
        default=IMPORT_DIRECTORY
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate without modifying the database"
    )

    args = parser.parse_args()

    try:

        success = validate_directory(
            args.directory
        )

    except (ValueError, OSError) as error:

        print(f"[ERROR] {error}")
        return 1

    return 0 if success else 1


if __name__ == "__main__":

    raise SystemExit(main())
