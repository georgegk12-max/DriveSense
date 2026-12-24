
import csv
import io
import math

from datetime import datetime
from pathlib import Path

from fastapi import FastAPI, Query, HTTPException
from fastapi.responses import FileResponse, Response

from database import (
    initialize_database,
    get_recent_telemetry,
    get_total_readings,
    start_trip,
    end_trip,
    get_active_trip,
    get_trip,
    get_all_trips,
    get_trip_telemetry,
    get_sensor_metadata,
    get_database_statistics,
    get_diagnostic_events,
    get_diagnostic_event_count,
    normalize_source,
    SENSOR_FIELDS,
    DATA_SOURCES,
    ENGINE_STATES,
    SENSOR_STATUSES,
    DIAGNOSTIC_SEVERITIES,
    DIAGNOSTIC_EVENT_TYPES,
)


from trip_manager import calculate_trip_statistics
from historical_storage import initialize_historical_storage
from historical_api import router as historical_router
from ai.prediction_api import router as prediction_router

import uvicorn



# ========================================
# APPLICATION CONFIGURATION
# ========================================

BASE_DIR = Path(__file__).resolve().parent

API_VERSION = "1.2.0"

TELEMETRY_STALE_AFTER_SEC = 5

initialize_database()
initialize_historical_storage()



app = FastAPI(
    title="DriveSense API",
    description=(
        "Automotive Telemetry and Diagnostics System"
    ),
    version=API_VERSION
)


app.include_router(historical_router)
app.include_router(prediction_router)


@app.get("/prediction", include_in_schema=False)
def prediction_dashboard():
    path = BASE_DIR / "prediction_dashboard.html"
    if not path.is_file():
        raise HTTPException(status_code=503, detail="Prediction dashboard not installed yet")
    return FileResponse(path)


@app.get("/historical", include_in_schema=False)
def historical_dashboard():
    return FileResponse(
        BASE_DIR / "historical_dashboard.html"
    )




# ========================================
# SENSOR DEFINITIONS
# ========================================

SENSOR_DEFINITIONS = {

    "speed_mph": (
        "Vehicle Speed", "mph", "Engine"
    ),

    "engine_rpm": (
        "Engine Speed", "RPM", "Engine"
    ),

    "engine_load_pct": (
        "Engine Load", "%", "Engine"
    ),

    "throttle_position_pct": (
        "Throttle Position", "%", "Engine"
    ),

    "timing_advance_deg": (
        "Timing Advance", "deg", "Engine"
    ),

    "engine_runtime_sec": (
        "Engine Runtime", "s", "Engine"
    ),

    "coolant_temp_f": (
        "Coolant Temperature", "F", "Temperature"
    ),

    "intake_air_temp_f": (
        "Intake Air Temperature", "F", "Temperature"
    ),

    "ambient_temp_f": (
        "Ambient Temperature", "F", "Temperature"
    ),

    "catalyst_temp_f": (
        "Catalyst Temperature", "F", "Temperature"
    ),

    "adapter_voltage": (
        "Adapter Voltage", "V", "Electrical"
    ),

    "control_module_voltage": (
        "Control Module Voltage", "V", "Electrical"
    ),

    "manifold_pressure_kpa": (
        "Manifold Pressure", "kPa", "Air Intake"
    ),

    "mass_airflow_gps": (
        "Mass Airflow", "g/s", "Air Intake"
    ),

    "fuel_level_pct": (
        "Fuel Level", "%", "Fuel"
    ),

    "short_term_fuel_trim_pct": (
        "Short-Term Fuel Trim", "%", "Fuel"
    ),

    "long_term_fuel_trim_pct": (
        "Long-Term Fuel Trim", "%", "Fuel"
    ),

    "fuel_rail_gauge_pressure_kpa": (
        "Fuel Rail Gauge Pressure", "kPa", "Fuel"
    ),

    "fuel_rail_absolute_pressure_kpa": (
        "Fuel Rail Absolute Pressure", "kPa", "Fuel"
    ),

    "commanded_fuel_pressure_kpa": (
        "Commanded Fuel Pressure", "kPa", "Fuel"
    ),

    "fuel_rate_lph": (
        "Fuel Consumption Rate", "L/h", "Fuel"
    ),

    "fuel_system_status": (
        "Fuel System Status", "raw", "Fuel"
    ),

    "reference_torque_nm": (
        "Reference Torque", "Nm", "Torque"
    ),

    "actual_torque_pct": (
        "Actual Torque", "%", "Torque"
    ),

    "requested_torque_pct": (
        "Requested Torque", "%", "Torque"
    ),

    "commanded_egr_pct": (
        "Commanded EGR", "%", "Emissions"
    ),

    "egr_error_pct": (
        "EGR Error", "%", "Emissions"
    ),

    "malfunction_indicator": (
        "Check Engine Light", "boolean", "Diagnostics"
    ),

    "trouble_code_count": (
        "Trouble Code Count", "count", "Diagnostics"
    ),

    "odometer_km": (
        "Odometer", "km", "Vehicle History"
    ),

    "distance_since_clear_km": (
        "Distance Since DTC Clear", "km",
        "Vehicle History"
    ),

    "warmup_cycles_since_clear": (
        "Warmup Cycles Since Clear", "count",
        "Vehicle History"
    ),

    "distance_with_mil_km": (
        "Distance With MIL Active", "km",
        "Vehicle History"
    ),
}


assert set(SENSOR_DEFINITIONS) == set(SENSOR_FIELDS)


# ========================================
# API HELPERS
# ========================================

def validate_source(source):

    if source is None:
        return None

    try:

        return normalize_source(source)

    except ValueError as error:

        raise HTTPException(
            status_code=422,
            detail=str(error)
        )


def require_trip(trip_id):

    trip = get_trip(trip_id)

    if trip is None:

        raise HTTPException(
            status_code=404,
            detail="Trip not found."
        )

    return trip


def valid_numeric_values(readings, field):

    values = []

    for reading in readings:

        value = reading.get(field)

        if value is None:
            continue

        if isinstance(value, bool):
            continue

        if not isinstance(value, (int, float)):
            continue

        if not math.isfinite(value):
            continue

        values.append(value)

    return values


def safe_average(values):

    if not values:
        return None

    return round(
        sum(values) / len(values),
        2
    )


def safe_maximum(values):

    if not values:
        return None

    return max(values)


def get_sample_age_seconds(reading):

    if not reading:
        return None

    timestamp = reading.get("timestamp")

    if not timestamp:
        return None

    try:

        sample_time = datetime.fromisoformat(
            timestamp
        )

        if sample_time.tzinfo is None:

            now = datetime.now()

        else:

            now = datetime.now(
                sample_time.tzinfo
            )

        age = (
            now - sample_time
        ).total_seconds()

        if age < 0:
            return None

        return round(age, 2)

    except (ValueError, TypeError):

        return None


def get_connection_status(reading):

    age = get_sample_age_seconds(reading)

    if age is None:
        return "Unknown"

    if age > TELEMETRY_STALE_AFTER_SEC:
        return "Stale"

    return "Receiving"


def readiness_monitors(bits):
    """Decode supported Mode 01 PID 01 monitors (SAE J1979, Table B2)."""
    if type(bits) is not int or not 0 <= bits <= 0xFFFFFFFF:
        return {}
    _, b, c, d = bits.to_bytes(4, "big")
    continuous = ("Misfire", "Fuel system", "Components")
    if b & 8:
        periodic = ("NMHC catalyst", "NOx aftertreatment", None, "Boost pressure",
                    None, "Exhaust gas sensor", "Particulate filter", "EGR/VVT")
    else:
        periodic = ("Catalyst", "Heated catalyst", "Evaporative system", "Secondary air",
                    "A/C refrigerant", "Oxygen sensor", "Oxygen sensor heater", "EGR/VVT")
    return {
        name: "Incomplete" if incomplete & (1 << i) else "Complete"
        for labels, supported, incomplete in [(continuous, b, b >> 4), (periodic, c, d)]
        for i, name in enumerate(labels)
        if name and supported & (1 << i)
    }


def build_detailed_telemetry(reading):

    metadata = get_sensor_metadata(
        reading["id"]
    )

    sample_age = get_sample_age_seconds(
        reading
    )

    sensors = {}

    status_counts = {
        status: 0
        for status in SENSOR_STATUSES
    }

    for field in SENSOR_FIELDS:

        label, unit, category = (
            SENSOR_DEFINITIONS[field]
        )

        details = metadata.get(
            field,
            {
                "status": "Unknown",
                "age_ms": None,
            }
        )

        sensor_status = details["status"]

        value = reading.get(field)

        age_ms = details["age_ms"]

        # Preserve legacy voltage display.
        # Do not invent historical sensor metadata.

        if (
            field == "adapter_voltage"
            and value is None
            and reading.get("source") == "Unknown"
        ):

            value = reading.get(
                "battery_voltage"
            )

        sensors[field] = {
            "label": label,
            "unit": unit,
            "category": category,
            "value": value,
            "status": sensor_status,
            "age_ms": age_ms,
        }

        if sensor_status in status_counts:

            status_counts[sensor_status] += 1

    return {
        "status": "ok",

        "id": reading["id"],

        "timestamp": reading["timestamp"],

        "source": reading.get(
            "source", "Unknown"
        ),

        "engine_state": reading.get(
            "engine_state", "Unknown"
        ),

        "driving_mode": reading.get(
            "driving_mode", "Unknown"
        ),

        "trip_id": reading.get("trip_id"),

        "sequence_number": reading.get(
            "sequence_number"
        ),

        "sample_uptime_ms": reading.get(
            "sample_uptime_ms"
        ),

        "sample_age_seconds": sample_age,

        "connection_status": (
            get_connection_status(reading)
        ),

        "supported_sensor_fields": len(
            SENSOR_FIELDS
        ),

        "sensor_status_counts": status_counts,

        "readiness": {
            "monitors": (
                readiness_monitors(reading.get("readiness_bits"))
                if reading.get("readiness_valid") else {}
            ),
            "bits": reading.get(
                "readiness_bits"
            ),

            "valid": bool(
                reading.get("readiness_valid")
            ),

            "age_ms": reading.get(
                "readiness_age_ms"
            ),
        },

        "sensors": sensors,
    }


# ========================================
# DASHBOARD
# ========================================

@app.get("/")
def dashboard():

    return FileResponse(
        BASE_DIR / "dashboard.html"
    )


# ========================================
# SYSTEM STATUS
# ========================================

@app.get("/api/status")
def status():

    readings = get_recent_telemetry(1)

    latest = (
        readings[0]
        if readings
        else None
    )

    return {
        "project": "DriveSense V1",

        "status": "online",

        "version": API_VERSION,

        # Retained for the original dashboard.
        "data_source": "simulator",

        "latest_data_source": (
            latest.get("source", "Unknown")
            if latest
            else "Unknown"
        ),

        "trip_tracking": True,

        "supported_sensor_fields": len(
            SENSOR_FIELDS
        ),

        "available_sources": list(
            DATA_SOURCES
        ),

        "connection_status": (
            get_connection_status(latest)
        ),

        "sample_age_seconds": (
            get_sample_age_seconds(latest)
        ),

        "sensor_metadata_supported": True,

        "diagnostic_history_supported": True,

        "diagnostic_engine_integrated": False,

        "sd_import_supported": True,
"historical_storage_supported": True,
"historical_analytics_supported": True,
"historical_dashboard_supported": True,
"historical_diagnostics_supported": True,
"predictive_ai_supported": True,
        "predictive_ai_experimental": True,
        "live_prediction_enabled": False,
        "real_vehicle_prediction_validated": False,
"embedded_ai_supported": False,

        "vehicle_ingestion_enabled": False,

        "development_mode": "Bench",
    }


@app.get("/api/database/status")
def database_status():

    return get_database_statistics()


# ========================================
# TELEMETRY DEFINITIONS
# ========================================

@app.get("/api/telemetry/sensors")
def sensor_definitions():

    sensors = []

    for field in SENSOR_FIELDS:

        label, unit, category = (
            SENSOR_DEFINITIONS[field]
        )

        sensors.append({
            "field": field,
            "label": label,
            "unit": unit,
            "category": category,
        })

    return {
        "sensor_count": len(sensors),

        "sensors": sensors,

        "sensor_statuses": list(
            SENSOR_STATUSES
        ),

        "engine_states": list(
            ENGINE_STATES
        ),

        "data_sources": list(
            DATA_SOURCES
        ),
    }


# ========================================
# LATEST TELEMETRY
# ========================================

@app.get("/api/telemetry/latest")
def latest_telemetry(
    source: str | None = Query(default=None)
):

    source = validate_source(source)

    readings = get_recent_telemetry(
        1,
        source=source
    )

    if not readings:

        return {
            "status": "No telemetry available"
        }

    return readings[0]


@app.get("/api/telemetry/latest/detailed")
def latest_detailed_telemetry(
    source: str | None = Query(default=None)
):

    source = validate_source(source)

    readings = get_recent_telemetry(
        1,
        source=source
    )

    if not readings:

        return {
            "status": "No telemetry available"
        }

    return build_detailed_telemetry(
        readings[0]
    )


# ========================================
# TELEMETRY HISTORY
# ========================================

@app.get("/api/telemetry/history")
def telemetry_history(
    limit: int = Query(
        default=50,
        ge=1,
        le=1000
    ),

    source: str | None = Query(
        default=None
    )
):

    source = validate_source(source)

    return get_recent_telemetry(
        limit,
        source=source
    )


# ========================================
# GLOBAL STATISTICS
# ========================================

@app.get("/api/statistics")
def statistics(
    source: str | None = Query(default=None)
):

    source = validate_source(source)

    readings = get_recent_telemetry(
        1000,
        source=source
    )

    if not readings:

        return {
            "status": "No telemetry available"
        }

    speed = valid_numeric_values(
        readings,
        "speed_mph"
    )

    rpm = valid_numeric_values(
        readings,
        "engine_rpm"
    )

    coolant = valid_numeric_values(
        readings,
        "coolant_temp_f"
    )

    battery = valid_numeric_values(
        readings,
        "battery_voltage"
    )

    load = valid_numeric_values(
        readings,
        "engine_load_pct"
    )

    fuel_rate = valid_numeric_values(
        readings,
        "fuel_rate_lph"
    )

    sensor_statistics = {}

    for field in SENSOR_FIELDS:

        values = valid_numeric_values(
            readings,
            field
        )

        sensor_statistics[field] = {
            "valid_samples": len(values),

            "missing_samples": (
                len(readings) - len(values)
            ),

            "average": safe_average(values),

            "minimum": (
                min(values)
                if values
                else None
            ),

            "maximum": safe_maximum(values),
        }

    source_counts = {}

    for reading in readings:

        name = reading.get(
            "source",
            "Unknown"
        )

        source_counts[name] = (
            source_counts.get(name, 0) + 1
        )

    return {
        "source": (
            source
            if source is not None
            else "All"
        ),

        "total_readings": get_total_readings(
            source=source
        ),

        "samples_analyzed": len(readings),

        "average_speed_mph": safe_average(
            speed
        ),

        "maximum_speed_mph": safe_maximum(
            speed
        ),

        "average_rpm": safe_average(
            rpm
        ),

        "maximum_rpm": safe_maximum(
            rpm
        ),

        "maximum_coolant_temp_f": safe_maximum(
            coolant
        ),

        "average_battery_voltage": safe_average(
            battery
        ),

        "average_engine_load_pct": safe_average(
            load
        ),

        "average_fuel_rate_lph": safe_average(
            fuel_rate
        ),

        "sample_source_counts": source_counts,

        "sensor_statistics": sensor_statistics,
    }


# ========================================
# DIAGNOSTIC EVENT HISTORY
# ========================================

@app.get("/api/diagnostics/events")
def diagnostic_events(
    limit: int = Query(
        default=100,
        ge=1,
        le=1000
    ),

    source: str | None = Query(
        default=None
    ),

    trip_id: int | None = Query(
        default=None,
        ge=1
    )
):

    source = validate_source(source)

    if trip_id is not None:

        require_trip(trip_id)

    return get_diagnostic_events(
        limit=limit,
        source=source,
        trip_id=trip_id
    )


@app.get("/api/diagnostics/summary")
def diagnostic_summary(
    source: str | None = Query(default=None)
):

    source = validate_source(source)

    events = get_diagnostic_events(
        limit=1000,
        source=source
    )

    severity_counts = {
        severity: 0
        for severity in DIAGNOSTIC_SEVERITIES
    }

    event_type_counts = {
        event_type: 0
        for event_type
        in DIAGNOSTIC_EVENT_TYPES
    }

    fault_counts = {}

    for event in events:

        severity = event.get("severity")

        event_type = event.get("event_type")

        fault_code = event.get("fault_code")

        if severity in severity_counts:

            severity_counts[severity] += 1

        if event_type in event_type_counts:

            event_type_counts[event_type] += 1

        if fault_code:

            fault_counts[fault_code] = (
                fault_counts.get(
                    fault_code, 0
                ) + 1
            )

    return {
        "source": (
            source
            if source is not None
            else "All"
        ),

        "total_database_events": (
            get_diagnostic_event_count()
        ),

        "events_analyzed": len(events),

        "severity_counts": severity_counts,

        "event_type_counts": event_type_counts,

        "fault_counts": fault_counts,

        "latest_event": (
            events[0]
            if events
            else None
        ),

        "diagnostic_engine_integrated": False,
    }


# ========================================
# START TRIP
# ========================================

@app.post("/api/trips/start")
def api_start_trip(
    source: str | None = Query(default=None)
):

    source = validate_source(source)

    # Preserve original API behavior when
    # no source is explicitly requested.

    if source is None:

        source = "Unknown"

    try:

        trip_id = start_trip(
            source=source
        )

        return {
            "message": (
                "Trip started successfully."
            ),

            "trip_id": trip_id,

            "trip": get_trip(trip_id),
        }

    except ValueError as error:

        raise HTTPException(
            status_code=409,
            detail=str(error)
        )


# ========================================
# END TRIP
# ========================================

@app.post("/api/trips/end")
def api_end_trip():

    try:

        trip_id = end_trip()

        return {
            "message": (
                "Trip completed successfully."
            ),

            "statistics": (
                calculate_trip_statistics(
                    trip_id
                )
            ),
        }

    except ValueError as error:

        raise HTTPException(
            status_code=409,
            detail=str(error)
        )


# ========================================
# ACTIVE TRIP
# ========================================

@app.get("/api/trips/active")
def api_active_trip():

    trip = get_active_trip()

    if trip is None:

        return {
            "active": False,
            "trip": None,
            "statistics": None,
        }

    return {
        "active": True,

        "trip": trip,

        "statistics": (
            calculate_trip_statistics(
                trip["id"]
            )
        ),
    }


# ========================================
# TRIP HISTORY
# ========================================

@app.get("/api/trips")
def api_trip_history(
    source: str | None = Query(default=None)
):

    source = validate_source(source)

    return get_all_trips(
        source=source
    )


# ========================================
# INDIVIDUAL TRIP STATISTICS
# ========================================

@app.get("/api/trips/{trip_id}")
def api_trip_statistics(trip_id: int):

    require_trip(trip_id)

    return calculate_trip_statistics(
        trip_id
    )


# ========================================
# INDIVIDUAL TRIP TELEMETRY
# ========================================

@app.get("/api/trips/{trip_id}/telemetry")
def api_trip_telemetry(trip_id: int):

    require_trip(trip_id)

    return get_trip_telemetry(
        trip_id
    )


# ========================================
# CSV EXPORT
# ========================================

@app.get("/api/trips/{trip_id}/export")
def api_export_trip(
    trip_id: int,

    expanded: bool = Query(
        default=False
    )
):

    require_trip(trip_id)

    readings = get_trip_telemetry(
        trip_id
    )

    output = io.StringIO()

    # Original CSV format remains the default.

    fieldnames = [
        "id",
        "trip_id",
        "timestamp",
        "speed_mph",
        "engine_rpm",
        "coolant_temp_f",
        "battery_voltage",
        "engine_load_pct",
        "driving_mode",
    ]

    if expanded:

        fieldnames.extend([
            "source",
            "engine_state",
            "sequence_number",
            "sample_uptime_ms",
            "telemetry_timestamp_ms",
            "elapsed_ms",
            "firmware_session_id",
            "firmware_schema_version",
            "import_batch_id",
            "readiness_bits",
            "readiness_valid",
            "readiness_age_ms",
        ])

        for field in SENSOR_FIELDS:

            if field not in fieldnames:

                fieldnames.append(field)

            fieldnames.append(
                f"{field}_status"
            )

            fieldnames.append(
                f"{field}_age_ms"
            )

    writer = csv.DictWriter(
        output,
        fieldnames=fieldnames,
        extrasaction="ignore"
    )

    writer.writeheader()

    for reading in readings:

        row = dict(reading)

        if expanded:

            metadata = get_sensor_metadata(
                reading["id"]
            )

            for field in SENSOR_FIELDS:

                details = metadata.get(
                    field,
                    {}
                )

                row[f"{field}_status"] = (
                    details.get(
                        "status",
                        "Unknown"
                    )
                )

                row[f"{field}_age_ms"] = (
                    details.get("age_ms")
                )

        writer.writerow(row)

    suffix = (
        "_expanded"
        if expanded
        else ""
    )

    filename = (
        f"drivesense_trip_"
        f"{trip_id}{suffix}.csv"
    )

    return Response(
        content=output.getvalue(),

        media_type="text/csv",

        headers={
            "Content-Disposition":
                f'attachment; filename="{filename}"'
        }
    )


# ========================================
# SERVER STARTUP
# ========================================

if __name__ == "__main__":

    uvicorn.run(
        app,
        host="127.0.0.1",
        port=8000
    )
