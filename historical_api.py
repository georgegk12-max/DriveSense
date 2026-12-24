
"""
DriveSense V1
Historical Data API

Read-only FastAPI endpoints for imported
recordings, historical telemetry, sensor
statistics and diagnostic events.
"""

from fastapi import (
    APIRouter,
    HTTPException,
    Query,
    Path,
)

from fastapi.responses import Response

from database import (
    SENSOR_FIELDS,
    DIAGNOSTIC_SEVERITIES,
)

from historical_queries import (
    get_historical_summary,
    get_historical_sessions,
    get_historical_session,
    get_historical_telemetry,
    get_historical_sensor_history,
    get_historical_sensor_statistics,
    get_historical_session_statistics,
    get_historical_events,
    export_historical_session_csv,
    validate_source,
)


router = APIRouter(
    prefix="/api/historical",
    tags=["Historical Data"],
)


# ==========================================
# API VALIDATION
# ==========================================

def validate_historical_source(source):

    try:

        return validate_source(source)

    except ValueError as error:

        raise HTTPException(
            status_code=422,
            detail=str(error)
        ) from error


def require_historical_session(session_id):

    session = get_historical_session(
        session_id
    )

    if session is None:

        raise HTTPException(
            status_code=404,
            detail=(
                f"Historical session "
                f"{session_id} not found."
            )
        )

    return session


def validate_sensor(sensor_name):

    if sensor_name not in SENSOR_FIELDS:

        raise HTTPException(
            status_code=422,
            detail=f"Unknown sensor: {sensor_name}"
        )

    return sensor_name


def validate_severity(severity):

    if severity is None:
        return None

    for allowed in DIAGNOSTIC_SEVERITIES:

        if severity.lower() == allowed.lower():
            return allowed

    raise HTTPException(
        status_code=422,
        detail=f"Invalid severity: {severity}"
    )


# ==========================================
# HISTORICAL SUMMARY
# ==========================================

@router.get("/summary")
def historical_summary():

    summary = get_historical_summary()

    return {
        "status": "ok",
        "historical_data_supported": True,
        "vehicle_ingestion_enabled": False,
        "recording_sources": [
            "Simulation",
            "Emulator"
        ],
        **summary,
    }


# ==========================================
# RECORDING SESSION LIST
# ==========================================

@router.get("/sessions")
def historical_sessions(

    source: str | None = Query(
        default=None
    ),

    limit: int = Query(
        default=100,
        ge=1,
        le=1000
    ),

    offset: int = Query(
        default=0,
        ge=0
    )
):

    source = validate_historical_source(
        source
    )

    sessions = get_historical_sessions(
        source=source,
        limit=limit,
        offset=offset
    )

    return {
        "source": source or "All",
        "count": len(sessions),
        "limit": limit,
        "offset": offset,
        "sessions": sessions,
    }


# ==========================================
# INDIVIDUAL RECORDING SESSION
# ==========================================

@router.get("/sessions/{session_id}")
def historical_session(

    session_id: int = Path(ge=1)

):

    return require_historical_session(
        session_id
    )


# ==========================================
# HISTORICAL TELEMETRY
# ==========================================

@router.get("/sessions/{session_id}/telemetry")
def historical_telemetry(

    session_id: int = Path(ge=1),

    limit: int = Query(
        default=1000,
        ge=1,
        le=10000
    ),

    offset: int = Query(
        default=0,
        ge=0
    ),

    include_metadata: bool = Query(
        default=True
    )
):

    session = require_historical_session(
        session_id
    )

    records = get_historical_telemetry(
        session_id=session_id,
        limit=limit,
        offset=offset,
        include_metadata=include_metadata
    )

    total = session["sample_count"]

    return {
        "session_id": session_id,
        "filename": session["filename"],
        "source": session["source"],
        "total_samples": total,
        "count": len(records),
        "limit": limit,
        "offset": offset,

        "has_more": (
            offset + len(records) < total
        ),

        "metadata_included": include_metadata,

        "telemetry": records,
    }


# ==========================================
# INDIVIDUAL SENSOR HISTORY
# ==========================================

@router.get(
    "/sessions/{session_id}/sensors/{sensor_name}"
)
def historical_sensor_history(

    sensor_name: str,

    session_id: int = Path(ge=1),

    limit: int = Query(
        default=1000,
        ge=1,
        le=10000
    ),

    offset: int = Query(
        default=0,
        ge=0
    )
):

    session = require_historical_session(
        session_id
    )

    sensor_name = validate_sensor(
        sensor_name
    )

    records = get_historical_sensor_history(
        session_id=session_id,
        sensor_name=sensor_name,
        limit=limit,
        offset=offset
    )

    return {
        "session_id": session_id,
        "filename": session["filename"],
        "source": session["source"],
        "sensor": sensor_name,
        "count": len(records),
        "limit": limit,
        "offset": offset,
        "readings": records,
    }


# ==========================================
# SESSION PERFORMANCE STATISTICS
# ==========================================

@router.get(
    "/sessions/{session_id}/statistics"
)
def historical_session_statistics(

    session_id: int = Path(ge=1)

):

    require_historical_session(
        session_id
    )

    return get_historical_session_statistics(
        session_id
    )


# ==========================================
# SESSION SENSOR STATISTICS
# ==========================================

@router.get(
    "/sessions/{session_id}/sensor-statistics"
)
def historical_sensor_statistics(

    session_id: int = Path(ge=1)

):

    session = require_historical_session(
        session_id
    )

    statistics = (
        get_historical_sensor_statistics(
            session_id
        )
    )

    return {
        "session_id": session_id,
        "filename": session["filename"],
        "source": session["source"],
        "sensor_count": len(statistics),
        "sensor_statistics": statistics,
    }


# ==========================================
# SESSION DIAGNOSTIC EVENTS
# ==========================================

@router.get(
    "/sessions/{session_id}/events"
)
def historical_session_events(

    session_id: int = Path(ge=1),

    severity: str | None = Query(
        default=None
    ),

    fault_code: str | None = Query(
        default=None,
        max_length=100
    ),

    limit: int = Query(
        default=1000,
        ge=1,
        le=10000
    ),

    offset: int = Query(
        default=0,
        ge=0
    )
):

    session = require_historical_session(
        session_id
    )

    severity = validate_severity(
        severity
    )

    events = get_historical_events(
        session_id=session_id,
        severity=severity,
        fault_code=fault_code,
        limit=limit,
        offset=offset
    )

    return {
        "session_id": session_id,
        "filename": session["filename"],
        "source": session["source"],
        "count": len(events),
        "limit": limit,
        "offset": offset,
        "severity_filter": severity,
        "fault_code_filter": fault_code,
        "events": events,
    }


# ==========================================
# GLOBAL HISTORICAL DIAGNOSTIC EVENTS
# ==========================================

@router.get("/events")
def historical_events(

    source: str | None = Query(
        default=None
    ),

    severity: str | None = Query(
        default=None
    ),

    fault_code: str | None = Query(
        default=None,
        max_length=100
    ),

    session_id: int | None = Query(
        default=None,
        ge=1
    ),

    limit: int = Query(
        default=1000,
        ge=1,
        le=10000
    ),

    offset: int = Query(
        default=0,
        ge=0
    )
):

    source = validate_historical_source(
        source
    )

    severity = validate_severity(
        severity
    )

    if session_id is not None:

        require_historical_session(
            session_id
        )

    events = get_historical_events(
        session_id=session_id,
        source=source,
        severity=severity,
        fault_code=fault_code,
        limit=limit,
        offset=offset
    )

    return {
        "source": source or "All",
        "session_id": session_id,
        "severity_filter": severity,
        "fault_code_filter": fault_code,
        "count": len(events),
        "limit": limit,
        "offset": offset,
        "events": events,
    }


# ==========================================
# HISTORICAL CSV EXPORT
# ==========================================

@router.get(
    "/sessions/{session_id}/export"
)
def historical_session_export(

    session_id: int = Path(ge=1)

):

    require_historical_session(
        session_id
    )

    content = export_historical_session_csv(
        session_id
    )

    filename = (
        f"drivesense_historical_"
        f"session_{session_id}.csv"
    )

    return Response(
        content=content,
        media_type="text/csv",
        headers={
            "Content-Disposition": (
                f'attachment; filename="{filename}"'
            )
        }
    )


# ==========================================
# STANDALONE ROUTER VERIFICATION
# ==========================================

def main():

    print("=" * 65)
    print("DriveSense V1 - Historical API Router")
    print("=" * 65)

    print()
    print("REGISTERED ENDPOINTS")
    print("-" * 65)

    for route in router.routes:

        methods = ", ".join(
            sorted(route.methods or [])
        )

        print(
            f"{methods:<6} {route.path}"
        )

    print()
    print(
        f"Total endpoints: {len(router.routes)}"
    )

    print()

    if len(router.routes) != 10:

        print("HISTORICAL API ROUTER TEST FAILED")

        return 1

    print("HISTORICAL API ROUTER READY")
    print("Database records modified: NO")
    print("Server integration: PENDING")
    print("=" * 65)

    return 0


if __name__ == "__main__":

    raise SystemExit(main())
