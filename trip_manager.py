
import math

from datetime import datetime

from database import (
    get_trip,
    get_trip_telemetry,
    SENSOR_FIELDS,
)


# ========================================
# CONFIGURATION
# ========================================

MAX_SAMPLE_GAP = 5

IDLE_SPEED = 1.0

HARSH_ACCELERATION = 6.7

HARSH_BRAKING = -6.7


# ========================================
# VALIDATION HELPERS
# ========================================

def valid_number(value):

    if value is None:
        return False

    if isinstance(value, bool):
        return False

    if not isinstance(value, (int, float)):
        return False

    return math.isfinite(value)


def get_numeric_value(reading, field):

    value = reading.get(field)

    if not valid_number(value):
        return None

    return value


def get_valid_speed(reading):

    speed = get_numeric_value(
        reading,
        "speed_mph"
    )

    if speed is None or speed < 0:
        return None

    return speed


def get_timestamp(reading):

    timestamp = reading.get("timestamp")

    if not timestamp:
        return None

    try:

        return datetime.fromisoformat(
            timestamp
        )

    except (ValueError, TypeError):

        return None


def get_elapsed_seconds(previous, current):

    previous_time = get_timestamp(previous)

    current_time = get_timestamp(current)

    if (
        previous_time is None
        or current_time is None
    ):
        return None

    try:

        return (
            current_time - previous_time
        ).total_seconds()

    except TypeError:

        return None


def get_valid_values(readings, field):

    values = []

    for reading in readings:

        value = get_numeric_value(
            reading,
            field
        )

        if value is not None:

            values.append(value)

    return values


def safe_average(values):

    if not values:
        return None

    return round(
        sum(values) / len(values),
        2
    )


def safe_maximum(values, default=None):

    if not values:
        return default

    return max(values)


def safe_minimum(values, default=None):

    if not values:
        return default

    return min(values)


# ========================================
# ENGINE STATE HELPERS
# ========================================

def engine_is_off(reading):

    state = reading.get(
        "engine_state",
        "Unknown"
    )

    if state == "EngineOff":
        return True

    rpm = get_numeric_value(
        reading,
        "engine_rpm"
    )

    return rpm == 0


def engine_is_running(reading):

    state = reading.get(
        "engine_state",
        "Unknown"
    )

    if state in (
        "WarmingUp",
        "Idling",
        "Running"
    ):
        return True

    if state in (
        "EngineOff",
        "Starting"
    ):
        return False

    rpm = get_numeric_value(
        reading,
        "engine_rpm"
    )

    return (
        rpm is not None
        and rpm > 0
    )


# ========================================
# SENSOR AVAILABILITY
# ========================================

def calculate_sensor_availability(readings):

    total_samples = len(readings)

    availability = {}

    for field in SENSOR_FIELDS:

        valid_samples = len(
            get_valid_values(
                readings,
                field
            )
        )

        missing_samples = (
            total_samples - valid_samples
        )

        availability[field] = {
            "valid_samples": valid_samples,

            "missing_samples": missing_samples,

            "availability_pct": round(
                valid_samples
                / total_samples
                * 100,
                2
            ) if total_samples else 0.0,
        }

    return availability


# ========================================
# TRIP ANALYTICS ENGINE
# ========================================

def calculate_trip_statistics(trip_id):

    trip = get_trip(trip_id)

    if trip is None:

        raise ValueError(
            "Trip not found."
        )

    all_readings = get_trip_telemetry(
        trip_id
    )

    trip_source = trip.get(
        "source",
        "Unknown"
    )

    # Prevent telemetry from different
    # sources being combined.

    readings = [
        reading
        for reading in all_readings
        if reading.get(
            "source",
            "Unknown"
        ) == trip_source
    ]

    excluded_source_samples = (
        len(all_readings) - len(readings)
    )

    start_time = datetime.fromisoformat(
        trip["start_time"]
    )

    if trip["end_time"]:

        end_time = datetime.fromisoformat(
            trip["end_time"]
        )

    elif start_time.tzinfo is not None:

        end_time = datetime.now(
            start_time.tzinfo
        )

    else:

        end_time = datetime.now()

    duration = max(
        0,
        (end_time - start_time).total_seconds()
    )


    # ====================================
    # ACCUMULATORS
    # ====================================

    distance = 0.0

    idle_time = 0.0

    recorded_time = 0.0

    moving_time = 0.0

    stationary_time = 0.0

    engine_off_time = 0.0

    engine_running_time = 0.0

    engine_state_unknown_time = 0.0

    telemetry_observed_time = 0.0

    missing_speed_time = 0.0

    harsh_acceleration = 0

    harsh_braking = 0

    telemetry_gaps = 0

    invalid_intervals = 0

    missing_speed_intervals = 0

    valid_intervals = 0

    accelerating = False

    braking = False


    # ====================================
    # PROCESS TELEMETRY INTERVALS
    # ====================================

    for i in range(1, len(readings)):

        previous = readings[i - 1]

        current = readings[i]

        elapsed = get_elapsed_seconds(
            previous,
            current
        )

        if elapsed is None or elapsed <= 0:

            invalid_intervals += 1

            accelerating = False

            braking = False

            continue

        if elapsed > MAX_SAMPLE_GAP:

            telemetry_gaps += 1

            accelerating = False

            braking = False

            continue

        telemetry_observed_time += elapsed


        # ================================
        # ENGINE STATE ANALYTICS
        # ================================

        previous_off = engine_is_off(
            previous
        )

        current_off = engine_is_off(
            current
        )

        previous_running = engine_is_running(
            previous
        )

        current_running = engine_is_running(
            current
        )

        if previous_off and current_off:

            engine_off_time += elapsed

        elif (
            previous_running
            and current_running
        ):

            engine_running_time += elapsed

        else:

            engine_state_unknown_time += elapsed


        # ================================
        # SPEED VALIDATION
        # ================================

        previous_speed = get_valid_speed(
            previous
        )

        current_speed = get_valid_speed(
            current
        )

        if (
            previous_speed is None
            or current_speed is None
        ):

            missing_speed_intervals += 1

            missing_speed_time += elapsed

            accelerating = False

            braking = False

            continue

        valid_intervals += 1


        # ================================
        # DISTANCE INTEGRATION
        # ================================

        average_speed = (
            previous_speed + current_speed
        ) / 2

        distance += (
            average_speed
            * elapsed
            / 3600
        )

        recorded_time += elapsed


        # ================================
        # MOVEMENT AND IDLE TIME
        # ================================

        if (
            previous_speed < IDLE_SPEED
            and current_speed < IDLE_SPEED
        ):

            stationary_time += elapsed

            if (
                previous_running
                and current_running
            ):

                idle_time += elapsed

        else:

            moving_time += elapsed


        # ================================
        # HARSH DRIVING DETECTION
        # ================================

        acceleration = (
            current_speed - previous_speed
        ) / elapsed

        if acceleration >= HARSH_ACCELERATION:

            if not accelerating:

                harsh_acceleration += 1

            accelerating = True

        else:

            accelerating = False

        if acceleration <= HARSH_BRAKING:

            if not braking:

                harsh_braking += 1

            braking = True

        else:

            braking = False


    # ====================================
    # COVERAGE CALCULATIONS
    # ====================================

    unrecorded_time = max(
        0.0,
        duration - recorded_time
    )

    telemetry_coverage = (
        min(
            100.0,
            telemetry_observed_time
            / duration
            * 100
        )
        if duration > 0
        else 0.0
    )

    distance_coverage = (
        min(
            100.0,
            recorded_time
            / duration
            * 100
        )
        if duration > 0
        else 0.0
    )


    # ====================================
    # SPEED STATISTICS
    # ====================================

    average_trip_speed = (
        distance
        / (recorded_time / 3600)
        if recorded_time > 0
        else 0
    )

    average_moving_speed = (
        distance
        / (moving_time / 3600)
        if moving_time > 0
        else 0
    )

    speed_values = []

    for reading in readings:

        speed = get_valid_speed(
            reading
        )

        if speed is not None:

            speed_values.append(speed)


    # ====================================
    # ENGINE STATISTICS
    # ====================================

    rpm_values = get_valid_values(
        readings,
        "engine_rpm"
    )

    coolant_values = get_valid_values(
        readings,
        "coolant_temp_f"
    )

    load_values = get_valid_values(
        readings,
        "engine_load_pct"
    )

    voltage_values = get_valid_values(
        readings,
        "battery_voltage"
    )

    ecu_voltage_values = get_valid_values(
        readings,
        "control_module_voltage"
    )

    fuel_rate_values = get_valid_values(
        readings,
        "fuel_rate_lph"
    )

    sensor_availability = (
        calculate_sensor_availability(
            readings
        )
    )


    # ====================================
    # FINAL TRIP REPORT
    # ====================================

    return {

        # Original fields retained.

        "trip_id": trip_id,

        "status": trip["status"],

        "start_time": trip["start_time"],

        "end_time": trip["end_time"],

        "duration_seconds": round(
            duration,
            1
        ),

        "recorded_seconds": round(
            recorded_time,
            1
        ),

        "distance_miles": round(
            distance,
            4
        ),

        "average_speed_mph": round(
            average_trip_speed,
            2
        ),

        "maximum_speed_mph": safe_maximum(
            speed_values,
            default=0
        ),

        "maximum_rpm": safe_maximum(
            rpm_values,
            default=0
        ),

        "maximum_coolant_temp_f": (
            safe_maximum(coolant_values)
        ),

        "idle_seconds": round(
            idle_time,
            1
        ),

        "harsh_acceleration_events": (
            harsh_acceleration
        ),

        "harsh_braking_events": (
            harsh_braking
        ),

        "total_samples": len(readings),


        # Expanded trip information.

        "source": trip_source,

        "excluded_source_samples": (
            excluded_source_samples
        ),

        "unrecorded_seconds": round(
            unrecorded_time,
            1
        ),

        "telemetry_observed_seconds": round(
            telemetry_observed_time,
            1
        ),

        "telemetry_coverage_pct": round(
            telemetry_coverage,
            2
        ),

        "distance_coverage_pct": round(
            distance_coverage,
            2
        ),

        "moving_seconds": round(
            moving_time,
            1
        ),

        "stationary_seconds": round(
            stationary_time,
            1
        ),

        "engine_off_seconds": round(
            engine_off_time,
            1
        ),

        "engine_running_seconds": round(
            engine_running_time,
            1
        ),

        "engine_state_unknown_seconds": round(
            engine_state_unknown_time,
            1
        ),

        "average_moving_speed_mph": round(
            average_moving_speed,
            2
        ),

        "average_rpm": safe_average(
            rpm_values
        ),

        "average_coolant_temp_f": safe_average(
            coolant_values
        ),

        "minimum_coolant_temp_f": safe_minimum(
            coolant_values
        ),

        "average_engine_load_pct": safe_average(
            load_values
        ),

        "maximum_engine_load_pct": safe_maximum(
            load_values
        ),

        "average_battery_voltage": safe_average(
            voltage_values
        ),

        "minimum_battery_voltage": safe_minimum(
            voltage_values
        ),

        "maximum_battery_voltage": safe_maximum(
            voltage_values
        ),

        "average_control_module_voltage": (
            safe_average(ecu_voltage_values)
        ),

        "minimum_control_module_voltage": (
            safe_minimum(ecu_voltage_values)
        ),

        "maximum_control_module_voltage": (
            safe_maximum(ecu_voltage_values)
        ),

        "average_fuel_rate_lph": safe_average(
            fuel_rate_values
        ),

        "telemetry_gap_count": telemetry_gaps,

        "invalid_interval_count": (
            invalid_intervals
        ),

        "missing_speed_interval_count": (
            missing_speed_intervals
        ),

        "missing_speed_seconds": round(
            missing_speed_time,
            1
        ),

        "valid_interval_count": valid_intervals,

        "sensor_availability": (
            sensor_availability
        ),
    }


# ========================================
# MODULE STARTUP
# ========================================

if __name__ == "__main__":

    print("=" * 60)

    print("DriveSense V1 - Trip Analytics Engine")

    print("Version 1.2.0 - Extended Analytics")

    print("=" * 60)

    print("Distance integration: Ready")

    print("Speed analytics: Ready")

    print("Idle time tracking: Ready")

    print("Acceleration detection: Ready")

    print("Braking detection: Ready")

    print("Missing sensor handling: Ready")

    print("Telemetry coverage: Ready")

    print("Source isolation: Ready")

    print("Engine state analytics: Ready")

    print("Sensor availability: Ready")

    print(
        f"Supported sensor fields: "
        f"{len(SENSOR_FIELDS)}"
    )

    print("\nTrip analytics module loaded.")
