
import pytest

from datetime import datetime, timedelta

import database

from trip_manager import calculate_trip_statistics


@pytest.fixture(autouse=True)
def temporary_database(tmp_path, monkeypatch):

    monkeypatch.setattr(
        database,
        "DB_PATH",
        tmp_path / "test_analytics.db"
    )

    database.initialize_database()


def create_test_trip(speeds, interval=1):

    trip_id = database.start_trip()

    start_time = datetime.fromisoformat(
        database.get_trip(trip_id)["start_time"]
    )

    for index, speed in enumerate(speeds):

        timestamp = start_time + timedelta(
            seconds=index * interval
        )

        data = {
            "timestamp": timestamp.isoformat(),
            "speed_mph": float(speed),
            "engine_rpm": 1800,
            "coolant_temp_f": 195.0,
            "battery_voltage": 14.2,
            "engine_load_pct": 40.0,
            "driving_mode": "Automated Test"
        }

        database.save_telemetry(data)

    end_time = start_time + timedelta(
        seconds=max(0, len(speeds) - 1) * interval
    )

    connection = database.connect_database()

    try:

        with connection:

            connection.execute(
                """
                UPDATE trips
                SET end_time = ?, status = 'completed'
                WHERE id = ?
                """,
                (end_time.isoformat(), trip_id)
            )

    finally:

        connection.close()

    return trip_id


def test_constant_speed_distance():

    trip_id = create_test_trip([60] * 61)

    stats = calculate_trip_statistics(trip_id)

    assert stats["distance_miles"] == pytest.approx(1.0)


def test_average_speed():

    trip_id = create_test_trip([40] * 11)

    stats = calculate_trip_statistics(trip_id)

    assert stats["average_speed_mph"] == 40.0


def test_maximum_speed():

    trip_id = create_test_trip([10, 20, 30, 50, 40])

    stats = calculate_trip_statistics(trip_id)

    assert stats["maximum_speed_mph"] == 50.0


def test_trip_duration():

    trip_id = create_test_trip([30] * 31)

    stats = calculate_trip_statistics(trip_id)

    assert stats["duration_seconds"] == 30.0


def test_sample_count():

    trip_id = create_test_trip([25] * 20)

    stats = calculate_trip_statistics(trip_id)

    assert stats["total_samples"] == 20


def test_idle_time():

    trip_id = create_test_trip([0] * 11)

    stats = calculate_trip_statistics(trip_id)

    assert stats["idle_seconds"] == 10.0

    assert stats["distance_miles"] == 0.0


def test_harsh_acceleration():

    trip_id = create_test_trip([10, 22, 23, 24])

    stats = calculate_trip_statistics(trip_id)

    assert stats["harsh_acceleration_events"] == 1


def test_harsh_braking():

    trip_id = create_test_trip([50, 35, 34, 33])

    stats = calculate_trip_statistics(trip_id)

    assert stats["harsh_braking_events"] == 1


def test_normal_driving():

    trip_id = create_test_trip(
        [10, 12, 14, 16, 18, 16, 14, 12]
    )

    stats = calculate_trip_statistics(trip_id)

    assert stats["harsh_acceleration_events"] == 0

    assert stats["harsh_braking_events"] == 0


def test_continuous_acceleration_event():

    trip_id = create_test_trip([10, 20, 30, 40])

    stats = calculate_trip_statistics(trip_id)

    assert stats["harsh_acceleration_events"] == 1


def test_separate_acceleration_events():

    trip_id = create_test_trip([10, 20, 21, 35])

    stats = calculate_trip_statistics(trip_id)

    assert stats["harsh_acceleration_events"] == 2


def test_telemetry_gap():

    trip_id = create_test_trip(
        [60, 60, 60],
        interval=10
    )

    stats = calculate_trip_statistics(trip_id)

    assert stats["recorded_seconds"] == 0.0

    assert stats["distance_miles"] == 0.0

    assert stats["duration_seconds"] == 20.0


def test_variable_speed_distance():

    trip_id = create_test_trip(
        [0, 30, 60, 30, 0]
    )

    stats = calculate_trip_statistics(trip_id)

    assert stats["distance_miles"] == pytest.approx(
        0.0333,
        abs=0.0001
    )


def test_maximum_engine_rpm():

    trip_id = create_test_trip([30, 40, 50])

    stats = calculate_trip_statistics(trip_id)

    assert stats["maximum_rpm"] == 1800


def test_peak_coolant_temperature():

    trip_id = create_test_trip([30, 40, 50])

    stats = calculate_trip_statistics(trip_id)

    assert stats["maximum_coolant_temp_f"] == 195.0


def test_empty_trip():

    trip_id = create_test_trip([])

    stats = calculate_trip_statistics(trip_id)

    assert stats["total_samples"] == 0

    assert stats["distance_miles"] == 0.0

    assert stats["average_speed_mph"] == 0.0


def test_single_sample():

    trip_id = create_test_trip([40])

    stats = calculate_trip_statistics(trip_id)

    assert stats["total_samples"] == 1

    assert stats["distance_miles"] == 0.0

    assert stats["recorded_seconds"] == 0.0


def test_nonexistent_trip():

    with pytest.raises(ValueError):

        calculate_trip_statistics(99999)
