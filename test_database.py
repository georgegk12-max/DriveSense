
import pytest

from datetime import datetime
import database


@pytest.fixture(autouse=True)
def temporary_database(tmp_path, monkeypatch):

    test_db = tmp_path / "test_drivesense.db"

    monkeypatch.setattr(database, "DB_PATH", test_db)

    database.initialize_database()


def sample_telemetry():

    return {
        "timestamp": datetime.now().isoformat(),
        "speed_mph": 35.0,
        "engine_rpm": 1800,
        "coolant_temp_f": 190.0,
        "battery_voltage": 14.2,
        "engine_load_pct": 40.0,
        "driving_mode": "City Driving"
    }


def test_database_initialization():

    assert database.DB_PATH.exists()

    assert database.get_total_readings() == 0

    assert database.get_all_trips() == []


def test_save_telemetry():

    database.save_telemetry(sample_telemetry())

    assert database.get_total_readings() == 1


def test_retrieve_telemetry():

    database.save_telemetry(sample_telemetry())

    reading = database.get_recent_telemetry(1)[0]

    assert reading["speed_mph"] == 35.0

    assert reading["engine_rpm"] == 1800

    assert reading["coolant_temp_f"] == 190.0

    assert reading["battery_voltage"] == 14.2

    assert reading["engine_load_pct"] == 40.0

    assert reading["driving_mode"] == "City Driving"


def test_multiple_readings():

    for _ in range(10):

        database.save_telemetry(sample_telemetry())

    assert database.get_total_readings() == 10

    assert len(database.get_recent_telemetry(5)) == 5


def test_start_trip():

    trip_id = database.start_trip()

    active_trip = database.get_active_trip()

    assert active_trip is not None

    assert active_trip["id"] == trip_id

    assert active_trip["status"] == "active"


def test_duplicate_trip_prevention():

    database.start_trip()

    with pytest.raises(ValueError):

        database.start_trip()


def test_end_trip():

    trip_id = database.start_trip()

    ended_trip_id = database.end_trip()

    trip = database.get_trip(trip_id)

    assert ended_trip_id == trip_id

    assert trip["status"] == "completed"

    assert trip["end_time"] is not None

    assert database.get_active_trip() is None


def test_end_nonexistent_trip():

    with pytest.raises(ValueError):

        database.end_trip()


def test_telemetry_trip_association():

    trip_id = database.start_trip()

    database.save_telemetry(sample_telemetry())

    readings = database.get_trip_telemetry(trip_id)

    assert len(readings) == 1

    assert readings[0]["trip_id"] == trip_id


def test_telemetry_without_trip():

    database.save_telemetry(sample_telemetry())

    reading = database.get_recent_telemetry(1)[0]

    assert reading["trip_id"] is None


def test_trip_data_isolation():

    first_trip = database.start_trip()

    for _ in range(3):

        database.save_telemetry(sample_telemetry())

    database.end_trip()

    second_trip = database.start_trip()

    for _ in range(5):

        database.save_telemetry(sample_telemetry())

    database.end_trip()

    assert len(
        database.get_trip_telemetry(first_trip)
    ) == 3

    assert len(
        database.get_trip_telemetry(second_trip)
    ) == 5


def test_trip_history():

    for _ in range(3):

        database.start_trip()

        database.end_trip()

    trips = database.get_all_trips()

    assert len(trips) == 3

    assert all(
        trip["status"] == "completed"
        for trip in trips
    )


def test_database_persistence():

    database.save_telemetry(sample_telemetry())

    database.initialize_database()

    assert database.get_total_readings() == 1
