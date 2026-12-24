
import pytest

from simulator import VehicleSimulator


@pytest.fixture
def vehicle():

    return VehicleSimulator()


def test_initial_state(vehicle):

    assert vehicle.speed == 0.0

    assert vehicle.rpm == 800

    assert vehicle.coolant_temp == 75.0

    assert vehicle.fault == "0"


def test_telemetry_fields(vehicle):

    data = vehicle.generate_data()

    required_fields = {
        "timestamp",
        "speed_mph",
        "engine_rpm",
        "coolant_temp_f",
        "battery_voltage",
        "engine_load_pct",
        "driving_mode"
    }

    assert required_fields.issubset(data.keys())


def test_normal_speed_range(vehicle):

    for _ in range(500):

        data = vehicle.generate_data()

        assert 0 <= data["speed_mph"] <= 80


def test_normal_rpm_range(vehicle):

    for _ in range(500):

        data = vehicle.generate_data()

        assert 700 <= data["engine_rpm"] <= 4500


def test_normal_voltage_range(vehicle):

    for _ in range(100):

        data = vehicle.generate_data()

        assert 14.05 <= data["battery_voltage"] <= 14.35


def test_normal_engine_load(vehicle):

    for _ in range(500):

        data = vehicle.generate_data()

        assert 5 <= data["engine_load_pct"] <= 100


def test_engine_warmup(vehicle):

    initial_temperature = vehicle.coolant_temp

    for _ in range(100):

        vehicle.generate_data()

    assert vehicle.coolant_temp > initial_temperature


def test_engine_overheating(vehicle):

    vehicle.set_fault("1")

    data = vehicle.generate_data()

    assert 240 <= data["coolant_temp_f"] <= 255

    assert data["coolant_temp_f"] > 230


def test_low_battery_voltage(vehicle):

    vehicle.set_fault("2")

    data = vehicle.generate_data()

    assert 10.5 <= data["battery_voltage"] <= 11.5


def test_high_battery_voltage(vehicle):

    vehicle.set_fault("3")

    data = vehicle.generate_data()

    assert 15.5 <= data["battery_voltage"] <= 16.0


def test_excessive_engine_rpm(vehicle):

    vehicle.set_fault("4")

    data = vehicle.generate_data()

    assert 5200 <= data["engine_rpm"] <= 6500


def test_high_engine_load(vehicle):

    vehicle.set_fault("5")

    data = vehicle.generate_data()

    assert 95 <= data["engine_load_pct"] <= 100


def test_harsh_acceleration(vehicle):

    vehicle.speed = 30.0

    previous_speed = vehicle.speed

    vehicle.set_fault("6")

    data = vehicle.generate_data()

    assert data["speed_mph"] - previous_speed >= 6.7

    assert vehicle.fault == "0"

    assert vehicle.event_pending is False


def test_harsh_braking(vehicle):

    vehicle.speed = 50.0

    previous_speed = vehicle.speed

    vehicle.set_fault("7")

    data = vehicle.generate_data()

    assert previous_speed - data["speed_mph"] >= 6.7

    assert vehicle.fault == "0"

    assert vehicle.event_pending is False


def test_telemetry_pause_state(vehicle):

    vehicle.set_fault("8")

    assert vehicle.fault == "8"

    vehicle.set_fault("0")

    assert vehicle.fault == "0"


@pytest.mark.parametrize(
    "fault",
    ["1", "2", "3", "4", "5"]
)
def test_fault_persistence(vehicle, fault):

    vehicle.set_fault(fault)

    for _ in range(5):

        vehicle.generate_data()

        assert vehicle.fault == fault


@pytest.mark.parametrize(
    "fault",
    ["1", "2", "3", "4", "5"]
)
def test_fault_recovery(vehicle, fault):

    vehicle.set_fault(fault)

    vehicle.generate_data()

    vehicle.set_fault("0")

    data = vehicle.generate_data()

    assert vehicle.fault == "0"

    assert data["coolant_temp_f"] < 230

    assert 14.05 <= data["battery_voltage"] <= 14.35

    assert data["engine_rpm"] <= 4500

    assert not data["driving_mode"].startswith("Fault Test")


def test_fault_label(vehicle):

    vehicle.set_fault("1")

    data = vehicle.generate_data()

    assert data["driving_mode"] == (
        "Fault Test: Engine Overheating"
    )


def test_fault_does_not_corrupt_temperature(vehicle):

    vehicle.set_fault("1")

    data = vehicle.generate_data()

    assert data["coolant_temp_f"] > 230

    assert vehicle.coolant_temp < 230


def test_fault_switching(vehicle):

    vehicle.set_fault("1")

    vehicle.generate_data()

    vehicle.set_fault("2")

    data = vehicle.generate_data()

    assert data["battery_voltage"] < 12

    assert data["coolant_temp_f"] < 230
