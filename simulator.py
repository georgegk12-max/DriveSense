
import random
import time
try:
    import msvcrt
except ImportError:
    # Non-Windows consoles use line-buffered commands.
    import select
    import sys
    msvcrt = None


def read_command():
    if msvcrt is not None:
        return msvcrt.getwch().lower() if msvcrt.kbhit() else None
    if sys.stdin.isatty() and select.select([sys.stdin], [], [], 0)[0]:
        return sys.stdin.readline().strip().lower()
    return None

from datetime import datetime

from database import (
    initialize_database,
    save_telemetry,
    SENSOR_FIELDS,
)


SIMULATOR_VERSION = "1.3.0"

SAMPLE_INTERVAL_SEC = 1.0

MPH_TO_KPH = 1.609344

FUEL_TANK_CAPACITY_L = 40.0

AMBIENT_TEMP_F = 68.0


FAULTS = {
    "0": "Normal Operation",
    "1": "Engine Overheating",
    "2": "Low Battery Voltage",
    "3": "High Battery Voltage",
    "4": "Excessive Engine RPM",
    "5": "High Engine Load",
    "6": "Harsh Acceleration",
    "7": "Harsh Braking",
    "8": "Telemetry Interruption",
    "9": "Lean Fuel Mixture",
    "r": "Rich Fuel Mixture",
    "f": "Low Fuel Pressure",
    "u": "Sensor Unavailable",
    "s": "Stale Sensor Data",
    "i": "Invalid Sensor Data",
    "m": "Check Engine Light",
    "w": "Abnormal Engine Warmup",
}


# ========================================
# UTILITY FUNCTIONS
# ========================================

def clamp(value, minimum, maximum):

    return max(
        minimum,
        min(maximum, value)
    )


# ========================================
# VEHICLE SIMULATOR
# ========================================

class VehicleSimulator:

    def __init__(self):

        # Original vehicle measurements.

        self.speed = 0.0
        self.rpm = 800
        self.coolant_temp = 75.0
        self.battery_voltage = 14.2
        self.engine_load = 15.0

        # Driving cycle.

        self.mode = "Idling"
        self.target_speed = 0
        self.mode_duration = 10
        self.elapsed = 0

        # Fault injection.

        self.fault = "0"
        self.event_pending = False

        # Engine operation.

        self.engine_running = True
        self.engine_runtime = 0
        self.engine_start_pending = False

        self.ambient_temp = AMBIENT_TEMP_F
        self.intake_temp = AMBIENT_TEMP_F
        self.catalyst_temp = AMBIENT_TEMP_F

        # Fuel and vehicle history.

        self.fuel_remaining_l = (
            FUEL_TANK_CAPACITY_L * 0.75
        )

        self.odometer_km = 26000.0
        self.distance_since_clear_km = 25000.0
        self.distance_with_mil_km = 0.0

        self.warmup_cycles = 120
        self.warmup_counted = False

        # Telemetry identity.

        self.sequence_number = 0
        self.simulated_uptime_ms = 0

        self.previous_sensor_values = {}

        self.stale_sensor_age_ms = 0

    # ====================================
    # FAULT CONTROLS
    # ====================================

    def set_fault(self, key):

        if key not in FAULTS:

            raise ValueError(
                f"Unknown fault key: {key}"
            )

        self.fault = key

        self.event_pending = key in ("6", "7")

        self.stale_sensor_age_ms = 0

        print("\n" + "=" * 90)
        print(f"FAULT MODE: {FAULTS[key]}")
        print("=" * 90 + "\n")

    def toggle_engine(self):

        self.engine_running = (
            not self.engine_running
        )

        if self.engine_running:

            self.engine_runtime = 0

            self.engine_start_pending = True

            self.warmup_counted = False

            self.mode = "Idling"
            self.target_speed = 0
            self.mode_duration = 10
            self.elapsed = 0

            print("\nSIMULATED ENGINE STARTED\n")

        else:

            self.speed = 0.0
            self.rpm = 0
            self.engine_load = 0.0

            self.target_speed = 0
            self.mode = "Engine Off"

            self.engine_start_pending = False

            print("\nSIMULATED ENGINE STOPPED\n")

    # ====================================
    # DRIVING MODE
    # ====================================

    def change_driving_mode(self):

        self.mode = random.choice([
            "Idling",
            "City Driving",
            "Highway Driving",
            "Stop-and-Go Traffic",
            "Deceleration"
        ])

        if self.mode == "Idling":

            self.target_speed = 0
            self.mode_duration = random.randint(
                8, 15
            )

        elif self.mode == "City Driving":

            self.target_speed = random.randint(
                25, 40
            )

            self.mode_duration = random.randint(
                20, 40
            )

        elif self.mode == "Highway Driving":

            self.target_speed = random.randint(
                55, 75
            )

            self.mode_duration = random.randint(
                30, 60
            )

        elif self.mode == "Stop-and-Go Traffic":

            self.target_speed = random.randint(
                0, 20
            )

            self.mode_duration = random.randint(
                5, 10
            )

        elif self.mode == "Deceleration":

            self.target_speed = 0

            self.mode_duration = random.randint(
                15, 30
            )

        self.elapsed = 0

        print(f"\nDriving Mode: {self.mode}")
        print(
            f"Target Speed: "
            f"{self.target_speed} MPH\n"
        )

    # ====================================
    # VEHICLE MOTION
    # ====================================

    def update_motion(self):

        previous_speed = self.speed

        if not self.engine_running:

            self.speed = 0.0
            self.rpm = 0
            self.engine_load = 0.0

            return 0.0

        self.elapsed += 1

        if self.elapsed >= self.mode_duration:

            self.change_driving_mode()

        difference = (
            self.target_speed - self.speed
        )

        if difference > 0:

            self.speed += min(
                difference,
                random.uniform(0.5, 3.0)
            )

        elif difference < 0:

            self.speed -= min(
                abs(difference),
                random.uniform(1.0, 4.0)
            )

        # Preserve original controlled
        # harsh acceleration behavior.

        if self.fault == "6" and self.event_pending:

            if previous_speed <= 65:

                self.speed = previous_speed + 12

                self.event_pending = False

            else:

                self.speed = max(
                    65,
                    previous_speed - 4
                )

        # Preserve original controlled
        # harsh braking behavior.

        elif self.fault == "7" and self.event_pending:

            if previous_speed >= 15:

                self.speed = previous_speed - 15

                self.event_pending = False

            else:

                self.speed = previous_speed + 3

        self.speed = clamp(
            self.speed,
            0,
            80
        )

        acceleration = (
            self.speed - previous_speed
        )

        if self.speed < 1:

            self.rpm = random.randint(
                720, 850
            )

        else:

            self.rpm = int(
                800
                + self.speed * 18
                + max(0, acceleration) * 250
                + random.randint(-60, 60)
            )

        self.rpm = clamp(
            self.rpm,
            700,
            4500
        )

        self.engine_load = (
            15
            + self.speed * 0.35
            + max(0, acceleration) * 15
            + random.uniform(-3, 3)
        )

        self.engine_load = clamp(
            self.engine_load,
            5,
            100
        )

        return acceleration

    # ====================================
    # THERMAL MODEL
    # ====================================

    def update_temperatures(self):

        if self.engine_running:

            target_temperature = (
                192 + self.engine_load * 0.1
            )

            self.coolant_temp += (
                target_temperature
                - self.coolant_temp
            ) * 0.004

            target_intake = (
                self.ambient_temp
                + 8
                + self.engine_load * 0.15
                - self.speed * 0.08
            )

            self.intake_temp += (
                target_intake
                - self.intake_temp
            ) * 0.03

            target_catalyst = (
                450 + self.engine_load * 7
            )

            self.catalyst_temp += (
                target_catalyst
                - self.catalyst_temp
            ) * 0.015

        else:

            self.coolant_temp += (
                self.ambient_temp
                - self.coolant_temp
            ) * 0.001

            self.intake_temp += (
                self.ambient_temp
                - self.intake_temp
            ) * 0.01

            self.catalyst_temp += (
                self.ambient_temp
                - self.catalyst_temp
            ) * 0.005

        if (
            self.engine_running
            and self.coolant_temp >= 160
            and not self.warmup_counted
        ):

            self.warmup_cycles = min(
                255,
                self.warmup_cycles + 1
            )

            self.warmup_counted = True

    # ====================================
    # ELECTRICAL MODEL
    # ====================================

    def update_electrical(self):

        if self.engine_running:

            self.battery_voltage = round(
                14.2
                + random.uniform(-0.15, 0.15),
                2
            )

        else:

            self.battery_voltage = round(
                12.6
                + random.uniform(-0.05, 0.05),
                2
            )

        control_module_voltage = round(
            self.battery_voltage
            - random.uniform(0.02, 0.12),
            2
        )

        return control_module_voltage

    # ====================================
    # AIR AND FUEL MODEL
    # ====================================

    def calculate_engine_measurements(
        self,
        acceleration
    ):

        if not self.engine_running:

            return {
                "throttle_position_pct": 0.0,
                "timing_advance_deg": 0.0,
                "manifold_pressure_kpa": 101.3,
                "mass_airflow_gps": 0.0,
                "short_term_fuel_trim_pct": None,
                "long_term_fuel_trim_pct": None,
                "fuel_rail_gauge_pressure_kpa": None,
                "fuel_rail_absolute_pressure_kpa": None,
                "commanded_fuel_pressure_kpa": None,
                "fuel_rate_lph": 0.0,
                "fuel_system_status": 0,
                "reference_torque_nm": 220.0,
                "actual_torque_pct": 0.0,
                "requested_torque_pct": 0.0,
                "commanded_egr_pct": 0.0,
                "egr_error_pct": None,
            }

        throttle = clamp(
            8
            + self.engine_load * 0.75
            + max(0, acceleration) * 2,
            5,
            100
        )

        manifold_pressure = clamp(
            25
            + self.engine_load * 0.75,
            20,
            101.3
        )

        airflow = max(
            2.0,
            self.rpm
            * self.engine_load
            * 0.00022
        )

        timing = clamp(
            8
            + self.rpm * 0.006
            - self.engine_load * 0.04,
            -10,
            40
        )

        closed_loop = (
            self.coolant_temp >= 140
            and self.engine_runtime >= 30
        )

        if closed_loop:

            fuel_status = 0x0200

            short_trim = random.uniform(
                -4.0, 4.0
            )

            long_trim = random.uniform(
                -2.0, 2.0
            )

        else:

            fuel_status = 0x0100

            short_trim = 0.0
            long_trim = 0.0

        # Approximate gasoline consumption:
        #
        # Air mass flow / air-fuel ratio
        # gives fuel mass flow.
        #
        # Convert grams/second to liters/hour
        # using synthetic gasoline density.

        air_fuel_ratio = (
            14.7 if closed_loop else 13.5
        )

        fuel_rate = (
            airflow
            / air_fuel_ratio
            * 3600
            / 745
        )

        commanded_pressure = (
            3500
            + self.engine_load * 110
        )

        gauge_pressure = (
            commanded_pressure
            * random.uniform(0.97, 1.03)
        )

        absolute_pressure = (
            gauge_pressure + 101.3
        )

        actual_torque = clamp(
            self.engine_load * 0.9,
            0,
            100
        )

        requested_torque = clamp(
            actual_torque
            + max(0, acceleration) * 3,
            0,
            100
        )

        egr_command = (
            clamp(
                self.engine_load * 0.2,
                0,
                20
            )
            if closed_loop
            else 0.0
        )

        egr_error = (
            random.uniform(-3, 3)
            if egr_command > 0
            else None
        )

        return {
            "throttle_position_pct": round(
                throttle, 1
            ),

            "timing_advance_deg": round(
                timing, 1
            ),

            "manifold_pressure_kpa": round(
                manifold_pressure, 2
            ),

            "mass_airflow_gps": round(
                airflow, 2
            ),

            "short_term_fuel_trim_pct": round(
                short_trim, 2
            ),

            "long_term_fuel_trim_pct": round(
                long_trim, 2
            ),

            "fuel_rail_gauge_pressure_kpa": round(
                gauge_pressure, 1
            ),

            "fuel_rail_absolute_pressure_kpa": round(
                absolute_pressure, 1
            ),

            "commanded_fuel_pressure_kpa": round(
                commanded_pressure, 1
            ),

            "fuel_rate_lph": round(
                fuel_rate, 3
            ),

            "fuel_system_status": fuel_status,

            "reference_torque_nm": 220.0,

            "actual_torque_pct": round(
                actual_torque, 1
            ),

            "requested_torque_pct": round(
                requested_torque, 1
            ),

            "commanded_egr_pct": round(
                egr_command, 1
            ),

            "egr_error_pct": (
                round(egr_error, 2)
                if egr_error is not None
                else None
            ),
        }

    # ====================================
    # VEHICLE HISTORY
    # ====================================

    def update_vehicle_history(
        self,
        fuel_rate,
        mil_active
    ):

        distance_km = (
            self.speed
            * MPH_TO_KPH
            * SAMPLE_INTERVAL_SEC
            / 3600
        )

        self.odometer_km += distance_km

        self.distance_since_clear_km += (
            distance_km
        )

        if mil_active:

            self.distance_with_mil_km += (
                distance_km
            )

        fuel_consumed = (
            fuel_rate
            * SAMPLE_INTERVAL_SEC
            / 3600
        )

        self.fuel_remaining_l = max(
            0.0,
            self.fuel_remaining_l
            - fuel_consumed
        )

    # ====================================
    # ENGINE STATE
    # ====================================

    def get_engine_state(self):

        if not self.engine_running:

            return "EngineOff"

        if self.engine_start_pending:

            return "Starting"

        if self.coolant_temp < 160:

            return "WarmingUp"

        if self.speed < 1:

            return "Idling"

        return "Running"

    # ====================================
    # SENSOR METADATA
    # ====================================

    def build_sensor_metadata(self, data):

        metadata = {}

        for field in SENSOR_FIELDS:

            value = data.get(field)

            metadata[field] = {
                "status": (
                    "Valid"
                    if value is not None
                    else "Unavailable"
                ),

                "age_ms": (
                    0
                    if value is not None
                    else None
                ),
            }

        return metadata

    def mark_sensor(
        self,
        data,
        field,
        status,
        age_ms=None
    ):

        data[field] = None

        data["sensor_metadata"][field] = {
            "status": status,
            "age_ms": age_ms,
        }

        if field == "adapter_voltage":

            data["battery_voltage"] = None

    # ====================================
    # TELEMETRY GENERATION
    # ====================================

    def generate_data(self):

        self.sequence_number += 1

        self.simulated_uptime_ms += int(
            SAMPLE_INTERVAL_SEC * 1000
        )

        if self.engine_running:

            self.engine_runtime += 1

        acceleration = self.update_motion()

        self.update_temperatures()

        ecu_voltage = self.update_electrical()

        measurements = (
            self.calculate_engine_measurements(
                acceleration
            )
        )

        mil_active = self.fault == "m"

        self.update_vehicle_history(
            measurements["fuel_rate_lph"],
            mil_active
        )

        data = {
            # Identity and timing.

            "timestamp": (
                datetime.now().isoformat()
            ),

            "source": "Simulation",

            "sequence_number": (
                self.sequence_number
            ),

            "sample_uptime_ms": (
                self.simulated_uptime_ms
            ),

            "telemetry_timestamp_ms": (
                self.simulated_uptime_ms
            ),

            "engine_state": (
                self.get_engine_state()
            ),

            "driving_mode": self.mode,

            # Engine.

            "speed_mph": round(
                self.speed, 1
            ),

            "engine_rpm": self.rpm,

            "engine_load_pct": round(
                self.engine_load, 1
            ),

            "engine_runtime_sec": (
                self.engine_runtime
            ),

            # Temperature.

            "coolant_temp_f": round(
                self.coolant_temp, 1
            ),

            "intake_air_temp_f": round(
                self.intake_temp, 1
            ),

            "ambient_temp_f": round(
                self.ambient_temp, 1
            ),

            "catalyst_temp_f": round(
                self.catalyst_temp, 1
            ),

            # Electrical.

            "battery_voltage": (
                self.battery_voltage
            ),

            "adapter_voltage": (
                self.battery_voltage
            ),

            "control_module_voltage": (
                ecu_voltage
            ),

            # Fuel level.

            "fuel_level_pct": round(
                self.fuel_remaining_l
                / FUEL_TANK_CAPACITY_L
                * 100,
                3
            ),

            # ECU diagnostics.

            "malfunction_indicator": (
                1 if mil_active else 0
            ),

            "trouble_code_count": (
                1 if mil_active else 0
            ),

            # Vehicle history.

            "odometer_km": round(
                self.odometer_km, 4
            ),

            "distance_since_clear_km": round(
                self.distance_since_clear_km,
                4
            ),

            "warmup_cycles_since_clear": (
                self.warmup_cycles
            ),

            "distance_with_mil_km": round(
                self.distance_with_mil_km,
                4
            ),

            # Readiness is not fabricated.

            "readiness_bits": None,
            "readiness_valid": False,
            "readiness_age_ms": None,
        }

        data.update(measurements)

        # Ensure all firmware sensor fields exist.

        for field in SENSOR_FIELDS:

            data.setdefault(field, None)

        data["sensor_metadata"] = (
            self.build_sensor_metadata(data)
        )

        data = self.apply_fault(data)

        # Store previous valid measurements
        # for future sensor fault simulations.

        for field in SENSOR_FIELDS:

            status = data[
                "sensor_metadata"
            ][field]["status"]

            if (
                status == "Valid"
                and data[field] is not None
            ):

                self.previous_sensor_values[
                    field
                ] = data[field]

        self.engine_start_pending = False

        return data

    # ====================================
    # FAULT INJECTION
    # ====================================

    def apply_fault(self, data):

        if self.fault == "1":

            data["coolant_temp_f"] = round(
                random.uniform(240, 255),
                1
            )

        elif self.fault == "2":

            voltage = round(
                random.uniform(10.5, 11.5),
                2
            )

            data["battery_voltage"] = voltage
            data["adapter_voltage"] = voltage

            data["control_module_voltage"] = (
                round(voltage - 0.05, 2)
            )

        elif self.fault == "3":

            voltage = round(
                random.uniform(15.5, 16.0),
                2
            )

            data["battery_voltage"] = voltage
            data["adapter_voltage"] = voltage

            data["control_module_voltage"] = (
                round(voltage - 0.05, 2)
            )

        elif self.fault == "4":

            data["engine_rpm"] = random.randint(
                5200, 6500
            )

        elif self.fault == "5":

            data["engine_load_pct"] = round(
                random.uniform(95, 100),
                1
            )

        elif self.fault == "6":

            if not self.event_pending:

                data["driving_mode"] = (
                    "Fault Test: Harsh Acceleration"
                )

                self.fault = "0"

            else:

                data["driving_mode"] = (
                    "Preparing Acceleration Test"
                )

            return data

        elif self.fault == "7":

            if not self.event_pending:

                data["driving_mode"] = (
                    "Fault Test: Harsh Braking"
                )

                self.fault = "0"

            else:

                data["driving_mode"] = (
                    "Preparing Braking Test"
                )

            return data

        elif self.fault == "9":

            data["short_term_fuel_trim_pct"] = (
                round(
                    random.uniform(24, 30),
                    2
                )
            )

            data["long_term_fuel_trim_pct"] = (
                round(
                    random.uniform(15, 20),
                    2
                )
            )

            data["fuel_system_status"] = 0x0200

        elif self.fault == "r":

            data["short_term_fuel_trim_pct"] = (
                round(
                    random.uniform(-30, -24),
                    2
                )
            )

            data["long_term_fuel_trim_pct"] = (
                round(
                    random.uniform(-20, -15),
                    2
                )
            )

            data["fuel_system_status"] = 0x0200

        elif self.fault == "f":

            commanded = data.get(
                "commanded_fuel_pressure_kpa"
            )

            if commanded is not None:

                pressure = round(
                    commanded * 0.35,
                    1
                )

                data[
                    "fuel_rail_gauge_pressure_kpa"
                ] = pressure

                data[
                    "fuel_rail_absolute_pressure_kpa"
                ] = round(
                    pressure + 101.3,
                    1
                )

        elif self.fault == "u":

            for field in (
                "coolant_temp_f",
                "mass_airflow_gps",
                "control_module_voltage",
            ):

                self.mark_sensor(
                    data,
                    field,
                    "Unavailable"
                )

        elif self.fault == "s":

            self.stale_sensor_age_ms += 1000

            for field in (
                "speed_mph",
                "engine_rpm",
                "coolant_temp_f",
            ):

                if field in self.previous_sensor_values:

                    self.mark_sensor(
                        data,
                        field,
                        "Stale",
                        10000
                        + self.stale_sensor_age_ms
                    )

                else:

                    self.mark_sensor(
                        data,
                        field,
                        "Unavailable"
                    )

        elif self.fault == "i":

            self.mark_sensor(
                data,
                "engine_rpm",
                "Invalid",
                0
            )

        elif self.fault == "m":

            data["malfunction_indicator"] = 1
            data["trouble_code_count"] = 1

        elif self.fault == "w":

            data["coolant_temp_f"] = 130.0

            data["engine_runtime_sec"] = max(
                1300,
                self.engine_runtime
            )

            data["engine_state"] = "WarmingUp"

        if self.fault != "0":

            data["driving_mode"] = (
                f"Fault Test: "
                f"{FAULTS[self.fault]}"
            )

        return data


# ========================================
# TERMINAL DISPLAY
# ========================================

def format_sensor(value, decimals=1):

    if value is None:

        return "--"

    return f"{value:.{decimals}f}"


def print_controls():

    print("\n" + "=" * 90)

    print(
        "DRIVESENSE V1 - "
        "DIAGNOSTIC TEST CONTROLS"
    )

    print("=" * 90)

    for key, name in FAULTS.items():

        print(f"[{key.upper()}] {name}")

    print("[E] Toggle simulated engine")
    print("[H] Show controls")
    print("[Q] Stop simulator")

    print("=" * 90)

    print("Press a key to activate a fault.")
    print("Press 0 to restore normal operation.")
    print("No Enter key required.")

    print("=" * 90 + "\n")


def print_telemetry(data, readings_saved):

    valid_count = sum(
        details["status"] == "Valid"
        for details in
        data["sensor_metadata"].values()
    )

    speed = format_sensor(
        data["speed_mph"]
    )

    rpm = format_sensor(
        data["engine_rpm"],
        0
    )

    coolant = format_sensor(
        data["coolant_temp_f"]
    )

    voltage = format_sensor(
        data["battery_voltage"],
        2
    )

    load = format_sensor(
        data["engine_load_pct"]
    )

    fuel = format_sensor(
        data["fuel_level_pct"]
    )

    print(
        f"SIM | "
        f"Speed: {speed} MPH | "
        f"RPM: {rpm} | "
        f"Coolant: {coolant} F | "
        f"Battery: {voltage} V | "
        f"Load: {load}% | "
        f"Fuel: {fuel}% | "
        f"Sensors: {valid_count}/33 | "
        f"Saved: {readings_saved}"
    )


# ========================================
# MAIN APPLICATION
# ========================================

def main():

    vehicle = VehicleSimulator()

    initialize_database()

    readings_saved = 0

    print("=" * 90)

    print(
        "DriveSense V1 - "
        "Advanced Vehicle Simulator"
    )

    print(
        f"Version {SIMULATOR_VERSION} - "
        f"Extended Telemetry Simulation"
    )

    print(
        f"Supported sensors: "
        f"{len(SENSOR_FIELDS)}"
    )

    print("Database connected successfully.")

    print(
        "Simulation only - "
        "no physical vehicle connection."
    )

    print("=" * 90)

    print_controls()

    next_sample = time.monotonic()

    try:

        while True:

            key = read_command()
            if key:

                if key == "q":

                    break

                elif key == "h":

                    print_controls()

                elif key == "e":

                    vehicle.toggle_engine()

                elif key in FAULTS:

                    vehicle.set_fault(key)

            current_time = time.monotonic()

            if current_time >= next_sample:

                next_sample = (
                    current_time
                    + SAMPLE_INTERVAL_SEC
                )

                if vehicle.fault == "8":

                    # Simulated vehicle continues
                    # operating, but telemetry
                    # does not reach the database.

                    vehicle.generate_data()

                    print(
                        "TELEMETRY PAUSED | "
                        "Press 0 to resume"
                    )

                else:

                    data = vehicle.generate_data()

                    save_telemetry(data)

                    readings_saved += 1

                    print_telemetry(
                        data,
                        readings_saved
                    )

            time.sleep(0.05)

    except KeyboardInterrupt:

        pass

    finally:

        print("\n" + "=" * 90)

        print("DriveSense simulator stopped.")

        print(
            f"Total readings saved: "
            f"{readings_saved}"
        )

        print("=" * 90)


if __name__ == "__main__":

    main()
