
"""
DriveSense V1
Stage 20.1 - Live Predictive Simulation

Interactive synthetic telemetry demonstration.
Uses the frozen DriveSense prediction engine.

No vehicle connection.
No database writes.
No model training.
"""

import logging
import math
import threading
import time

from collections import deque
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse

from ai.predictor import (
    DriveSensePredictor,
    build_demo_telemetry,
)

from ai.config import (
    COOLANT_WARNING_F,
    COOLANT_CRITICAL_F,
    LOW_CHARGING_VOLTAGE,
    HIGH_CHARGING_VOLTAGE,
)


DEMO_VERSION = "1.0.0"

HTML_PATH = Path(__file__).resolve().parent / "live_demo.html"

VALID_MODES = {
    "normal",
    "overheating",
    "low_voltage",
    "high_voltage",
    "sensor_failure",
}

VALID_SPEEDS = {1, 2, 5, 10}

MAX_HISTORY = 600

MAX_EVENTS = 100


class LiveSimulation:

    def __init__(self):

        self.lock = threading.RLock()

        self.predictor = DriveSensePredictor()

        self.stop_event = threading.Event()

        self.worker = None

        self.reset()

    def reset(self):

        with self.lock:

            self.predictor.reset()

            self.running = False

            self.speed = 5

            self.mode = "normal"

            self.second = 0

            self.coolant = 195.0

            self.voltage = 14.2

            self.history = deque(
                maxlen=MAX_HISTORY
            )

            self.events = deque(
                maxlen=MAX_EVENTS
            )

            self.latest_prediction = None

            self.latest_telemetry = None

            self.diagnostic_states = {}

            self.diagnostic_counts = {}

            self.warning_times = {}

            self.lead_times = {}

            self.error = None

            self.add_event(
                "system",
                "Simulation initialized",
            )

    def add_event(
        self,
        category,
        message,
    ):

        self.events.append({
            "second": self.second,
            "category": category,
            "message": message,
        })

    def set_mode(self, mode):

        if mode not in VALID_MODES:

            raise ValueError(
                "Invalid simulation mode"
            )

        with self.lock:

            if self.mode != mode:

                self.mode = mode

                self.add_event(
                    "simulation",
                    f"Scenario changed: {mode}",
                )

    def set_speed(self, speed):

        if speed not in VALID_SPEEDS:

            raise ValueError(
                "Invalid simulation speed"
            )

        with self.lock:

            self.speed = speed

    @staticmethod
    def approach(
        current,
        target,
        rate,
    ):

        if current < target:

            return min(
                target,
                current + rate,
            )

        return max(
            target,
            current - rate,
        )

    def generate_telemetry(self):

        if self.mode == "overheating":

            self.coolant = min(
                260.0,
                self.coolant + 0.4,
            )

        else:

            self.coolant = self.approach(
                self.coolant,
                195.0,
                0.25,
            )

        if self.mode == "low_voltage":

            self.voltage = max(
                10.5,
                self.voltage - 0.035,
            )

        elif self.mode == "high_voltage":

            self.voltage = min(
                16.5,
                self.voltage + 0.025,
            )

        else:

            self.voltage = self.approach(
                self.voltage,
                14.2,
                0.05,
            )

        telemetry = build_demo_telemetry(
            self.second,
            overheating=False,
        )

        telemetry["coolant_temp_f"] = (
            self.coolant
        )

        telemetry["adapter_voltage"] = (
            self.voltage
        )

        telemetry["control_module_voltage"] = (
            self.voltage - 0.1
        )

        # Deliberately introduce missing readings.
        # The real predictor must reject low-quality
        # observation windows.

        if self.mode == "sensor_failure":

            telemetry["coolant_temp_f"] = None

            telemetry["adapter_voltage"] = None

        return telemetry

    def process_prediction(self, telemetry):

        result = self.predictor.ingest(
            self.second,
            telemetry,
        )

        if result is None:

            return

        previous = self.latest_prediction

        self.latest_prediction = result

        if result["status"] != "ready":

            previous_status = (
                previous.get("status")
                if previous
                else None
            )

            if (
                result["status"]
                == "insufficient_data"
                and previous_status
                != "insufficient_data"
            ):

                self.add_event(
                    "quality",
                    "Prediction suspended: "
                    "insufficient sensor coverage",
                )

            self.warning_times.clear()

            return

        for target, risk in result[
            "targets"
        ].items():

            transition = risk["transition"]

            if transition == "activated":

                self.warning_times[target] = (
                    self.second
                )

                self.add_event(
                    "prediction",
                    risk["display_name"]
                    + " activated",
                )

            elif transition == "cleared":

                self.add_event(
                    "prediction",
                    risk["display_name"]
                    + " cleared",
                )

                # Preserve activation time when
                # an actual threshold has been
                # reached, for lead-time reporting.

                if not risk["current_fault"]:

                    self.warning_times.pop(
                        target,
                        None,
                    )

    def process_diagnostics(self, telemetry):

        """
        Simplified demonstration diagnostics.

        These are not the production firmware's
        complete diagnostic state machine.
        """

        coolant = telemetry[
            "coolant_temp_f"
        ]

        voltage = telemetry[
            "adapter_voltage"
        ]

        conditions = {

            "overheating_risk": (
                coolant is not None
                and coolant >= COOLANT_WARNING_F
            ),

            "low_voltage_risk": (
                voltage is not None
                and voltage <= LOW_CHARGING_VOLTAGE
            ),

            "high_voltage_risk": (
                voltage is not None
                and voltage >= HIGH_CHARGING_VOLTAGE
            ),

            "critical_overheating": (
                coolant is not None
                and coolant >= COOLANT_CRITICAL_F
            ),

        }

        for target, condition in conditions.items():

            required = (
                2
                if target == "critical_overheating"
                else 5
            )

            count = self.diagnostic_counts.get(
                target,
                0,
            )

            count = count + 1 if condition else 0

            self.diagnostic_counts[target] = count

            previous = self.diagnostic_states.get(
                target,
                False,
            )

            active = count >= required

            self.diagnostic_states[target] = active

            if active and not previous:

                self.add_event(
                    "diagnostic",
                    f"Demo diagnostic activated: {target}",
                )

                warning_time = self.warning_times.pop(
                    target, None
                )

                if warning_time is not None:

                    lead = (
                        self.second - warning_time
                    )

                    if lead >= 0:

                        self.lead_times[target] = lead

                        self.add_event(
                            "performance",
                            f"Predictive warning preceded "
                            f"demo diagnostic by {lead}s",
                        )

            elif previous and not active:

                self.add_event(
                    "diagnostic",
                    f"Demo diagnostic cleared: {target}",
                )

    def tick(self):

        with self.lock:

            telemetry = self.generate_telemetry()

            self.latest_telemetry = telemetry

            self.process_prediction(telemetry)

            self.process_diagnostics(telemetry)

            self.history.append({

                "second": self.second,

                "coolant": telemetry[
                    "coolant_temp_f"
                ],

                "voltage": telemetry[
                    "adapter_voltage"
                ],

                "speed": telemetry[
                    "speed_mph"
                ],

                "rpm": telemetry[
                    "engine_rpm"
                ],

            })

            self.second += 1

    def run(self):

        deadline = time.monotonic()

        while not self.stop_event.is_set():

            with self.lock:

                running = self.running

                speed = self.speed

            if not running:

                deadline = time.monotonic()

                self.stop_event.wait(0.05)

                continue

            now = time.monotonic()

            if now < deadline:

                self.stop_event.wait(
                    min(
                        deadline - now,
                        0.05,
                    )
                )

                continue

            try:

                with self.lock:

                    if self.running:

                        self.tick()

            except Exception as exc:
                logging.getLogger(__name__).exception("Simulation paused at tick %d", self.second)
                with self.lock:

                    self.error = str(exc)

                    self.running = False

                    self.add_event(
                        "error",
                        self.error,
                    )

            deadline = (
                time.monotonic()
                + 1.0 / speed
            )

    def start_worker(self):

        self.stop_event.clear()

        self.worker = threading.Thread(
            target=self.run,
            daemon=True,
            name="drivesense-live-demo",
        )

        self.worker.start()

    def shutdown(self):

        self.stop_event.set()

        if self.worker is not None:

            self.worker.join(timeout=5)

    def snapshot(self):

        with self.lock:

            return {

                "version": DEMO_VERSION,

                "source": "Synthetic simulation",

                "experimental": True,

                "real_vehicle_validated": False,

                "running": self.running,

                "simulation_speed": self.speed,

                "mode": self.mode,

                "elapsed_seconds": self.second,

                "telemetry": self.latest_telemetry,

                "prediction": self.latest_prediction,

                "diagnostics": dict(
                    self.diagnostic_states
                ),

                "lead_times": dict(
                    self.lead_times
                ),

                "history": list(self.history),

                "events": list(self.events),

                "error": self.error,

            }


simulation = None


@asynccontextmanager
async def lifespan(app):

    global simulation

    simulation = LiveSimulation()

    simulation.start_worker()

    print(
        "[DriveSense] Frozen predictor loaded"
    )

    print(
        "[DriveSense] Live simulation ready"
    )

    try:

        yield

    finally:

        simulation.shutdown()


app = FastAPI(
    title="DriveSense Live Intelligence",
    version=DEMO_VERSION,
    lifespan=lifespan,
)


@app.get("/")
def dashboard():

    if not HTML_PATH.exists():

        raise HTTPException(
            status_code=404,
            detail="Dashboard HTML not created yet",
        )

    return FileResponse(HTML_PATH)


@app.get("/api/live/status")
def status():

    return simulation.snapshot()


@app.post("/api/live/start")
def start():

    with simulation.lock:

        simulation.running = True

        simulation.error = None

        simulation.add_event(
            "system",
            "Simulation started",
        )

    return {"success": True}


@app.post("/api/live/pause")
def pause():

    with simulation.lock:

        simulation.running = False

        simulation.add_event(
            "system",
            "Simulation paused",
        )

    return {"success": True}


@app.post("/api/live/reset")
def reset():

    simulation.reset()

    return {"success": True}


@app.post("/api/live/mode/{mode}")
def set_mode(mode: str):

    try:

        simulation.set_mode(mode)

    except ValueError as exc:

        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc

    return {
        "success": True,
        "mode": mode,
    }


@app.post("/api/live/speed/{speed}")
def set_speed(speed: int):

    try:

        simulation.set_speed(speed)

    except ValueError as exc:

        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc

    return {
        "success": True,
        "speed": speed,
    }


if __name__ == "__main__":

    import uvicorn

    uvicorn.run(
        app,
        host="127.0.0.1",
        port=8001,
        log_level="warning",
    )
