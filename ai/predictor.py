
"""
DriveSense V1
Stage 19.8 - Reusable Prediction Engine

Experimental hybrid predictive intelligence.

Supports:
    - Streaming telemetry
    - Historical telemetry replay
    - Rolling observation windows
    - Feature extraction and normalization
    - Neural network inference
    - Mathematical trend projection
    - Persistent predictive warnings

No model training or database writes.
"""

import json
import math

from collections import deque
from dataclasses import dataclass

import numpy as np
import torch

from ai.config import (
    SENSOR_FEATURES,
    PREDICTION_TARGETS,
    OBSERVATION_WINDOW_SECONDS,
    PREDICTION_HORIZON_SECONDS,
    WINDOW_STRIDE_SECONDS,
    MIN_VALID_SENSOR_RATIO,
    COOLANT_WARNING_F,
    LOW_CHARGING_VOLTAGE,
    HIGH_CHARGING_VOLTAGE,
)

from ai.temporal_features import (
    FEATURE_NAMES,
    FEATURE_COUNT,
    extract_window_features,
)

from ai.checkpoint import (
    BEST_CHECKPOINT_PATH,
    load_checkpoint,
    restore_model,
)

from ai.finalize_model import (
    CONFIG_PATH,
    REPORT_PATH as FINAL_REPORT_PATH,
)

from ai.validate_dataset import calculate_sha256


PREDICTOR_VERSION = "1.0.0"

DISPLAY_NAMES = {
    "overheating_risk": "Engine overheating risk",
    "low_voltage_risk": "Low charging voltage risk",
    "high_voltage_risk": "High charging voltage risk",
}


def sensor_health(window):
    """Flag missing input and abrupt changes without changing model decisions."""
    availability = np.isfinite(window).mean(axis=0)
    missing = {name: round(float(ratio), 4)
               for name, ratio in zip(SENSOR_FEATURES, availability) if ratio < 1}
    unusual = []
    # Use only earlier samples as the reference. Floors prevent tiny rounding
    # changes in a steady signal from triggering a zero-deviation alarm.
    for name, floor in (("coolant_temp_f", 10.0), ("adapter_voltage", 1.0)):
        values = window[:, SENSOR_FEATURES.index(name)]
        history = values[:-1][np.isfinite(values[:-1])]
        if len(history) < 20 or not np.isfinite(values[-1]):
            continue
        center = np.median(history)
        mad = np.median(np.abs(history - center))
        if abs(values[-1] - center) > max(floor, 6 * 1.4826 * mad):
            unusual.append(name)
    return {"incomplete_sensors": missing, "unusual_changes": unusual}


@dataclass
class WarningState:

    consecutive_predictions: int = 0
    active: bool = False
    activated_at: int | None = None


class DriveSensePredictor:

    def __init__(self):

        self.device = torch.device("cpu")

        with CONFIG_PATH.open(
            "r", encoding="utf-8"
        ) as file:

            self.configuration = json.load(file)

        with FINAL_REPORT_PATH.open(
            "r", encoding="utf-8"
        ) as file:

            report = json.load(file)

        if report["evaluation_status"] != "completed":

            raise RuntimeError(
                "Independent model evaluation incomplete"
            )

        if (
            calculate_sha256(CONFIG_PATH)
            != report["configuration_fingerprint"]
        ):

            raise RuntimeError(
                "Frozen configuration fingerprint mismatch"
            )

        if not BEST_CHECKPOINT_PATH.exists():
            from ai.export_loader import load_export

            self.model, preprocessing = load_export(self.configuration)
        else:
            if (
                calculate_sha256(BEST_CHECKPOINT_PATH)
                != self.configuration[
                    "checkpoint_fingerprint"
                ]
            ):

                raise RuntimeError(
                    "Model checkpoint fingerprint mismatch"
                )

            checkpoint = load_checkpoint(
                BEST_CHECKPOINT_PATH,
                self.configuration[
                    "dataset_fingerprint"
                ],
            )

            self.model, _ = restore_model(
                checkpoint,
                device=self.device,
                restore_optimizer=False,
            )

            self.model.eval()

            preprocessing = checkpoint["preprocessing"]

        if (
            preprocessing["feature_names"]
            != list(FEATURE_NAMES)
        ):

            raise RuntimeError(
                "Model feature ordering mismatch"
            )

        self.means = (
            preprocessing["means"]
            .cpu()
            .numpy()
            .astype(np.float64)
        )

        self.scales = (
            preprocessing["scales"]
            .cpu()
            .numpy()
            .astype(np.float64)
        )

        self.constant_mask = (
            preprocessing["constant_feature_mask"]
            .cpu()
            .numpy()
        )

        self.feature_indices = {
            name: index
            for index, name in enumerate(FEATURE_NAMES)
        }

        self.reset()

    def reset(self):

        self.observations = deque(
            maxlen=OBSERVATION_WINDOW_SECONDS
        )

        self.last_timestamp = None
        self.last_prediction_timestamp = None
        self.latest_result = None

        self.predictions_generated = 0
        self.quality_rejections = 0

        self.warning_states = {
            target: WarningState()
            for target in PREDICTION_TARGETS
        }

    def reset_warnings(self):

        self.warning_states = {
            target: WarningState()
            for target in PREDICTION_TARGETS
        }

    @staticmethod
    def sanitize_value(value):

        if value is None or isinstance(value, (bool, np.bool_)):

            return np.nan

        try:

            value = float(value)

        except (TypeError, ValueError, OverflowError):

            return np.nan

        if not math.isfinite(value):

            return np.nan

        return value

    def create_observation(self, telemetry):

        return np.asarray(
            [
                self.sanitize_value(
                    telemetry.get(sensor)
                )
                for sensor in SENSOR_FEATURES
            ],
            dtype=np.float64,
        )

    def normalize(self, features):

        features = np.asarray(
            features,
            dtype=np.float64,
        )

        if features.shape != (FEATURE_COUNT,):

            raise ValueError(
                "Unexpected feature dimensions"
            )

        normalized = (
            (features - self.means)
            / self.scales
        ).astype(np.float32)

        normalized[self.constant_mask] = 0.0

        if not np.isfinite(normalized).all():

            raise FloatingPointError(
                "Non-finite normalized features"
            )

        return normalized

    @torch.inference_mode()
    def predict_scores(self, features):

        normalized = self.normalize(features)

        tensor = torch.from_numpy(
            normalized
        ).unsqueeze(0)

        logits = self.model(tensor)

        scores = torch.sigmoid(logits)

        if not torch.isfinite(scores).all().item():

            raise FloatingPointError(
                "Non-finite prediction scores"
            )

        return scores.squeeze(0).cpu().numpy()

    def physical_projection(self, features):

        def get(name):

            return float(
                features[self.feature_indices[name]]
            )

        coolant = get(
            "coolant_temp_f__latest"
        )

        coolant_slope = get(
            "coolant_temp_f__slope"
        )

        coolant_age = get(
            "coolant_temp_f__reading_age"
        )

        voltage = get(
            "adapter_voltage__latest"
        )

        voltage_slope = get(
            "adapter_voltage__slope"
        )

        voltage_age = get(
            "adapter_voltage__reading_age"
        )

        horizon = PREDICTION_HORIZON_SECONDS

        projected_coolant = (
            coolant
            + coolant_slope
            * (horizon + coolant_age)
        )

        projected_voltage = (
            voltage
            + voltage_slope
            * (horizon + voltage_age)
        )

        return {
            "overheating_risk": {
                "current_value": coolant,
                "projected_value": projected_coolant,
                "physical_threshold": COOLANT_WARNING_F,
                "current_fault": (
                    coolant >= COOLANT_WARNING_F
                ),
                "projected_crossing": (
                    max(coolant, projected_coolant)
                    >= COOLANT_WARNING_F
                ),
                "unit": "F",
            },
            "low_voltage_risk": {
                "current_value": voltage,
                "projected_value": projected_voltage,
                "physical_threshold": LOW_CHARGING_VOLTAGE,
                "current_fault": (
                    voltage <= LOW_CHARGING_VOLTAGE
                ),
                "projected_crossing": (
                    min(voltage, projected_voltage)
                    <= LOW_CHARGING_VOLTAGE
                ),
                "unit": "V",
            },
            "high_voltage_risk": {
                "current_value": voltage,
                "projected_value": projected_voltage,
                "physical_threshold": HIGH_CHARGING_VOLTAGE,
                "current_fault": (
                    voltage >= HIGH_CHARGING_VOLTAGE
                ),
                "projected_crossing": (
                    max(voltage, projected_voltage)
                    >= HIGH_CHARGING_VOLTAGE
                ),
                "unit": "V",
            },
        }

    def update_warning(
        self,
        target,
        positive,
        timestamp,
    ):

        state = self.warning_states[target]

        settings = self.configuration[
            "targets"
        ][target]

        persistence = settings[
            "persistence_windows"
        ]

        transition = None

        if positive:

            state.consecutive_predictions += 1

            if (
                not state.active
                and state.consecutive_predictions
                >= persistence
            ):

                state.active = True
                state.activated_at = timestamp
                transition = "activated"

        else:

            if state.active:

                transition = "cleared"

            state.active = False
            state.activated_at = None
            state.consecutive_predictions = 0

        return {
            "active": state.active,
            "transition": transition,
            "activated_at": state.activated_at,
            "consecutive_predictions": (
                state.consecutive_predictions
            ),
            "required_predictions": persistence,
        }

    def status_result(
        self,
        timestamp,
        status,
        reason,
        availability=None,
    ):

        result = {
            "predictor_version": PREDICTOR_VERSION,
            "timestamp": timestamp,
            "status": status,
            "reason": reason,
            "experimental": True,
            "real_vehicle_validated": False,
            "observation_samples": len(
                self.observations
            ),
            "required_samples": (
                OBSERVATION_WINDOW_SECONDS
            ),
            "minimum_sensor_availability": availability,
            "prediction_horizon_seconds": (
                PREDICTION_HORIZON_SECONDS
            ),
            "predictions_generated": (
                self.predictions_generated
            ),
            "quality_rejections": (
                self.quality_rejections
            ),
            "targets": {},
            "active_warnings": [],
        }

        self.latest_result = result

        return result

    def evaluate_window(self, timestamp):

        times = np.asarray(
            [
                observation[0]
                for observation in self.observations
            ],
            dtype=np.int64,
        )

        window = np.stack([
            observation[1]
            for observation in self.observations
        ])

        availability = np.mean(
            np.isfinite(window),
            axis=0,
        )

        minimum_availability = float(
            availability.min()
        )

        if (
            minimum_availability
            < MIN_VALID_SENSOR_RATIO
        ):

            self.quality_rejections += 1
            self.reset_warnings()

            rejected = self.status_result(
                timestamp,
                "insufficient_data",
                "Sensor availability below requirement",
                minimum_availability,
            )

            rejected.update(sensor_health(window))
            return rejected

        features = extract_window_features(
            window,
            times,
        )

        scores = self.predict_scores(features)

        projections = self.physical_projection(
            features
        )

        results = {}
        active_warnings = []

        for index, target in enumerate(
            PREDICTION_TARGETS
        ):

            settings = self.configuration[
                "targets"
            ][target]

            threshold = settings["ai_threshold"]

            score = float(scores[index])

            projection = projections[target]

            ai_positive = score >= threshold

            mathematical_positive = (
                projection["projected_crossing"]
            )

            # Existing faults belong to the independent
            # diagnostic engine, not predictive warnings.
            hybrid_positive = (
                ai_positive
                and mathematical_positive
                and not projection["current_fault"]
            )

            warning = self.update_warning(
                target,
                hybrid_positive,
                timestamp,
            )

            result = {
                "target": target,
                "display_name": DISPLAY_NAMES[target],
                "prediction_score": score,
                "ai_threshold": threshold,
                "ai_positive": ai_positive,
                "mathematical_positive": (
                    mathematical_positive
                ),
                "hybrid_positive": hybrid_positive,
                **projection,
                **warning,
            }

            results[target] = result

            if warning["active"]:

                active_warnings.append(target)

        self.predictions_generated += 1

        result = {
            "predictor_version": PREDICTOR_VERSION,
            "timestamp": timestamp,
            "status": "ready",
            **sensor_health(window),
            "experimental": True,
            "real_vehicle_validated": False,
            "observation_samples": len(
                self.observations
            ),
            "required_samples": (
                OBSERVATION_WINDOW_SECONDS
            ),
            "minimum_sensor_availability": (
                minimum_availability
            ),
            "prediction_horizon_seconds": (
                PREDICTION_HORIZON_SECONDS
            ),
            "predictions_generated": (
                self.predictions_generated
            ),
            "quality_rejections": (
                self.quality_rejections
            ),
            "targets": results,
            "active_warnings": active_warnings,
        }

        self.latest_result = result

        return result

    def ingest(self, timestamp, telemetry):

        """
        Accept one observation per integer second.

        Missing seconds are represented by NaN values.
        Duplicate or out-of-order timestamps are rejected.
        Returns a new result at each evaluation interval.
        Returns None between evaluation intervals.
        """

        if (
            isinstance(timestamp, bool)
            or not isinstance(
                timestamp, (int, np.integer)
            )
        ):

            raise ValueError(
                "Timestamp must be an integer second"
            )

        timestamp = int(timestamp)

        if timestamp < 0:

            raise ValueError(
                "Timestamp cannot be negative"
            )

        if self.last_timestamp is not None:

            if timestamp <= self.last_timestamp:

                raise ValueError(
                    "Telemetry timestamps must increase"
                )

            gap = (
                timestamp - self.last_timestamp
            )

            if gap >= OBSERVATION_WINDOW_SECONDS:

                self.observations.clear()
                self.reset_warnings()
                self.last_prediction_timestamp = None

            elif gap > 1:

                for missing in range(
                    self.last_timestamp + 1,
                    timestamp,
                ):

                    self.observations.append((
                        missing,
                        np.full(
                            len(SENSOR_FEATURES),
                            np.nan,
                        ),
                    ))

        observation = self.create_observation(
            telemetry
        )

        self.observations.append((
            timestamp,
            observation,
        ))

        self.last_timestamp = timestamp

        if (
            len(self.observations)
            < OBSERVATION_WINDOW_SECONDS
        ):

            return self.status_result(
                timestamp,
                "warming_up",
                "Collecting observation window",
            )

        if self.last_prediction_timestamp is not None:

            elapsed = (
                timestamp
                - self.last_prediction_timestamp
            )

            if elapsed < WINDOW_STRIDE_SECONDS:

                return None

            if elapsed != WINDOW_STRIDE_SECONDS:

                self.reset_warnings()

        self.last_prediction_timestamp = timestamp

        return self.evaluate_window(timestamp)

    def get_status(self):

        return self.latest_result


def build_demo_telemetry(
    second,
    overheating=False,
):

    coolant = 195.0

    if overheating:

        coolant = min(
            250.0,
            195.0 + second * 0.4,
        )

    return {
        "speed_mph": 45.0,
        "engine_rpm": 2200.0,
        "engine_load_pct": 48.0,
        "throttle_position_pct": 24.0,
        "engine_runtime_sec": 600.0 + second,
        "coolant_temp_f": coolant,
        "intake_air_temp_f": 85.0,
        "ambient_temp_f": 72.0,
        "adapter_voltage": 14.2,
        "control_module_voltage": 14.1,
        "manifold_pressure_kpa": 55.0,
        "mass_airflow_gps": 18.0,
    }


def run_demo(predictor, overheating=False):

    predictor.reset()

    name = (
        "DEVELOPING OVERHEATING"
        if overheating
        else "NORMAL OPERATION"
    )

    print()
    print("=" * 80)
    print(name)
    print("=" * 80)

    print(
        f"{'Time':>6}"
        f"{'Coolant':>10}"
        f"{'Projected':>12}"
        f"{'AI score':>12}"
        f"{'Hybrid':>10}"
        f"{'Warning':>12}"
    )

    for second in range(150):

        telemetry = build_demo_telemetry(
            second,
            overheating,
        )

        result = predictor.ingest(
            second,
            telemetry,
        )

        if (
            result is None
            or result["status"] != "ready"
        ):

            continue

        risk = result["targets"][
            "overheating_risk"
        ]

        print(
            f"{second:>5}s"
            f"{risk['current_value']:>10.1f}"
            f"{risk['projected_value']:>12.1f}"
            f"{risk['prediction_score']:>12.6f}"
            f"{str(risk['hybrid_positive']):>10}"
            f"{str(risk['active']):>12}"
        )

        for target in result["targets"].values():

            if target["transition"] == "activated":

                print(
                    f"  [PREDICTIVE WARNING] "
                    f"{target['display_name']}"
                )

            elif target["transition"] == "cleared":

                print(
                    f"  [WARNING CLEARED] "
                    f"{target['display_name']}"
                )

    print()
    print(
        f"Predictions generated: "
        f"{predictor.predictions_generated}"
    )

    print(
        f"Quality rejections: "
        f"{predictor.quality_rejections}"
    )


def main():

    print("=" * 80)
    print("DRIVESENSE PREDICTIVE INTELLIGENCE ENGINE")
    print("=" * 80)

    predictor = DriveSensePredictor()

    print("[PASS] Frozen model loaded")
    print("[PASS] Configuration fingerprint verified")
    print("[PASS] Preprocessing parameters loaded")

    print(
        f"Observation window: "
        f"{OBSERVATION_WINDOW_SECONDS}s"
    )

    print(
        f"Prediction horizon: "
        f"{PREDICTION_HORIZON_SECONDS}s"
    )

    print(
        f"Prediction interval: "
        f"{WINDOW_STRIDE_SECONDS}s"
    )

    print(f"Input features: {FEATURE_COUNT}")

    run_demo(
        predictor,
        overheating=False,
    )

    run_demo(
        predictor,
        overheating=True,
    )

    print()
    print("=" * 80)
    print("PREDICTOR DEMONSTRATION COMPLETE")
    print("EXPERIMENTAL MODEL - NOT REAL VEHICLE VALIDATED")
    print("=" * 80)


if __name__ == "__main__":
    main()
