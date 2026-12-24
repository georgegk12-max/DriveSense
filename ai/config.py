
"""
DriveSense V1
Predictive Intelligence Configuration

Central configuration for synthetic dataset generation,
feature engineering, model training and evaluation.
"""

from pathlib import Path


# ==========================================================
# PROJECT PATHS
# ==========================================================

AI_DIR = Path(__file__).resolve().parent
PROJECT_DIR = AI_DIR.parent

DATASET_DIR = AI_DIR / "datasets"
MODEL_DIR = AI_DIR / "models"
REPORT_DIR = AI_DIR / "reports"

DATASET_PATH = DATASET_DIR / "synthetic_telemetry.csv"
MANIFEST_PATH = DATASET_DIR / "session_manifest.csv"

DATASET_VERSION = "1.0.0"
MODEL_VERSION = "0.1.0"


# ==========================================================
# REPRODUCIBILITY
# ==========================================================

RANDOM_SEED = 42


# ==========================================================
# DATASET GENERATION
# ==========================================================

TOTAL_SESSIONS = 2000

MIN_SESSION_SECONDS = 300
MAX_SESSION_SECONDS = 1200

SAMPLE_INTERVAL_SECONDS = 1

NORMAL_SESSION_RATIO = 0.50

SENSOR_NOISE_ENABLED = True
MISSING_READINGS_ENABLED = True

MISSING_READING_PROBABILITY = 0.01


# ==========================================================
# OPERATING CONDITIONS
# ==========================================================

DRIVING_PROFILES = (
    "city",
    "highway",
    "mixed",
    "stop_and_go",
    "extended_idle",
    "high_load",
)

FAULT_TYPES = (
    "normal",
    "engine_overheating",
    "low_charging_voltage",
    "high_charging_voltage",
)


# ==========================================================
# TELEMETRY FEATURES
# ==========================================================

SENSOR_FEATURES = (
    "speed_mph",
    "engine_rpm",
    "engine_load_pct",
    "throttle_position_pct",
    "engine_runtime_sec",
    "coolant_temp_f",
    "intake_air_temp_f",
    "ambient_temp_f",
    "adapter_voltage",
    "control_module_voltage",
    "manifold_pressure_kpa",
    "mass_airflow_gps",
)


# ==========================================================
# PREDICTION SETTINGS
# ==========================================================

OBSERVATION_WINDOW_SECONDS = 30
PREDICTION_HORIZON_SECONDS = 60

WINDOW_STRIDE_SECONDS = 5

MIN_VALID_SENSOR_RATIO = 0.80

PREDICTION_TARGETS = (
    "overheating_risk",
    "low_voltage_risk",
    "high_voltage_risk",
)


# ==========================================================
# EXPERIMENTAL DIAGNOSTIC THRESHOLDS
# ==========================================================

COOLANT_WARNING_F = 230.0
COOLANT_CRITICAL_F = 250.0

LOW_CHARGING_VOLTAGE = 12.0
HIGH_CHARGING_VOLTAGE = 15.2
CRITICAL_CHARGING_VOLTAGE = 16.0

WARNING_PERSISTENCE_SECONDS = 5
CRITICAL_PERSISTENCE_SECONDS = 2


# ==========================================================
# DATASET SPLITTING
# ==========================================================

TRAIN_RATIO = 0.70
VALIDATION_RATIO = 0.15
TEST_RATIO = 0.15


# ==========================================================
# NEURAL NETWORK TRAINING
# ==========================================================

BATCH_SIZE = 256

LEARNING_RATE = 0.001

MAX_EPOCHS = 100
EARLY_STOPPING_PATIENCE = 10

HIDDEN_LAYER_SIZES = (64, 32, 16)

DROPOUT_RATE = 0.10

PREFERRED_DEVICE = "cuda"


# ==========================================================
# CONFIGURATION VALIDATION
# ==========================================================

def validate_config():

    assert TOTAL_SESSIONS > 0

    assert 0 < MIN_SESSION_SECONDS <= MAX_SESSION_SECONDS

    assert SAMPLE_INTERVAL_SECONDS > 0

    assert OBSERVATION_WINDOW_SECONDS > 0
    assert PREDICTION_HORIZON_SECONDS > 0
    assert WINDOW_STRIDE_SECONDS > 0

    assert MIN_SESSION_SECONDS >= (
        OBSERVATION_WINDOW_SECONDS
        + PREDICTION_HORIZON_SECONDS
    )

    assert 0 <= NORMAL_SESSION_RATIO <= 1
    assert 0 <= MISSING_READING_PROBABILITY <= 1
    assert 0 < MIN_VALID_SENSOR_RATIO <= 1

    assert all(
        0 < ratio < 1
        for ratio in (
            TRAIN_RATIO,
            VALIDATION_RATIO,
            TEST_RATIO,
        )
    )

    assert abs(
        TRAIN_RATIO
        + VALIDATION_RATIO
        + TEST_RATIO
        - 1.0
    ) < 1e-9

    assert COOLANT_WARNING_F < COOLANT_CRITICAL_F

    assert (
        LOW_CHARGING_VOLTAGE
        < HIGH_CHARGING_VOLTAGE
        < CRITICAL_CHARGING_VOLTAGE
    )

    assert BATCH_SIZE > 0
    assert LEARNING_RATE > 0
    assert MAX_EPOCHS > 0

    assert 0 <= DROPOUT_RATE < 1

    assert len(SENSOR_FEATURES) == len(set(SENSOR_FEATURES))

    for directory in (
        DATASET_DIR,
        MODEL_DIR,
        REPORT_DIR,
    ):
        directory.mkdir(
            parents=True,
            exist_ok=True,
        )

    return True


# ==========================================================
# STANDALONE VERIFICATION
# ==========================================================

if __name__ == "__main__":

    validate_config()

    average_duration = (
        MIN_SESSION_SECONDS
        + MAX_SESSION_SECONDS
    ) / 2

    estimated_samples = int(
        TOTAL_SESSIONS
        * average_duration
        / SAMPLE_INTERVAL_SECONDS
    )

    print("=" * 60)
    print("DRIVESENSE V1 - AI CONFIGURATION")
    print("=" * 60)

    print(f"Dataset version: {DATASET_VERSION}")
    print(f"Model version: {MODEL_VERSION}")
    print(f"Random seed: {RANDOM_SEED}")

    print("\nDATASET")
    print(f"Total sessions: {TOTAL_SESSIONS:,}")
    print(f"Estimated samples: {estimated_samples:,}")
    print(f"Normal session ratio: {NORMAL_SESSION_RATIO:.0%}")
    print(f"Driving profiles: {len(DRIVING_PROFILES)}")
    print(f"Sensor features: {len(SENSOR_FEATURES)}")
    print(f"Prediction targets: {len(PREDICTION_TARGETS)}")

    print("\nPREDICTION")
    print(f"Observation window: {OBSERVATION_WINDOW_SECONDS}s")
    print(f"Prediction horizon: {PREDICTION_HORIZON_SECONDS}s")
    print(f"Window stride: {WINDOW_STRIDE_SECONDS}s")

    print("\nDATASET SPLIT")
    print(f"Training: {TRAIN_RATIO:.0%}")
    print(f"Validation: {VALIDATION_RATIO:.0%}")
    print(f"Testing: {TEST_RATIO:.0%}")

    print("\nTRAINING")
    print(f"Preferred device: {PREFERRED_DEVICE}")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Learning rate: {LEARNING_RATE}")
    print(f"Maximum epochs: {MAX_EPOCHS}")
    print(f"Hidden layers: {HIDDEN_LAYER_SIZES}")

    print("\nDIRECTORIES")
    print(f"Datasets: {DATASET_DIR}")
    print(f"Models: {MODEL_DIR}")
    print(f"Reports: {REPORT_DIR}")

    print("\n" + "=" * 60)
    print("AI CONFIGURATION VALIDATION PASSED")
    print("=" * 60)
