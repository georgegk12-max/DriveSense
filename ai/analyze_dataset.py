
"""
DriveSense V1
Statistical and Physical Dataset Analysis

Analyzes synthetic sensor distributions,
driving behavior, physical relationships,
fault trajectories and measurement quality.

Produces statistical reports and figures.

Does not modify the original dataset.
"""

import json
import time

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from ai.config import (
    DATASET_PATH,
    MANIFEST_PATH,
    REPORT_DIR,
    DATASET_VERSION,
    RANDOM_SEED,
    SENSOR_FEATURES,
    DRIVING_PROFILES,
    FAULT_TYPES,
    COOLANT_WARNING_F,
    LOW_CHARGING_VOLTAGE,
    HIGH_CHARGING_VOLTAGE,
)

from ai.sensor_quality import (
    SENSOR_SETTINGS,
)

from ai.validate_dataset import (
    calculate_sha256,
    require,
)


# ==========================================================
# REPORT SETTINGS
# ==========================================================

PLOT_DIR = REPORT_DIR / "dataset_plots"

STRUCTURAL_REPORT = (
    REPORT_DIR
    / "dataset_structural_validation.json"
)

STATISTICAL_REPORT = (
    REPORT_DIR
    / "dataset_statistical_analysis.json"
)

FAULT_COLORS = {
    "normal": "#22c55e",
    "engine_overheating": "#ef4444",
    "low_charging_voltage": "#3b82f6",
    "high_charging_voltage": "#f59e0b",
}

plt.style.use("dark_background")

plt.rcParams.update({
    "figure.facecolor": "#0f172a",
    "axes.facecolor": "#111827",
    "axes.edgecolor": "#475569",
    "axes.labelcolor": "#e2e8f0",
    "axes.titlecolor": "#f8fafc",
    "xtick.color": "#cbd5e1",
    "ytick.color": "#cbd5e1",
    "grid.color": "#334155",
    "grid.alpha": 0.35,
    "font.size": 10,
    "figure.dpi": 120,
    "savefig.dpi": 160,
})


# ==========================================================
# DATASET FINGERPRINT VERIFICATION
# ==========================================================

def verify_dataset_fingerprints():

    require(
        STRUCTURAL_REPORT.is_file(),
        "Structural validation report exists",
    )

    report = json.loads(
        STRUCTURAL_REPORT.read_text(
            encoding="utf-8"
        )
    )

    require(
        report["structural_validation"]
        == "passed",
        "Previous structural validation passed",
    )

    require(
        report["dataset_version"]
        == DATASET_VERSION,
        "Dataset version matches",
    )

    require(
        calculate_sha256(DATASET_PATH)
        == report["files"]["telemetry"]["sha256"],
        "Telemetry fingerprint unchanged",
    )

    require(
        calculate_sha256(MANIFEST_PATH)
        == report["files"]["manifest"]["sha256"],
        "Manifest fingerprint unchanged",
    )

    return report["files"]


# ==========================================================
# LOAD DATASET
# ==========================================================

def load_dataset():

    print("\nLoading validated dataset...")

    telemetry = pd.read_csv(
        DATASET_PATH,
        dtype={
            "session_id": "string",
            "elapsed_sec": np.int32,
        },
    )

    manifest = pd.read_csv(
        MANIFEST_PATH,
        dtype={
            "session_id": "string",
            "session_seed": "int64",
        },
    )

    return telemetry, manifest


# ==========================================================
# SENSOR STATISTICS
# ==========================================================

def analyze_sensor_statistics(
    telemetry,
):

    print("\nSENSOR STATISTICS")

    statistics = {}

    for feature in SENSOR_FEATURES:

        values = telemetry[
            feature
        ].to_numpy(
            dtype=np.float64
        )

        valid = values[
            np.isfinite(values)
        ]

        require(
            len(valid) > 0,
            f"{feature}: valid readings available",
        )

        settings = SENSOR_SETTINGS[
            feature
        ]

        require(
            np.min(valid)
            >= settings["minimum"] - 1e-5
            and np.max(valid)
            <= settings["maximum"] + 1e-5,
            f"{feature}: measurement bounds",
        )

        percentiles = np.percentile(
            valid,
            [1, 5, 25, 50, 75, 95, 99],
        )

        statistics[feature] = {
            "minimum": float(np.min(valid)),
            "maximum": float(np.max(valid)),
            "mean": float(np.mean(valid)),
            "std": float(np.std(valid)),
            "p01": float(percentiles[0]),
            "p05": float(percentiles[1]),
            "p25": float(percentiles[2]),
            "median": float(percentiles[3]),
            "p75": float(percentiles[4]),
            "p95": float(percentiles[5]),
            "p99": float(percentiles[6]),
            "valid_samples": len(valid),
            "missing_samples": (
                len(values) - len(valid)
            ),
            "availability_pct": float(
                len(valid)
                / len(values)
                * 100.0
            ),
        }

    print("\nSENSOR DISTRIBUTION SUMMARY")

    print(
        f"{'Sensor':30s}"
        f"{'Min':>12s}"
        f"{'Mean':>12s}"
        f"{'Max':>12s}"
    )

    for feature, stats in statistics.items():

        print(
            f"{feature:30s}"
            f"{stats['minimum']:12.2f}"
            f"{stats['mean']:12.2f}"
            f"{stats['maximum']:12.2f}"
        )

    return statistics


# ==========================================================
# SESSION STATISTICS
# ==========================================================

def analyze_sessions(
    telemetry,
    manifest,
):

    print("\nSESSION STATISTICS")

    grouped = telemetry.groupby(
        "session_id",
        sort=False,
    )

    session_stats = grouped.agg(
        mean_speed=("speed_mph", "mean"),
        maximum_speed=("speed_mph", "max"),
        mean_rpm=("engine_rpm", "mean"),
        mean_load=("engine_load_pct", "mean"),
        mean_throttle=(
            "throttle_position_pct",
            "mean",
        ),
        mean_coolant=(
            "coolant_temp_f",
            "mean",
        ),
        peak_coolant=(
            "truth_coolant_temp_f",
            "max",
        ),
        minimum_voltage=(
            "truth_adapter_voltage",
            "min",
        ),
        maximum_voltage=(
            "truth_adapter_voltage",
            "max",
        ),
    ).reset_index()

    session_stats = session_stats.merge(
        manifest,
        on="session_id",
        how="inner",
        validate="one_to_one",
    )

    require(
        len(session_stats) == len(manifest),
        "All session statistics generated",
    )

    profile_summary = {}

    for profile in DRIVING_PROFILES:

        subset = session_stats[
            session_stats["driving_profile"]
            == profile
        ]

        profile_summary[profile] = {
            "sessions": len(subset),
            "mean_speed_mph": float(
                subset["mean_speed"].mean()
            ),
            "mean_rpm": float(
                subset["mean_rpm"].mean()
            ),
            "mean_load_pct": float(
                subset["mean_load"].mean()
            ),
            "mean_throttle_pct": float(
                subset["mean_throttle"].mean()
            ),
        }

        print(
            f"{profile:18s} | "
            f"Speed: "
            f"{subset['mean_speed'].mean():6.2f} MPH | "
            f"RPM: "
            f"{subset['mean_rpm'].mean():7.2f} | "
            f"Load: "
            f"{subset['mean_load'].mean():6.2f}%"
        )

    require(
        profile_summary["extended_idle"]
        ["mean_speed_mph"] < 1.0,
        "Extended-idle sessions remain near zero speed",
    )

    require(
        profile_summary["highway"]
        ["mean_speed_mph"]
        >
        profile_summary["city"]
        ["mean_speed_mph"],
        "Highway speed exceeds city speed",
    )

    require(
        profile_summary["high_load"]
        ["mean_load_pct"]
        >
        profile_summary["city"]
        ["mean_load_pct"],
        "High-load profile increases engine load",
    )

    return session_stats, profile_summary


# ==========================================================
# PHYSICAL RELATIONSHIP CHECKS
# ==========================================================

def analyze_physical_relationships(
    telemetry,
    session_stats,
):

    print("\nPHYSICAL RELATIONSHIPS")

    correlations = telemetry[
        list(SENSOR_FEATURES)
    ].corr()

    speed_rpm = float(
        correlations.loc[
            "speed_mph",
            "engine_rpm",
        ]
    )

    load_throttle = float(
        correlations.loc[
            "engine_load_pct",
            "throttle_position_pct",
        ]
    )

    voltage_relationship = float(
        correlations.loc[
            "adapter_voltage",
            "control_module_voltage",
        ]
    )

    rpm_airflow = float(
        correlations.loc[
            "engine_rpm",
            "mass_airflow_gps",
        ]
    )

    require(
        speed_rpm > 0.5,
        "Positive speed/RPM relationship",
    )

    require(
        load_throttle > 0.5,
        "Positive load/throttle relationship",
    )

    require(
        voltage_relationship > 0.9,
        "Strong adapter/ECU voltage relationship",
    )

    require(
        rpm_airflow > 0.4,
        "Positive RPM/airflow relationship",
    )

    normal = session_stats[
        session_stats["fault_type"]
        == "normal"
    ]

    require(
        normal["peak_coolant"]
        .lt(COOLANT_WARNING_F)
        .all(),
        "Normal clean coolant below warning threshold",
    )

    require(
        normal["minimum_voltage"]
        .ge(LOW_CHARGING_VOLTAGE)
        .all(),
        "Normal clean voltage above low threshold",
    )

    require(
        normal["maximum_voltage"]
        .le(HIGH_CHARGING_VOLTAGE)
        .all(),
        "Normal clean voltage below high threshold",
    )

    results = {
        "speed_rpm_correlation": speed_rpm,
        "load_throttle_correlation": load_throttle,
        "adapter_ecu_voltage_correlation": (
            voltage_relationship
        ),
        "rpm_airflow_correlation": rpm_airflow,
    }

    print("\nCORRELATION SUMMARY")

    for name, value in results.items():

        print(
            f"{name:38s} {value:.4f}"
        )

    return correlations, results


# ==========================================================
# MEASUREMENT ERROR ANALYSIS
# ==========================================================

def analyze_measurement_error(
    telemetry,
):

    print("\nMEASUREMENT ERROR ANALYSIS")

    results = {}

    for feature in (
        "coolant_temp_f",
        "adapter_voltage",
    ):

        observed = telemetry[
            feature
        ].to_numpy()

        truth = telemetry[
            f"truth_{feature}"
        ].to_numpy()

        valid = np.isfinite(
            observed
        )

        error = (
            observed[valid]
            - truth[valid]
        )

        mae = float(
            np.mean(np.abs(error))
        )

        rmse = float(
            np.sqrt(
                np.mean(error ** 2)
            )
        )

        results[feature] = {
            "mean_error": float(
                np.mean(error)
            ),
            "mae": mae,
            "rmse": rmse,
            "error_std": float(
                np.std(error)
            ),
            "maximum_absolute_error": float(
                np.max(np.abs(error))
            ),
        }

        print(
            f"{feature:25s} | "
            f"MAE: {mae:.4f} | "
            f"RMSE: {rmse:.4f}"
        )

    return results


# ==========================================================
# FAULT DISTRIBUTION ANALYSIS
# ==========================================================

def analyze_fault_distribution(
    manifest,
):

    print("\nFAULT DISTRIBUTION")

    crossing_columns = {
        "engine_overheating": (
            "overheating_crossing_second"
        ),
        "low_charging_voltage": (
            "low_voltage_crossing_second"
        ),
        "high_charging_voltage": (
            "high_voltage_crossing_second"
        ),
    }

    results = {}

    for fault in FAULT_TYPES:

        subset = manifest[
            manifest["fault_type"] == fault
        ]

        if fault == "normal":

            crossing_count = int(
                subset[
                    list(crossing_columns.values())
                ].notna().any(axis=1).sum()
            )

        else:

            crossing_count = int(
                subset[
                    crossing_columns[fault]
                ].notna().sum()
            )

        results[fault] = {
            "sessions": len(subset),
            "crossing_sessions": crossing_count,
            "non_crossing_sessions": (
                len(subset) - crossing_count
            ),
            "crossing_rate_pct": (
                crossing_count
                / len(subset)
                * 100.0
            ),
        }

        print(
            f"{fault:25s} | "
            f"Crossing: {crossing_count:4d} | "
            f"Non-crossing: "
            f"{len(subset)-crossing_count:4d}"
        )

    require(
        results["normal"]["crossing_sessions"] == 0,
        "Normal manifest sessions have no crossings",
    )

    for fault in crossing_columns:

        require(
            results[fault]["crossing_sessions"] > 0,
            f"{fault}: positive examples available",
        )

        require(
            results[fault]["non_crossing_sessions"] > 0,
            f"{fault}: non-crossing examples available",
        )

    return results


# ==========================================================
# PLOT UTILITIES
# ==========================================================

def save_figure(
    figure,
    filename,
):

    path = PLOT_DIR / filename

    figure.savefig(
        path,
        bbox_inches="tight",
    )

    plt.close(figure)

    print(
        f"[PLOT] {path.name}"
    )


# ==========================================================
# SENSOR DISTRIBUTION PLOT
# ==========================================================

def plot_sensor_distributions(
    telemetry,
):

    figure, axes = plt.subplots(
        4,
        3,
        figsize=(16, 14),
        constrained_layout=True,
    )

    figure.suptitle(
        "DriveSense V1 | Sensor Distributions",
        fontsize=20,
        fontweight="bold",
    )

    for axis, feature in zip(
        axes.flat,
        SENSOR_FEATURES,
    ):

        values = telemetry[
            feature
        ].dropna().to_numpy()

        axis.hist(
            values,
            bins=80,
            color="#38bdf8",
            alpha=0.85,
        )

        axis.set_title(
            feature.replace("_", " ")
        )

        axis.set_ylabel("Samples")
        axis.grid(True)

    save_figure(
        figure,
        "01_sensor_distributions.png",
    )


# ==========================================================
# CORRELATION HEATMAP
# ==========================================================

def plot_correlations(
    correlations,
):

    figure, axis = plt.subplots(
        figsize=(13, 11),
    )

    image = axis.imshow(
        correlations.to_numpy(),
        cmap="coolwarm",
        vmin=-1.0,
        vmax=1.0,
    )

    labels = [
        feature.replace("_", " ")
        for feature in SENSOR_FEATURES
    ]

    axis.set_xticks(
        range(len(labels)),
        labels,
        rotation=45,
        ha="right",
    )

    axis.set_yticks(
        range(len(labels)),
        labels,
    )

    for row in range(len(labels)):

        for column in range(len(labels)):

            value = correlations.iloc[
                row,
                column,
            ]

            axis.text(
                column,
                row,
                f"{value:.2f}",
                ha="center",
                va="center",
                color=(
                    "white"
                    if abs(value) > 0.65
                    else "#111827"
                ),
                fontsize=8,
            )

    figure.colorbar(
        image,
        ax=axis,
        label="Pearson correlation",
    )

    axis.set_title(
        "DriveSense V1 | Sensor Correlation Matrix",
        fontsize=17,
        pad=20,
    )

    save_figure(
        figure,
        "02_sensor_correlations.png",
    )


# ==========================================================
# DRIVING PROFILE COMPARISON
# ==========================================================

def plot_driving_profiles(
    profile_summary,
):

    figure, axes = plt.subplots(
        1,
        3,
        figsize=(16, 6),
        constrained_layout=True,
    )

    metrics = (
        ("mean_speed_mph", "Mean speed (MPH)"),
        ("mean_rpm", "Mean engine RPM"),
        ("mean_load_pct", "Mean engine load (%)"),
    )

    labels = [
        profile.replace("_", " ")
        for profile in DRIVING_PROFILES
    ]

    for axis, (metric, title) in zip(
        axes,
        metrics,
    ):

        values = [
            profile_summary[profile][metric]
            for profile in DRIVING_PROFILES
        ]

        axis.barh(
            labels,
            values,
            color="#38bdf8",
        )

        axis.set_title(title)
        axis.invert_yaxis()
        axis.grid(True, axis="x")

    figure.suptitle(
        "DriveSense V1 | Driving Profile Comparison",
        fontsize=19,
        fontweight="bold",
    )

    save_figure(
        figure,
        "03_driving_profiles.png",
    )


# ==========================================================
# REPRESENTATIVE FAULT TRAJECTORIES
# ==========================================================

def plot_fault_trajectories(
    telemetry,
    manifest,
):

    figure, axes = plt.subplots(
        3,
        1,
        figsize=(15, 13),
        constrained_layout=True,
    )

    specifications = (
        (
            "engine_overheating",
            "coolant_temp_f",
            "overheating_crossing_second",
            COOLANT_WARNING_F,
            "Coolant temperature (F)",
        ),
        (
            "low_charging_voltage",
            "adapter_voltage",
            "low_voltage_crossing_second",
            LOW_CHARGING_VOLTAGE,
            "Charging voltage (V)",
        ),
        (
            "high_charging_voltage",
            "adapter_voltage",
            "high_voltage_crossing_second",
            HIGH_CHARGING_VOLTAGE,
            "Charging voltage (V)",
        ),
    )

    for axis, specification in zip(
        axes,
        specifications,
    ):

        (
            fault,
            feature,
            crossing_column,
            threshold,
            ylabel,
        ) = specification

        candidates = manifest[
            (manifest["fault_type"] == fault)
            & manifest[crossing_column].notna()
        ]

        selected = candidates.sample(
            n=1,
            random_state=RANDOM_SEED,
        ).iloc[0]

        session = telemetry[
            telemetry["session_id"]
            == selected["session_id"]
        ]

        elapsed = session[
            "elapsed_sec"
        ].to_numpy()

        axis.plot(
            elapsed,
            session[f"truth_{feature}"],
            color="#f8fafc",
            linewidth=2.0,
            label="Clean ground truth",
        )

        axis.plot(
            elapsed,
            session[feature],
            color=FAULT_COLORS[fault],
            linewidth=1.0,
            alpha=0.65,
            label="Observed telemetry",
        )

        axis.axhline(
            threshold,
            color="#ef4444",
            linestyle="--",
            label="Warning threshold",
        )

        axis.axvline(
            selected["fault_onset_second"],
            color="#f59e0b",
            linestyle=":",
            label="Injected fault onset",
        )

        axis.axvline(
            selected[crossing_column],
            color="#a78bfa",
            linestyle="--",
            label="First threshold crossing",
        )

        axis.set_title(
            f"{fault.replace('_', ' ').title()} "
            f"| {selected['session_id']}"
        )

        axis.set_ylabel(ylabel)
        axis.set_xlabel("Elapsed seconds")
        axis.grid(True)
        axis.legend(loc="best", fontsize=8)

    figure.suptitle(
        "DriveSense V1 | Progressive Fault Trajectories",
        fontsize=19,
        fontweight="bold",
    )

    save_figure(
        figure,
        "04_fault_trajectories.png",
    )


# ==========================================================
# FAULT OUTCOME DISTRIBUTION
# ==========================================================

def plot_fault_outcomes(
    fault_summary,
):

    figure, axis = plt.subplots(
        figsize=(11, 6),
    )

    labels = [
        fault.replace("_", " ")
        for fault in FAULT_TYPES
    ]

    crossing = [
        fault_summary[fault]["crossing_sessions"]
        for fault in FAULT_TYPES
    ]

    non_crossing = [
        fault_summary[fault]["non_crossing_sessions"]
        for fault in FAULT_TYPES
    ]

    axis.bar(
        labels,
        non_crossing,
        color="#22c55e",
        label="No threshold crossing",
    )

    axis.bar(
        labels,
        crossing,
        bottom=non_crossing,
        color="#f59e0b",
        label="Threshold crossing",
    )

    axis.set_ylabel("Sessions")

    axis.set_title(
        "DriveSense V1 | Fault Outcome Distribution",
        fontsize=17,
    )

    axis.legend()
    axis.grid(True, axis="y")

    save_figure(
        figure,
        "05_fault_outcomes.png",
    )


# ==========================================================
# SENSOR AVAILABILITY PLOT
# ==========================================================

def plot_sensor_availability(
    statistics,
):

    figure, axis = plt.subplots(
        figsize=(12, 7),
    )

    labels = [
        feature.replace("_", " ")
        for feature in SENSOR_FEATURES
    ]

    availability = [
        statistics[feature]["availability_pct"]
        for feature in SENSOR_FEATURES
    ]

    axis.barh(
        labels,
        availability,
        color="#22c55e",
    )

    axis.set_xlim(0, 100)
    axis.invert_yaxis()
    axis.set_xlabel("Availability (%)")

    axis.set_title(
        "DriveSense V1 | Sensor Availability",
        fontsize=17,
    )

    for index, value in enumerate(
        availability
    ):

        axis.text(
            value - 1.0,
            index,
            f"{value:.2f}%",
            ha="right",
            va="center",
            color="white",
        )

    axis.grid(True, axis="x")

    save_figure(
        figure,
        "06_sensor_availability.png",
    )


# ==========================================================
# MEASUREMENT ERROR PLOT
# ==========================================================

def plot_measurement_errors(
    telemetry,
):

    figure, axes = plt.subplots(
        1,
        2,
        figsize=(13, 5),
        constrained_layout=True,
    )

    for axis, feature in zip(
        axes,
        (
            "coolant_temp_f",
            "adapter_voltage",
        ),
    ):

        error = (
            telemetry[feature]
            - telemetry[f"truth_{feature}"]
        ).dropna()

        axis.hist(
            error,
            bins=100,
            color="#a78bfa",
            alpha=0.85,
        )

        axis.axvline(
            0.0,
            color="white",
            linestyle="--",
        )

        axis.set_title(
            feature.replace("_", " ")
        )

        axis.set_xlabel(
            "Observed minus ground truth"
        )

        axis.set_ylabel("Samples")
        axis.grid(True)

    figure.suptitle(
        "DriveSense V1 | Measurement Error Analysis",
        fontsize=17,
        fontweight="bold",
    )

    save_figure(
        figure,
        "07_measurement_errors.png",
    )


# ==========================================================
# MAIN ANALYSIS PIPELINE
# ==========================================================

def main():

    started = time.perf_counter()

    print("=" * 65)
    print("DRIVESENSE V1 - STATISTICAL DATASET ANALYSIS")
    print("=" * 65)

    fingerprints = (
        verify_dataset_fingerprints()
    )

    telemetry, manifest = load_dataset()

    PLOT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    statistics = analyze_sensor_statistics(
        telemetry
    )

    session_stats, profile_summary = (
        analyze_sessions(
            telemetry,
            manifest,
        )
    )

    correlations, relationships = (
        analyze_physical_relationships(
            telemetry,
            session_stats,
        )
    )

    measurement_errors = (
        analyze_measurement_error(
            telemetry
        )
    )

    fault_summary = analyze_fault_distribution(
        manifest
    )

    print("\nGENERATING ANALYSIS FIGURES")

    plot_sensor_distributions(
        telemetry
    )

    plot_correlations(
        correlations
    )

    plot_driving_profiles(
        profile_summary
    )

    plot_fault_trajectories(
        telemetry,
        manifest,
    )

    plot_fault_outcomes(
        fault_summary
    )

    plot_sensor_availability(
        statistics
    )

    plot_measurement_errors(
        telemetry
    )

    elapsed = (
        time.perf_counter()
        - started
    )

    report = {
        "dataset_version": DATASET_VERSION,
        "validation_stage": "19.3.2",
        "statistical_validation": "passed",
        "source": "Synthetic",
        "sessions": len(manifest),
        "telemetry_rows": len(telemetry),
        "dataset_fingerprints": fingerprints,
        "sensor_statistics": statistics,
        "driving_profiles": profile_summary,
        "physical_relationships": relationships,
        "measurement_errors": measurement_errors,
        "fault_distribution": fault_summary,
        "analysis_time_seconds": elapsed,
        "limitations": [
            "Synthetic data only",
            "Simplified vehicle physics",
            "Correlation checks do not establish causality",
            "No real-world predictive validation",
            "Threshold crossings do not yet include persistence",
        ],
    }

    STATISTICAL_REPORT.write_text(
        json.dumps(
            report,
            indent=4,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    print("\n" + "=" * 65)
    print("STATISTICAL ANALYSIS SUMMARY")
    print("=" * 65)

    print(
        f"Sessions analyzed: {len(manifest):,}"
    )

    print(
        f"Rows analyzed:     {len(telemetry):,}"
    )

    print(
        f"Sensors analyzed:  {len(SENSOR_FEATURES)}"
    )

    print("Figures generated: 7")

    print(
        f"Analysis time:     {elapsed:.2f}s"
    )

    print(
        f"\nReport: {STATISTICAL_REPORT}"
    )

    print(
        f"Figures: {PLOT_DIR}"
    )

    print("\nDataset modifications: NONE")
    print("Production database writes: NONE")

    print("\n" + "=" * 65)
    print("ALL STATISTICAL DATASET TESTS PASSED")
    print("=" * 65)


if __name__ == "__main__":
    main()
