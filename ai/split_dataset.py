
"""
DriveSense V1
Stage 19.3.4 - Dataset Partitioning

Session-level stratified partitioning.
Prevents overlapping windows from leaking
between training, validation and testing.
"""

import json
import time

import pandas as pd

from sklearn.model_selection import train_test_split

from ai.config import (
    MANIFEST_PATH,
    DATASET_DIR,
    REPORT_DIR,
    DATASET_VERSION,
    RANDOM_SEED,
    TOTAL_SESSIONS,
    TRAIN_RATIO,
    VALIDATION_RATIO,
    TEST_RATIO,
    PREDICTION_TARGETS,
)

from ai.validate_dataset import (
    require,
    calculate_sha256,
)

from ai.analyze_dataset import (
    verify_dataset_fingerprints,
)

from ai.generate_labels import (
    LABEL_PATH,
    LABEL_COLUMNS,
)


SPLIT_PATH = DATASET_DIR / "session_splits.csv"

LABEL_REPORT_PATH = (
    REPORT_DIR / "prediction_label_validation.json"
)

REPORT_PATH = (
    REPORT_DIR / "dataset_split_validation.json"
)


def verify_inputs():

    fingerprints = verify_dataset_fingerprints()

    require(
        LABEL_REPORT_PATH.is_file(),
        "Prediction label report exists",
    )

    report = json.loads(
        LABEL_REPORT_PATH.read_text(
            encoding="utf-8"
        )
    )

    require(
        report["label_validation"] == "passed",
        "Prediction label validation passed",
    )

    require(
        report["dataset_version"] == DATASET_VERSION,
        "Dataset version matches",
    )

    require(
        report["dataset_fingerprints"] == fingerprints,
        "Label dataset fingerprints match",
    )

    require(
        calculate_sha256(LABEL_PATH)
        == report["labels_file"]["sha256"],
        "Prediction label fingerprint unchanged",
    )

    return fingerprints, report


def load_inputs():

    manifest = pd.read_csv(
        MANIFEST_PATH,
        dtype={"session_id": "string"},
    )

    labels = pd.read_csv(
        LABEL_PATH,
        dtype={"session_id": "string"},
    )

    require(
        len(manifest) == TOTAL_SESSIONS,
        "Expected session count",
    )

    require(
        manifest["session_id"].is_unique,
        "Unique session identifiers",
    )

    require(
        tuple(labels.columns) == LABEL_COLUMNS,
        "Prediction label schema matches",
    )

    require(
        set(labels["session_id"]).issubset(
            set(manifest["session_id"])
        ),
        "All labels reference known sessions",
    )

    return manifest, labels


def build_stratification(manifest, labels):

    # Identify whether each session contains
    # usable positive prediction examples.

    positive_flags = (
        labels.groupby("session_id")[
            list(PREDICTION_TARGETS)
        ]
        .max()
        .eq(1)
    )

    positive_flags = positive_flags.reindex(
        manifest["session_id"],
        fill_value=False,
    )

    positive_signature = (
        positive_flags.astype(int)
        .astype(str)
        .agg("".join, axis=1)
        .to_numpy()
    )

    # Balance fault types and usable outcomes.

    strata = (
        manifest["fault_type"].astype(str)
        + "|"
        + positive_signature
    )

    # Include driving profile when sufficient
    # samples exist for reliable stratification.

    detailed = (
        strata
        + "|"
        + manifest["driving_profile"].astype(str)
    )

    if detailed.value_counts().min() >= 10:

        return detailed, "fault_outcome_profile"

    if strata.value_counts().min() >= 10:

        return strata, "fault_outcome"

    return (
        manifest["fault_type"].astype(str),
        "fault_type",
    )


def create_partitions(manifest, labels):

    strata, strategy = build_stratification(
        manifest,
        labels,
    )

    indices = manifest.index.to_numpy()

    train_indices, remaining_indices = (
        train_test_split(
            indices,
            train_size=TRAIN_RATIO,
            random_state=RANDOM_SEED,
            shuffle=True,
            stratify=strata,
        )
    )

    validation_fraction = (
        VALIDATION_RATIO
        / (VALIDATION_RATIO + TEST_RATIO)
    )

    validation_indices, test_indices = (
        train_test_split(
            remaining_indices,
            train_size=validation_fraction,
            random_state=RANDOM_SEED,
            shuffle=True,
            stratify=strata.loc[
                remaining_indices
            ],
        )
    )

    assignments = manifest[
        [
            "session_id",
            "fault_type",
            "driving_profile",
        ]
    ].copy()

    assignments["split"] = ""

    assignments.loc[
        train_indices, "split"
    ] = "train"

    assignments.loc[
        validation_indices, "split"
    ] = "validation"

    assignments.loc[
        test_indices, "split"
    ] = "test"

    return assignments, strategy


def validate_partitions(
    assignments,
    manifest,
    labels,
):

    print("\nPARTITION VALIDATION")

    groups = {}

    expected_counts = {
        "train": round(
            TOTAL_SESSIONS * TRAIN_RATIO
        ),
        "validation": round(
            TOTAL_SESSIONS * VALIDATION_RATIO
        ),
        "test": round(
            TOTAL_SESSIONS * TEST_RATIO
        ),
    }

    for split, expected in expected_counts.items():

        ids = set(
            assignments.loc[
                assignments["split"] == split,
                "session_id",
            ]
        )

        groups[split] = ids

        require(
            len(ids) == expected,
            f"{split}: expected session count",
        )

    require(
        groups["train"].isdisjoint(
            groups["validation"]
        ),
        "Training and validation do not overlap",
    )

    require(
        groups["train"].isdisjoint(
            groups["test"]
        ),
        "Training and testing do not overlap",
    )

    require(
        groups["validation"].isdisjoint(
            groups["test"]
        ),
        "Validation and testing do not overlap",
    )

    require(
        set.union(*groups.values())
        == set(manifest["session_id"]),
        "Every session assigned exactly once",
    )

    require(
        assignments["session_id"].is_unique,
        "No duplicate session assignments",
    )

    joined = labels.merge(
        assignments[["session_id", "split"]],
        on="session_id",
        how="left",
        validate="many_to_one",
    )

    require(
        len(joined) == len(labels),
        "All prediction windows preserved",
    )

    require(
        joined["split"].notna().all(),
        "Every prediction window assigned",
    )

    return joined


def summarize_partitions(
    assignments,
    joined,
):

    summary = {}

    for split in (
        "train",
        "validation",
        "test",
    ):

        sessions = assignments[
            assignments["split"] == split
        ]

        windows = joined[
            joined["split"] == split
        ]

        print("\n" + "=" * 55)
        print(split.upper())
        print("=" * 55)

        print(f"Sessions: {len(sessions):,}")
        print(f"Windows:  {len(windows):,}")

        fault_counts = (
            sessions["fault_type"]
            .value_counts()
        )

        profile_counts = (
            sessions["driving_profile"]
            .value_counts()
        )

        print("\nFault distribution")
        print(fault_counts.to_string())

        print("\nDriving profile distribution")
        print(profile_counts.to_string())

        target_summary = {}

        for target in PREDICTION_TARGETS:

            positive = int(
                windows[target].eq(1).sum()
            )

            negative = int(
                windows[target].eq(0).sum()
            )

            excluded = int(
                windows[target].eq(-1).sum()
            )

            require(
                positive + negative + excluded
                == len(windows),
                f"{target}: label accounting",
            )

            require(
                positive > 0 and negative > 0,
                f"{target}: both classes available",
            )

            positive_sessions = int(
                windows.loc[
                    windows[target] == 1,
                    "session_id",
                ].nunique()
            )

            prevalence = (
                positive / (positive + negative)
            )

            target_summary[target] = {
                "positive_windows": positive,
                "negative_windows": negative,
                "excluded_windows": excluded,
                "positive_sessions": positive_sessions,
                "positive_rate_pct": prevalence * 100,
            }

            if split == "train":

                target_summary[target][
                    "suggested_positive_weight"
                ] = negative / positive

            print(
                f"\n{target}"
                f"\n  Positive: {positive:,}"
                f"\n  Negative: {negative:,}"
                f"\n  Excluded: {excluded:,}"
                f"\n  Positive rate: "
                f"{prevalence * 100:.2f}%"
                f"\n  Positive sessions: "
                f"{positive_sessions:,}"
            )

        summary[split] = {
            "sessions": len(sessions),
            "windows": len(windows),
            "fault_distribution": {
                str(key): int(value)
                for key, value
                in fault_counts.items()
            },
            "profile_distribution": {
                str(key): int(value)
                for key, value
                in profile_counts.items()
            },
            "targets": target_summary,
        }

    return summary


def main():

    started = time.perf_counter()

    print("=" * 65)
    print("DRIVESENSE V1 - DATASET PARTITIONING")
    print("=" * 65)

    fingerprints, label_report = verify_inputs()

    manifest, labels = load_inputs()

    assignments, strategy = create_partitions(
        manifest,
        labels,
    )

    print(f"\nStratification strategy: {strategy}")

    repeated, repeated_strategy = create_partitions(
        manifest,
        labels,
    )

    require(
        assignments.equals(repeated)
        and strategy == repeated_strategy,
        "Partitioning is reproducible",
    )

    joined = validate_partitions(
        assignments,
        manifest,
        labels,
    )

    summary = summarize_partitions(
        assignments,
        joined,
    )

    require(
        sum(
            item["windows"]
            for item in summary.values()
        ) == len(labels),
        "Global window accounting matches",
    )

    DATASET_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_path = SPLIT_PATH.with_suffix(
        ".csv.tmp"
    )

    assignments.to_csv(
        temporary_path,
        index=False,
    )

    temporary_path.replace(SPLIT_PATH)

    elapsed = time.perf_counter() - started

    report = {
        "dataset_version": DATASET_VERSION,
        "validation_stage": "19.3.4",
        "partition_validation": "passed",
        "random_seed": RANDOM_SEED,
        "stratification_strategy": strategy,
        "dataset_fingerprints": fingerprints,
        "label_fingerprint": (
            label_report["labels_file"]["sha256"]
        ),
        "partitions": summary,
        "split_file": {
            "filename": SPLIT_PATH.name,
            "sha256": calculate_sha256(SPLIT_PATH),
        },
        "partition_time_seconds": elapsed,
        "limitations": [
            "Synthetic sessions only",
            "No independent real-world test dataset",
            "Overlapping windows within each split",
            "Suggested class weights are provisional",
        ],
    }

    REPORT_PATH.write_text(
        json.dumps(
            report,
            indent=4,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    print("\n" + "=" * 65)
    print("DATASET PARTITION SUMMARY")
    print("=" * 65)

    for split, item in summary.items():

        print(
            f"{split:12s} | "
            f"{item['sessions']:,} sessions | "
            f"{item['windows']:,} windows"
        )

    print(f"\nTotal sessions: {len(manifest):,}")
    print(f"Total windows:  {len(labels):,}")
    print(f"Execution time: {elapsed:.2f}s")

    print(f"\nSplit file: {SPLIT_PATH}")
    print(f"Report: {REPORT_PATH}")

    print("\nCross-partition session overlap: NONE")
    print("Original dataset modifications: NONE")
    print("Production database writes: NONE")

    print("\n" + "=" * 65)
    print("ALL DATASET PARTITION TESTS PASSED")
    print("=" * 65)


if __name__ == "__main__":
    main()
