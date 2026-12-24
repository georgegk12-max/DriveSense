"""Audit synthetic test windows without fitting or choosing thresholds."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from ai.config import PREDICTION_TARGETS

ROOT = Path(__file__).parent


def metrics(scores, labels, threshold):
    valid = labels != -1
    truth = labels[valid] == 1
    predicted = scores[valid] >= threshold
    tp = int((predicted & truth).sum())
    fp = int((predicted & ~truth).sum())
    fn = int((~predicted & truth).sum())
    tn = int((~predicted & ~truth).sum())

    return summarize(tp, fp, fn, tn, int((~valid).sum()))


def summarize(tp, fp, fn, tn, excluded):
    def ratio(a, b):
        return round(a / b, 6) if b else None

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "excluded": excluded,
        "accuracy": ratio(tp + tn, tp + fp + fn + tn),
        "precision": ratio(tp, tp + fp),
        "recall": ratio(tp, tp + fn),
        "f1": ratio(2 * tp, 2 * tp + fp + fn),
    }


def main():
    reports = ROOT / "reports"
    config = reports / "frozen_prediction_configuration.json"
    evaluation = json.loads((reports / "independent_test_evaluation.json").read_bytes())
    predictions = reports / "test_predictions.npz"
    summary = json.loads((ROOT / "window_counts.json").read_bytes())
    if summary["source_sha256"] != evaluation["test_predictions_fingerprint"]:
        raise ValueError("Counts and evaluation belong to different runs")
    if not predictions.exists():
        print(
            "Recomputing metrics from saved synthetic counts. No inference performed."
        )
        for name in PREDICTION_TARGETS:
            counts = summary["targets"][name]
            if sum(counts.values()) != evaluation["test_windows"]:
                raise ValueError(f"Window count mismatch for {name}")
            print(name, summarize(**counts))
        return
    for path, key in [(config, "configuration"), (predictions, "test_predictions")]:
        if (
            hashlib.sha256(path.read_bytes()).hexdigest()
            != evaluation[key + "_fingerprint"]
        ):
            raise ValueError(f"Fingerprint mismatch for {path.name}")
    targets = json.loads(config.read_bytes())["targets"]
    with (ROOT / "datasets/session_splits.csv").open(encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    splits = {row["session_id"]: row["split"] for row in rows}
    if len(rows) != len(splits):
        raise ValueError("Duplicate session in split manifest")
    with np.load(predictions, allow_pickle=False) as data:
        sessions = set(data["session_ids"])
        if sessions != {s for s in splits if splits[s] == "test"}:
            raise ValueError("Test session membership mismatch")
        scores, labels = data["scores"], data["targets"]
        if not np.isfinite(scores).all() or not np.isin(labels, [-1, 0, 1]).all():
            raise ValueError("Invalid scores or labels")
        for i, name in enumerate(PREDICTION_TARGETS):
            result = metrics(scores[:, i], labels[:, i], targets[name]["ai_threshold"])
            if any(result[k] != v for k, v in summary["targets"][name].items()):
                raise ValueError(f"Stored counts differ from predictions for {name}")
            hybrid = evaluation["test_results"][name]["hybrid_and"]
            print(
                name,
                result,
                "hybrid median lead bounds (s)",
                hybrid["median_lead_lower_seconds"],
                hybrid["median_lead_upper_seconds"],
            )


if __name__ == "__main__":
    main()
