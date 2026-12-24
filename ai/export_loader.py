"""Load the reviewed embedded export for checkpoint-free CPU inference."""

import json
import re
from hashlib import sha256
from pathlib import Path

import torch
from torch import nn

from ai.config import PREDICTION_TARGETS


def load_export(configuration):
    root = Path(__file__).parent
    data = (root / "embedded/drivesense_model_data.h").read_bytes()
    report = json.loads(
        (root / "reports/native_inference_validation.json").read_bytes()
    )
    expected = report["artifact_fingerprints"]["drivesense_model_data.h"]
    if sha256(data).hexdigest() != expected:
        raise ValueError("Embedded model digest mismatch")
    header = data.decode("ascii")
    if (
        configuration["checkpoint_fingerprint"]
        != report["artifact_fingerprints"]["drivesense_best.pt"]
    ):
        raise ValueError("Embedded checkpoint mismatch")

    def array(name):
        match = re.search(r"\b" + name + r"\[(\d+)\] = \{([^}]+)\}", header)
        if not match:
            raise ValueError(f"Missing array {name}")
        values = [s.strip() for s in match[2].split(",") if s.strip()]
        if len(values) != int(match[1]):
            raise ValueError(f"Incorrect array length for {name}")
        if name.endswith("_NAMES"):
            return [json.loads(s) for s in values]
        return torch.tensor(
            [float(s.removesuffix("f")) for s in values], dtype=torch.float64
        )

    if array("TARGET_NAMES") != list(PREDICTION_TARGETS):
        raise ValueError("Unexpected target order")
    layers = []
    with torch.no_grad():
        for i in range(1, 5):
            bias = array(f"LAYER_{i}_BIASES")
            weights = array(f"LAYER_{i}_WEIGHTS").reshape(len(bias), -1)
            layer = nn.Linear(weights.shape[1], len(bias))
            layer.weight.copy_(weights)
            layer.bias.copy_(bias)
            layers.append(layer)
            if i < 4:
                layers.append(nn.ReLU())
    return nn.Sequential(*layers).eval(), {
        "feature_names": array("FEATURE_NAMES"),
        "means": array("NORMALIZATION_MEANS"),
        "scales": array("NORMALIZATION_SCALES"),
        "constant_feature_mask": array("CONSTANT_FEATURE_MASK").bool(),
    }
