
"""
DriveSense V1
Stage 19.5.1 - Predictive Neural Network Architecture

Compact multilayer perceptron for independent automotive
fault prediction using normalized temporal features.

The model returns raw logits during training.
Sigmoid scores are available for inference.
"""

import json
import time

import torch
from torch import nn

from ai.config import (
    MODEL_VERSION,
    DATASET_VERSION,
    RANDOM_SEED,
    HIDDEN_LAYER_SIZES,
    DROPOUT_RATE,
    PREDICTION_TARGETS,
    PREDICTION_HORIZON_SECONDS,
    OBSERVATION_WINDOW_SECONDS,
    REPORT_DIR,
)

from ai.temporal_features import (
    FEATURE_VERSION,
    FEATURE_COUNT,
    FEATURE_NAMES,
)

from ai.validate_dataset import require


ARCHITECTURE_VERSION = "1.0.0"

REPORT_PATH = (
    REPORT_DIR / "model_architecture_validation.json"
)

INPUT_SIZE = FEATURE_COUNT

OUTPUT_SIZE = len(PREDICTION_TARGETS)

EXPECTED_PARAMETER_COUNT = 9635


class DriveSensePredictor(nn.Module):
    """
    Compact multi-label neural network.

    Input:
        Normalized temporal features.
        Shape: (batch_size, 108)

    Output:
        Independent prediction logits.
        Shape: (batch_size, 3)
    """

    def __init__(self):

        super().__init__()

        self.input_size = INPUT_SIZE
        self.output_size = OUTPUT_SIZE

        self.hidden_sizes = tuple(
            HIDDEN_LAYER_SIZES
        )

        self.dropout_rate = DROPOUT_RATE

        if not self.hidden_sizes:
            raise ValueError(
                "At least one hidden layer is required"
            )

        if not 0 <= self.dropout_rate < 1:
            raise ValueError(
                "Invalid dropout rate"
            )

        layers = []

        previous_size = self.input_size

        for hidden_size in self.hidden_sizes:

            if hidden_size <= 0:
                raise ValueError(
                    "Hidden layer sizes must be positive"
                )

            layers.append(
                nn.Linear(
                    previous_size,
                    hidden_size,
                )
            )

            layers.append(nn.ReLU())

            layers.append(
                nn.Dropout(self.dropout_rate)
            )

            previous_size = hidden_size

        # No sigmoid here.
        # Training will use BCEWithLogitsLoss.
        layers.append(
            nn.Linear(
                previous_size,
                self.output_size,
            )
        )

        self.network = nn.Sequential(*layers)

        self.initialize_weights()

    def initialize_weights(self):
        """Initialize linear layer parameters."""

        linear_layers = [
            module
            for module in self.network
            if isinstance(module, nn.Linear)
        ]

        for layer in linear_layers[:-1]:

            nn.init.kaiming_uniform_(
                layer.weight,
                nonlinearity="relu",
            )

            nn.init.zeros_(layer.bias)

        output_layer = linear_layers[-1]

        nn.init.xavier_uniform_(
            output_layer.weight
        )

        nn.init.zeros_(output_layer.bias)

    def forward(self, features):
        """Return independent raw prediction logits."""

        if features.ndim != 2:
            raise ValueError(
                "Expected a two-dimensional feature matrix"
            )

        if features.shape[1] != self.input_size:
            raise ValueError(
                f"Expected {self.input_size} input features, "
                f"received {features.shape[1]}"
            )

        return self.network(features)

    @torch.inference_mode()
    def predict_scores(self, features):
        """
        Return independent sigmoid risk scores.

        Model must be in evaluation mode.
        Scores are not necessarily calibrated probabilities.
        """

        if self.training:
            raise RuntimeError(
                "Call model.eval() before inference"
            )

        logits = self.forward(features)

        return torch.sigmoid(logits)

    def count_parameters(self):
        """Return number of trainable parameters."""

        return sum(
            parameter.numel()
            for parameter in self.parameters()
            if parameter.requires_grad
        )

    def parameter_storage_bytes(self):
        """Calculate raw parameter tensor storage."""

        return sum(
            parameter.numel()
            * parameter.element_size()
            for parameter in self.parameters()
        )

    def get_architecture(self):
        """Return serializable architecture metadata."""

        linear_layers = []

        for module in self.network:

            if isinstance(module, nn.Linear):

                parameter_count = (
                    module.weight.numel()
                )

                if module.bias is not None:
                    parameter_count += (
                        module.bias.numel()
                    )

                linear_layers.append(
                    {
                        "input_size": module.in_features,
                        "output_size": module.out_features,
                        "parameters": parameter_count,
                    }
                )

        return {
            "architecture_version": ARCHITECTURE_VERSION,
            "model_version": MODEL_VERSION,
            "model_type": "multilayer_perceptron",
            "input_size": self.input_size,
            "hidden_sizes": list(self.hidden_sizes),
            "output_size": self.output_size,
            "hidden_activation": "relu",
            "dropout_rate": self.dropout_rate,
            "output_activation_training": "none",
            "output_activation_inference": "sigmoid",
            "linear_layers": linear_layers,
            "trainable_parameters": self.count_parameters(),
            "parameter_storage_bytes": (
                self.parameter_storage_bytes()
            ),
            "feature_names": list(FEATURE_NAMES),
            "prediction_targets": list(PREDICTION_TARGETS),
        }


def create_model(seed=RANDOM_SEED):
    """Create a reproducibly initialized CPU model."""

    # Preserve the caller's CPU random generator state.
    with torch.random.fork_rng(devices=[]):

        torch.random.default_generator.manual_seed(
            seed
        )

        model = DriveSensePredictor()

    return model


def run_architecture_tests(model):
    """Validate architecture without training on dataset."""

    model.eval()

    generator = torch.Generator()

    generator.manual_seed(RANDOM_SEED)

    features = torch.randn(
        32,
        INPUT_SIZE,
        generator=generator,
        dtype=torch.float32,
    )

    # Architecture dimensions.
    require(
        INPUT_SIZE == 108,
        "Expected 108 model inputs",
    )

    require(
        OUTPUT_SIZE == 3,
        "Expected three independent outputs",
    )

    require(
        tuple(model.hidden_sizes) == (64, 32, 16),
        "Expected hidden layer architecture",
    )

    require(
        model.count_parameters()
        == EXPECTED_PARAMETER_COUNT,
        "Expected 9,635 trainable parameters",
    )

    require(
        model.parameter_storage_bytes()
        == EXPECTED_PARAMETER_COUNT * 4,
        "Expected float32 parameter storage",
    )

    require(
        all(
            parameter.dtype == torch.float32
            for parameter in model.parameters()
        ),
        "All model parameters use float32",
    )

    require(
        all(
            torch.isfinite(parameter).all().item()
            for parameter in model.parameters()
        ),
        "All initialized parameters are finite",
    )

    # Forward propagation.
    with torch.no_grad():

        logits = model(features)

    require(
        logits.shape == (32, 3),
        "Batch forward output dimensions",
    )

    require(
        torch.isfinite(logits).all().item(),
        "Forward output logits are finite",
    )

    # Inference activation.
    scores = model.predict_scores(features)

    require(
        scores.shape == (32, 3),
        "Inference score dimensions",
    )

    require(
        torch.all(
            (scores >= 0) & (scores <= 1)
        ).item(),
        "Inference scores remain between zero and one",
    )

    require(
        torch.allclose(
            scores,
            torch.sigmoid(logits),
        ),
        "Inference sigmoid transformation verified",
    )

    require(
        not scores.requires_grad,
        "Inference does not track gradients",
    )

    # Single observation inference.
    single = model.predict_scores(
        features[:1]
    )

    require(
        single.shape == (1, 3),
        "Single observation inference supported",
    )

    require(
        torch.allclose(
            single,
            scores[:1],
            rtol=1e-5,
            atol=1e-6,
        ),
        "Single and batch inference agree",
    )

    # Deterministic evaluation.
    repeated = model.predict_scores(features)

    require(
        torch.equal(scores, repeated),
        "Evaluation mode inference is deterministic",
    )

    # Invalid input dimensions.
    try:

        model(
            torch.zeros(
                1,
                INPUT_SIZE - 1,
            )
        )

    except ValueError:

        rejected = True

    else:

        rejected = False

    require(
        rejected,
        "Incorrect feature count rejected",
    )

    try:

        model(
            torch.zeros(INPUT_SIZE)
        )

    except ValueError:

        rejected = True

    else:

        rejected = False

    require(
        rejected,
        "Invalid input rank rejected",
    )

    # Dropout behavior.
    dropout_layers = [
        module
        for module in model.modules()
        if isinstance(module, nn.Dropout)
    ]

    require(
        len(dropout_layers)
        == len(HIDDEN_LAYER_SIZES),
        "Expected dropout layer count",
    )

    require(
        all(
            not layer.training
            for layer in dropout_layers
        ),
        "Dropout disabled during evaluation",
    )

    model.train()

    require(
        all(
            layer.training
            for layer in dropout_layers
        ),
        "Dropout enabled during training",
    )

    try:

        model.predict_scores(features)

    except RuntimeError:

        rejected = True

    else:

        rejected = False

    require(
        rejected,
        "Inference requires evaluation mode",
    )

    model.eval()

    # Reproducible initialization.
    second_model = create_model()

    require(
        all(
            torch.equal(first, second)
            for first, second in zip(
                model.parameters(),
                second_model.parameters(),
            )
        ),
        "Model initialization is reproducible",
    )

    # Verify basic gradient propagation.
    model.train()

    model.zero_grad(set_to_none=True)

    training_logits = model(features)

    # Temporary mathematical objective.
    # This is not our actual training loss.
    dummy_loss = training_logits.square().mean()

    dummy_loss.backward()

    require(
        all(
            parameter.grad is not None
            for parameter in model.parameters()
        ),
        "Gradients reach every trainable parameter",
    )

    require(
        all(
            torch.isfinite(
                parameter.grad
            ).all().item()
            for parameter in model.parameters()
        ),
        "All parameter gradients are finite",
    )

    require(
        any(
            torch.count_nonzero(
                parameter.grad
            ).item() > 0
            for parameter in model.parameters()
        ),
        "Nonzero learning gradients available",
    )

    # No optimizer step is performed.
    require(
        all(
            torch.equal(first, second)
            for first, second in zip(
                model.parameters(),
                second_model.parameters(),
            )
        ),
        "Architecture tests did not update model weights",
    )

    model.zero_grad(set_to_none=True)

    model.eval()


def main():

    started = time.perf_counter()

    print("=" * 65)
    print("DRIVESENSE PREDICTIVE NEURAL NETWORK")
    print("=" * 65)

    model = create_model()

    print()
    print("MODEL STRUCTURE")
    print("-" * 65)

    print(model)

    print()
    print("ARCHITECTURE UNIT TESTS")
    print("-" * 65)

    run_architecture_tests(model)

    architecture = model.get_architecture()

    elapsed = time.perf_counter() - started

    report = {
        "validation_stage": "19.5.1",
        "architecture_validation": "passed",
        "dataset_version": DATASET_VERSION,
        "feature_version": FEATURE_VERSION,
        "model_version": MODEL_VERSION,
        "architecture_version": ARCHITECTURE_VERSION,
        "random_seed": RANDOM_SEED,
        "observation_seconds": OBSERVATION_WINDOW_SECONDS,
        "prediction_horizon_seconds": (
            PREDICTION_HORIZON_SECONDS
        ),
        "architecture": architecture,
        "validation_device": "cpu",
        "torch_version": str(torch.__version__),
        "model_training_started": False,
        "optimizer_steps": 0,
        "execution_time_seconds": round(elapsed, 3),
        "limitations": [
            "Model weights are randomly initialized",
            "Architecture validation only",
            "No predictive performance established",
            "Sigmoid scores are not calibrated probabilities",
            "Masked weighted training loss not implemented yet",
            "CUDA training validation not performed yet",
            "ESP32 deployment compatibility not established",
            "Real vehicle validation not performed",
        ],
    }

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_report = REPORT_PATH.with_suffix(
        ".tmp"
    )

    with temporary_report.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            report,
            file,
            indent=4,
            allow_nan=False,
        )

    temporary_report.replace(REPORT_PATH)

    print()
    print("=" * 65)
    print("MODEL ARCHITECTURE SUMMARY")
    print("=" * 65)

    layer_sizes = [
        INPUT_SIZE,
        *HIDDEN_LAYER_SIZES,
        OUTPUT_SIZE,
    ]

    print(
        "Architecture: "
        + " -> ".join(
            str(size)
            for size in layer_sizes
        )
    )

    print(f"Model version: {MODEL_VERSION}")
    print(f"Architecture version: {ARCHITECTURE_VERSION}")
    print(f"Hidden activation: ReLU")
    print(f"Dropout rate: {DROPOUT_RATE:.2f}")

    print()
    print("LINEAR LAYER PARAMETERS")

    for index, layer in enumerate(
        architecture["linear_layers"],
        start=1,
    ):

        print(
            f"Layer {index}: "
            f"{layer['input_size']} -> "
            f"{layer['output_size']} | "
            f"{layer['parameters']:,} parameters"
        )

    print()
    print(
        f"Trainable parameters: "
        f"{model.count_parameters():,}"
    )

    print(
        f"Parameter storage: "
        f"{model.parameter_storage_bytes():,} bytes"
    )

    print(
        f"Parameter storage: "
        f"{model.parameter_storage_bytes() / 1024:.2f} KiB"
    )

    print()
    print("PREDICTION OUTPUTS")

    for index, target in enumerate(
        PREDICTION_TARGETS
    ):

        print(f"  Output {index}: {target}")

    print()
    print(
        f"Observation window: "
        f"{OBSERVATION_WINDOW_SECONDS} seconds"
    )

    print(
        f"Prediction horizon: "
        f"{PREDICTION_HORIZON_SECONDS} seconds"
    )

    print(f"Execution time: {elapsed:.2f}s")
    print(f"Architecture report: {REPORT_PATH}")

    print()
    print("Model initialization: COMPLETE")
    print("CPU forward validation: PASSED")
    print("CPU gradient validation: PASSED")
    print("Optimizer steps: 0")
    print("Model training: NOT STARTED")
    print("Predictive accuracy: NOT EVALUATED")
    print("ESP32 deployment: NOT PERFORMED")
    print("Original dataset modifications: NONE")
    print("Production database writes: NONE")

    print()
    print("=" * 65)
    print("ALL MODEL ARCHITECTURE TESTS PASSED")
    print("=" * 65)


if __name__ == "__main__":
    main()
