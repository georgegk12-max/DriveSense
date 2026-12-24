# DriveSense

DriveSense is an automotive telemetry workbench built around two ESP32 projects, a Python simulator and a local FastAPI dashboard. It connects embedded systems work with a concrete prediction problem. Given the last 30 seconds of sensor readings, can a warning identify overheating or abnormal voltage within the next minute?

**Scope** · The desktop demo runs without hardware. Prediction results come from synthetic data. The ESP32 runs rule-based diagnostics. The C++ neural network has been evaluated separately on Windows x64.

## Try a predictive warning

![Synthetic drive showing an overheating warning before the diagnostic threshold](docs/demo.png)

After `uv sync --locked`, run `uv run python -m ai.live_demo` and open [the prediction simulator](http://127.0.0.1:8001/). Choose **Start drive**, select **10?**, then **Inject overheating**. Watch the score, projected temperature and persistence counter. Select **Sensor failure** and wait until coverage falls below 80% to see prediction suspension. Reset clears the in-memory drive.

This is a separate synthetic experiment. It runs CPU inference using a verified local checkpoint when present, otherwise the published [embedded weights](ai/embedded/drivesense_model_data.h). The [loader](ai/export_loader.py) checks the export digest and target order. A corrupt local checkpoint fails verification. Scores express model output on a 0?1 scale and have no calibrated probability interpretation.

## Run the desktop demo

![Vehicle overview with synthetic telemetry](docs/overview.png)

Use Python 3.12 and [uv](https://docs.astral.sh/uv/) from the repository root. The lockfile selects the PyTorch CUDA 12.8 wheel index. Check platform compatibility and allow space for a large download.

```sh
uv sync --locked
uv run python server.py
```

In a second terminal at the same location, run `uv run python simulator.py`. Open [the live dashboard](http://127.0.0.1:8000/), start a trip, let readings accumulate, then end the trip and inspect its statistics. The trip API also supports CSV export. Stop each process with Ctrl+C. SQLite retains the local data in `drivesense.db`.

| View | Data source |
| --- | --- |
| [Live](http://127.0.0.1:8000/) | Simulator readings, diagnostic events and trips |
| [History](http://127.0.0.1:8000/historical) | Imported SD sessions and events |
| [Predictions](http://127.0.0.1:8000/prediction) | Frozen evaluation and optional local replay results |
| [API explorer](http://127.0.0.1:8000/docs) | Interactive FastAPI routes |

A fresh checkout starts with empty history. After importing recordings, run `uv run python -m ai.replay_history` and refresh Predictions. Replay-specific endpoints return HTTP 503 until the report exists. Keep the server on loopback. In the simulator terminal use 1 for overheating, 2 for low voltage, 3 for high voltage and 0 for normal operation. On non-Windows terminals press Enter after the command.

## Architecture

```mermaid
flowchart LR
    E[ESP32 ELM327 emulator] -->|BLE| F[ESP32 logger]
    S[Internal simulation] --> F
    F --> D[OLED and diagnostic alerts]
    F -->|microSD CSV| I[Python importer]
    I --> H[(Historical tables)]
    P[Python simulator] --> L[(Live SQLite tables)]
    H --> A[FastAPI]
    L --> A
    H --> R[Offline replay]
    T[Synthetic training and evaluation] --> M[Frozen model and reports]
    M --> R
    M --> A
    R -->|Local report| A
    A --> B[Browser dashboards]
```

- **Device** · [Firmware](DriveSense_Firmware/src/main.cpp) selects simulated or BLE telemetry. The OBD manager handles connection state and PID support. The decoder converts responses to readings. Diagnostics queue transitions for storage. The logger removes an event after a successful write, allowing retries after an SD failure.
- **Transfer** · Copy the logger's telemetry and event CSV files into `sd_imports/`. [The parser](sd_importer.py) checks filenames, values and associations. Run `uv run python import_recordings.py --directory sd_imports` to preview, then repeat with `--commit` to persist validated recordings. This is a manual SD transfer.
- **Host** · [server.py](server.py) serves HTML and JSON. [database.py](database.py) and [trip_manager.py](trip_manager.py) support live readings and trip statistics. [historical_api.py](historical_api.py) exposes imported data separately under `/api/historical`.
- **Prediction** · [Feature extraction](ai/temporal_features.py) uses 30-second windows at a five-second stride. The network has 108 inputs, hidden layers of 64, 32 and 16 units, and three outputs. [The prediction API](ai/prediction_api.py) reads reports under `/api/prediction` and checks the frozen configuration fingerprint. It does not train a model when a dashboard opens.

## How well did the warnings work?

The [saved evaluation](ai/reports/independent_test_evaluation.json) covers **300 held-out synthetic sessions**, 38,781 windows and 99 eligible fault events. The [configuration](ai/reports/frozen_prediction_configuration.json) was frozen before the test. Counts below sum the three targets. Recall is detected events divided by eligible events.

| Method | Detected | Recall | False warning episodes | Post-event episodes |
| --- | ---: | ---: | ---: | ---: |
| Linear projection | 88/99 | 88.89% | 112 | 12 |
| Neural network | 86/99 | 86.87% | 108 | 2 |
| Hybrid AND | 90/99 | 90.91% | 58 | 2 |

The hybrid detected two more events than linear projection while producing 54 fewer false warning episodes. The neural network alone missed 13 events. Its warning precision was 67.44% for overheating, 40.85% for low voltage and 36.59% for high voltage. Voltage alerts remain a significant source of false warnings.

The evaluator scores episodes at activation and excludes events without positive windows from recall. Overlapping windows are correlated. The test set has already been used for evaluation. These figures establish no real-vehicle reliability or safety certification.

### Window-level classification

I used the frozen per-target thresholds on saved neural network outputs and excluded each target's masked labels. The hybrid lead intervals below come from the separate event evaluation. They estimate time from warning activation to fault onset using label bounds.

| Target | Accuracy | Precision | Recall | F1 | False-positive windows | Hybrid median lead |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Overheating | 99.40% | 70.32% | 72.87% | 71.57% | 119 | 31?35 s |
| Low voltage | 99.09% | 53.73% | 57.42% | 55.51% | 180 | 26?30 s |
| High voltage | 99.06% | 55.31% | 51.70% | 53.44% | 160 | 26?30 s |

Negative windows dominate this dataset. For example, the high-voltage classifier missed 185 of 383 positive windows despite exceeding 99% accuracy. The [counts](ai/window_counts.json) preserve the denominators. Run `uv run python -m ai.benchmark` to recompute these metrics. With the original local predictions and split manifest present, the script additionally verifies hashes, session membership and counts. A clean checkout uses aggregate counts only.

### Leakage controls and signal quality

The synthetic manifest assigns 1,400 sessions to training, 300 to validation and 300 to testing. Windows from one drive stay together. Normalization and class weights use training data. Validation selects thresholds and persistence. The temporal feature audit checks window provenance and alignment. For future tuning, reserve a new test partition.

The streaming predictor accepts increasing integer seconds, fills gaps with missing samples and clears state after a full window gap. Each of 12 channels needs 80% coverage. Warnings require both a thresholded neural score and a projected crossing, with three consecutive positives for overheating and one for voltage. An existing fault suppresses a new predictive warning.

A separate experimental check compares the latest coolant and adapter voltage to the median of at least 20 earlier samples. It flags changes beyond six scaled median absolute deviations with floors of 10 ?F and 1 V. These heuristic flags do not affect model scores. No anomaly-detection accuracy has been established.

### Embedded inference

[Native validation](ai/reports/native_inference_validation.json) records 9,635 parameters and 40,403 bytes of numeric payload. Across 1,024 validation samples, the maximum absolute logit difference was 3.82 × 10⁻⁶ or less. This desktop comparison covers inference on prepared features. On-device feature extraction, hybrid logic, latency and memory use require separate verification.

Event and native results come from saved runs. During repository preparation, SHA-256 checks matched the local checkpoint, test predictions and frozen configuration to the evaluation. Training and native validation were not repeated. The [AI source](ai/) includes generation, session splitting, normalization, training, evaluation, export and replay tools. Checkpoints, datasets, test vectors and private replay outputs stay local. Use a separate working copy for experiments because scripts can overwrite reports.

## ESP32 bench setup

Both PlatformIO projects target Arduino `esp32dev` at 115200 baud. The [logger configuration](DriveSense_Firmware/include/config.h) specifies a 128 × 64 SSD1306 OLED at 0x3C (SDA 21, SCL 22) and SPI microSD (SCK 18, MISO 19, MOSI 23, CS 13).

```sh
pio run -d DriveSense_Firmware -e esp32dev
pio run -d OBD_Emulator -e esp32dev
```

For a two-board bench, flash each project to its own board using the corresponding command with `-t upload --upload-port PORT`. Replace PORT with the device port. Start the emulator and send `c` to the logger over serial to initiate the BLE connection.

## Verification

The development environment used Windows x64, Python 3.12, uv, PyTorch, NumPy, pandas, FastAPI, SQLite, browser JavaScript, PlatformIO and Arduino C++. The repository includes the Python dependency lock and ESP32 platform pins.

| Check | Result |
| --- | --- |
| pytest in an isolated checkout | 98 passed |
| Import conflicts, transaction rollback, integrity and foreign keys | Passed in a disposable copy |
| Feature provenance, training-only normalization and masked loss | Passed against local synthetic artifacts |
| CPU export compared with checkpoint | Identical scores across 1,024 sampled validation vectors |
| Chromium | Checked navigation, sensor search, trip start/end, CSV export, history, prediction refresh, simulation controls and a warning |
| ESP32 logger build | 48,224 bytes static RAM and 761,151 bytes flash |
| ESP32 emulator build | 37,308 bytes static RAM and 617,733 bytes flash |

PlatformIO numbers are build estimates. Peak runtime RAM, BLE throughput and on-device latency remain unmeasured. Both Unity targets were compiled only. Windows Application Control prevented executing the newly compiled desktop C++ harness. Its linked validation report describes an earlier run.

```sh
uv lock --check
uv run python -m pytest -q
uv run python -m ai.generate_dataset --smoke-test
uv run python -m ai.predictor
uv run python -m ai.benchmark
uv run --with playwright python -m playwright install chromium --only-shell
uv run --with playwright python tools/check_dashboard.py
```

The browser check needs Git and exercises the indexed files in a temporary copy. The smoke generator writes a small synthetic dataset locally. For local recording checks, `uv run python verify_import_safety.py` requires an existing database and SD imports. For full feature audits, `uv run python -m ai.validate_features` requires the original generated dataset and upstream reports.

```sh
cd DriveSense_Firmware
pio test -e decoder_test -e diagnostics_test --without-uploading --without-testing
```

Omitting the two skip flags runs the suites on a dedicated test board and overwrites its installed firmware. On the two-board bench, test connection, PID support, disconnect recovery, OLED state, telemetry recording and event logging. Use emulator commands `1` for overheating, `2` for low voltage, `m` for malformed replies, `t` for timeouts and `0` to clear faults. Check imported timestamps and transitions against the serial output. These steps require physical verification.

## API guide

| Method | Route on port 8000 | Purpose |
| --- | --- | --- |
| GET | `/api/status`, `/api/database/status` | Connection and storage health |
| GET | `/api/telemetry/latest/detailed`, `/api/telemetry/history` | Sensor data, quality and history |
| GET | `/api/diagnostics/events`, `/api/diagnostics/summary` | Fault events and totals |
| POST | `/api/trips/start`, `/api/trips/end` | Open or close a trip |
| GET | `/api/trips/{trip_id}/export` | Download CSV |
| GET | `/api/historical/sessions/{session_id}/telemetry` | Inspect imported samples |
| GET | `/api/prediction/status`, `/api/prediction/evaluation` | Model availability and evaluation |
| GET | `/api/prediction/historical/sessions` | Read the optional replay snapshot |

The separate simulator on port 8001 exposes `GET /api/live/status` and POST controls under `/api/live/` for start, pause, reset, mode and speed. Both services are intended for a trusted local machine. The dashboard decodes supported readiness monitors from valid Mode 01 PID 01 responses using [SAE J1979 Table B2](https://www.autonerdz.com/yabbfiles/Attachments/1979v3.pdf#page=116). The simulator leaves unavailable readiness values empty.

## Repository boundaries

The repository retains source, lockfile, exported C++ inference headers and three synthetic evaluation/configuration files. The [ignore rules](.gitignore) exclude local databases, recordings, model runs, environments, credentials and build products. Review staged files before sharing any new data. Keep the frozen JSON byte-for-byte intact because the API verifies its digest.
