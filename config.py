"""Central configuration for VYOMA.

Every constant that appears in more than one component lives here so that no
agent can drift from another. Numbers in this file come from the mission
requirements (SH-DST-01) and are *inputs* to the system. Nothing in this file
is a measured result: all measured numbers live in docs/metrics.json, written
only by an actual evaluation run.
"""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent

# --------------------------------------------------------------------------
# Dataset layout (NASA SMAP/MSL Telemanom)
# --------------------------------------------------------------------------
DATA_DIR = Path(os.getenv("VYOMA_DATA_DIR", REPO_ROOT / "data"))
TRAIN_DIR = DATA_DIR / "train"
TEST_DIR = DATA_DIR / "test"
LABELED_ANOMALIES_CSV = Path(
    os.getenv("VYOMA_LABELS_CSV", REPO_ROOT / "labeled_anomalies.csv")
)

# Each telemanom .npy is (n_timesteps, 1 + n_command_columns): column 0 is the
# telemetry value, the rest are one-hot encoded commands issued at that timestep.
# The command width differs by spacecraft - SMAP modules produce 24 columns,
# MSL produces 54 - so a channel is validated against its own spacecraft, not
# against a single global width.
TELEMANOM_VALUE_COLUMN = 0
TELEMANOM_COLUMNS_BY_SPACECRAFT = {"SMAP": 25, "MSL": 55}
TELEMANOM_VALID_COLUMN_COUNTS = frozenset(TELEMANOM_COLUMNS_BY_SPACECRAFT.values())

# --------------------------------------------------------------------------
# ARGUS (detect)
# --------------------------------------------------------------------------
WINDOW_LENGTH = 50
ENCODER_HIDDEN_UNITS = (128, 64)
THRESHOLD_PERCENTILE = 99.0
VALIDATION_SPLIT = 0.2

# A reconstruction-error detector needs a training series with real variation in
# it. A flat channel gets reconstructed exactly, the percentile threshold falls
# to zero, and every test window then counts as an anomaly - recall 1.0 from a
# detector that has learned nothing. Channel selection and training both refuse
# a channel below these limits, so the two can never disagree.
MIN_TRAIN_STD = 1e-3
MIN_TRAIN_UNIQUE_VALUES = 10

# --------------------------------------------------------------------------
# ARGUS forecaster and dynamic thresholding
#
# The autoencoder baseline scored macro F1 0.224 because a fixed percentile
# threshold learned on validation data does not transfer (test error ran 2.3x to
# 9.5x the validation error it was derived from), and because reconstruction
# error cannot see a stuck signal. Prediction error plus a threshold computed
# from the error stream itself addresses both. Widths follow the telemanom
# paper, which published these values against this dataset.
# --------------------------------------------------------------------------
FORECASTER_HIDDEN_UNITS = 80
FORECASTER_LAYERS = 2
FORECASTER_DROPOUT = 0.3

# Detection constants below are the published telemanom values, kept at their
# published settings so that any deviation in results is attributable to our
# model rather than to quietly retuned thresholds. Source: Hundman et al. 2018,
# "Detecting Spacecraft Anomalies Using LSTMs and Nonparametric Dynamic
# Thresholding" (arXiv:1802.04431) and the reference implementation's config.
#
# The threshold is recomputed for each new batch of samples from a trailing
# window of errors, which is what makes it dynamic: the error level of a long
# telemetry series drifts, and one global cut cannot follow it.
DETECTOR_BATCH_SIZE = 70
DETECTOR_WINDOW_SIZE = 30
ERROR_SMOOTHING_PERC = 0.05

# Each flagged sample is widened by this many samples on both sides. An operator
# needs the region around an event, not the single instant that crossed a line,
# and widening also joins a broken run of flags into one reportable sequence.
ERROR_BUFFER = 100

# Candidate thresholds are mu + z * sigma of the smoothed error for z stepping
# from THRESHOLD_Z_START to THRESHOLD_SD_LIMIT. A candidate is rejected outright
# if it carves out more than THRESHOLD_MAX_SEQUENCES separate sequences or flags
# more than half the window, both of which describe a threshold that has stopped
# discriminating.
THRESHOLD_Z_START = 2.5
THRESHOLD_Z_STEP = 0.5
THRESHOLD_SD_LIMIT = 12.0
THRESHOLD_MAX_SEQUENCES = 5

# An error can clear the statistical threshold and still be physically trivial
# if the channel barely moves. Errors below this fraction of the channel's
# 5th-to-95th-percentile range are not reported.
MIN_ERROR_MAGNITUDE = 0.05

# A flagged sequence survives pruning only if its peak error is at least this
# much above the next sequence down, and above the largest unflagged error.
SEQUENCE_PRUNE_MIN_DECREASE = 0.13

# Temporal attention stays off until the plain autoencoder baseline is proven.
USE_TEMPORAL_ATTENTION = False

ARGUS_MODEL_DIR = REPO_ROOT / "argus" / "trained_models"

# The forecaster is the detector VYOMA ships. The autoencoder weights stay in
# ARGUS_MODEL_DIR so the baseline result remains reproducible instead of being
# a claim in a document about a model that no longer exists.
ARGUS_FORECASTER_DIR = ARGUS_MODEL_DIR / "forecaster"
METRICS_JSON = REPO_ROOT / "docs" / "metrics.json"
BASELINE_METRICS_JSON = REPO_ROOT / "docs" / "metrics_autoencoder_baseline.json"

# How many channels to train in the first pass. The specific channel IDs are
# chosen from labeled_anomalies.csv by a real selection step, never hardcoded
# before the dataset has been verified.
STARTER_CHANNEL_COUNT = 4

# --------------------------------------------------------------------------
# Live telemetry contract
# --------------------------------------------------------------------------
TELEMETRY_CHANNELS = (
    "battery_voltage",
    "battery_temp",
    "attitude_error",
    "comms_snr",
    "solar_current",
    "reaction_wheel_rpm",
)

SUBSYSTEMS = ("EPS", "TCS", "ADCS", "COMM", "OBC", "PAY")

ANOMALY_TYPES = (
    "BATT_THERMAL",
    "ADCS_DRIFT",
    "COMMS_DEGRADE",
    "SOLAR_DEGRADE",
    "WHEEL_SATURATION",
)
SEVERITIES = ("LOW", "MEDIUM", "HIGH")

# Detection is only accepted by the gate test above this confidence.
DETECTION_CONFIDENCE_FLOOR = 0.8

# --------------------------------------------------------------------------
# PROMETHEUS (validate) - hard safety limits, checked at every twin step
# --------------------------------------------------------------------------
BATTERY_VOLTAGE_MIN_V = 23.5
BATTERY_TEMP_MAX_C = 35.0
ATTITUDE_ERROR_MAX_DEG = 0.5
POWER_DEFICIT_MAX_W = 0.0
SOLAR_CURRENT_MIN_A = 5.0

# Reaction wheel momentum capacity, and the downlink margin below which the pass
# is lost. Both live here rather than in the twin or the monitor so that the live
# telemetry monitor and the twin cannot end up disagreeing about what a limit is -
# a monitor with a softer limit than the validator would raise nothing while the
# spacecraft went out of bounds.
WHEEL_RPM_MAX = 6000.0
COMMS_SNR_MIN_DB = 6.0

TWIN_SIM_STEPS = 300
TWIN_SIM_DT_S = 1.0

# --------------------------------------------------------------------------
# End-to-end budget (inject -> runbook), from the acceptance test
# --------------------------------------------------------------------------
PIPELINE_BUDGET_S = 60.0

# --------------------------------------------------------------------------
# External services. Defaults are local; nothing connects at import time.
# --------------------------------------------------------------------------
NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "")

MQTT_HOST = os.getenv("VYOMA_MQTT_HOST", "localhost")
MQTT_PORT = int(os.getenv("VYOMA_MQTT_PORT", "1883"))
MQTT_TOPIC_TELEMETRY = "vyoma/telemetry"
MQTT_TOPIC_EVENTS = "vyoma/events"
MQTT_TOPIC_COMMANDS = "vyoma/commands"

BACKEND_HOST = os.getenv("VYOMA_BACKEND_HOST", "127.0.0.1")
BACKEND_PORT = int(os.getenv("VYOMA_BACKEND_PORT", "8000"))

ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")

# When no key is present every LLM step must fall back to its deterministic
# template path rather than failing or inventing content.
LLM_ENABLED = bool(ANTHROPIC_API_KEY)

DEFAULT_SATELLITE_ID = "VYOMA-1A"
