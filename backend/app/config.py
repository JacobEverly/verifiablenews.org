"""Paths and model registry configuration."""
import os

# Project root: one level above backend/
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

# Pipeline scripts directory
PIPELINE_DIR = os.path.join(PROJECT_ROOT, "pipeline")

# Data storage directory (JSON files)
DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")

# Model registry: model key -> host package name, display name, weights path
MODELS = {
    "qwen05": {
        "package": "host-qwen05",
        "displayName": "Qwen2.5-0.5B-Instruct",
        "weightsPath": os.path.join(PROJECT_ROOT, "model-qwen05", "weights"),
    },
    "qwen25": {
        "package": "host-qwen25",
        "displayName": "Qwen2.5-1.5B",
        "weightsPath": os.path.join(PROJECT_ROOT, "model-qwen25", "weights"),
    },
}

DEFAULT_MODEL = "qwen05"
