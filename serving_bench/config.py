"""Пути к моделям и результатам."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"
RESULTS = ROOT / "results"

BERT = "bert-base-128"


def model_file(name: str = BERT) -> Path:
    return MODELS / f"{name}.onnx"


def spec_file(name: str = BERT) -> Path:
    return MODELS / f"{name}.json"


def load_spec(name: str = BERT) -> dict:
    return json.loads(spec_file(name).read_text(encoding="utf-8"))
