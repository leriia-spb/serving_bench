from __future__ import annotations

import socket

import pandas as pd
import yaml

from serving_bench.model import write_tiny_model
from serving_bench.sweep import run_sweep


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_sweep_end_to_end(tmp_path):
    """Сервер отдельным процессом, поверх него нагрузка, результат в CSV: вся цепочка на крошечной модели."""
    tiny = write_tiny_model(tmp_path / "tiny.onnx")
    config = tmp_path / "mini.yaml"
    config.write_text(yaml.safe_dump({
        "model": str(tiny), "provider": "cpu", "seq_len": 8, "vocab": 100, "profile": "poisson", "duration_s": 1.5,
        "warmup_s": 0.5, "max_batch": [2], "window_ms": [5], "rps": [100],
    }), encoding="utf-8")
    csv_path = run_sweep(config, name="mini", base_port=free_port(), resume=False, out_dir=tmp_path / "out")
    df = pd.read_csv(csv_path)
    assert len(df) == 1
    row = df.iloc[0]
    assert row["sent"] == 150 and row["errors"] == 0
    assert 0 < row["p50_ms"] < row["p99_ms"] < 50
    assert row["max_batch"] == 2 and row["window_ms"] == 5 and row["replicas"] == 1 and row["batch_mean"] > 1

    # второй запуск видит готовую стадию и ничего не гоняет
    assert run_sweep(config, name="mini", base_port=free_port(), resume=True, out_dir=tmp_path / "out") == csv_path
    assert len(pd.read_csv(csv_path)) == 1
