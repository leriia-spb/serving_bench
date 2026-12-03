from __future__ import annotations

import time

import numpy as np
import pytest

from serving_bench import bench, model, timers
from serving_bench.engine import FakeEngine, OnnxEngine, make_engine


@pytest.fixture
def tiny(tmp_path):
    return model.write_tiny_model(tmp_path / "tiny.onnx")


def test_tiny_model_is_valid_onnx(tiny):
    import onnx

    onnx.checker.check_model(str(tiny))


def test_onnx_engine_cpu(tiny):
    engine = OnnxEngine(tiny, "cpu")
    assert engine.provider == "cpu" and engine.seq_len == 8 and engine.hidden == 4
    out = engine.run(np.zeros((3, 8), np.int64))
    assert out.shape == (3, 4) and out.dtype == np.float32 and np.isfinite(out).all()


def test_onnx_engine_batch_is_dynamic(tiny):
    engine = OnnxEngine(tiny, "cpu")
    tokens = np.arange(8, dtype=np.int64)
    single = engine.run(tokens[None])[0]
    assert np.allclose(engine.run(np.stack([tokens] * 5))[0], single, atol=1e-6)


def test_onnx_engine_rejects_unknown_provider(tiny):
    with pytest.raises(ValueError):
        OnnxEngine(tiny, "gpu")


def test_make_engine_fake_is_fake():
    assert isinstance(make_engine(None), FakeEngine)
    assert isinstance(make_engine("fake"), FakeEngine)


def test_fake_engine_timing_and_calls():
    engine = FakeEngine(seq_len=8, hidden=4, base_ms=5.0, per_item_ms=1.0)
    t0 = time.perf_counter()
    out = engine.run(np.zeros((3, 8), np.int64))
    assert 0.006 < time.perf_counter() - t0 < 0.05
    assert out.shape == (3, 4) and engine.calls == [3]


def test_sleep_until_is_accurate():
    with timers.FineTimers():
        errors = []
        for _ in range(5):
            deadline = time.perf_counter() + 0.004
            timers.sleep_until(deadline)
            errors.append(time.perf_counter() - deadline)
    assert max(errors) < 0.002, errors


def test_bench_on_fake_engine():
    rows = bench.run_bench({"fake": FakeEngine(base_ms=0.5)}, batches=(1, 4), repeats=2, warmup_s=0.01)
    assert [r["batch"] for r in rows] == [1, 4]
    assert all(r["ms_per_req"] == pytest.approx(r["p50_ms"] / r["batch"]) for r in rows)
    text = bench.to_markdown(rows, "fake")
    assert "| 4 |" in text and "fake" in text


def test_bench_markdown_keeps_engine_columns_in_pairs():
    engines = {"a": FakeEngine(base_ms=0.5), "b": FakeEngine(base_ms=2.0)}
    rows = bench.run_bench(engines, batches=(4,), repeats=2, warmup_s=0.01)
    a, b = rows[0], rows[1]
    lines = bench.to_markdown(rows, "fake").splitlines()
    times = lines.index("| батч | a | b |")
    assert lines[times + 2] == (f"| 4 | {a['p50_ms']:.2f} / {a['p95_ms']:.2f} | "
                                f"{b['p50_ms']:.2f} / {b['p95_ms']:.2f} |")
    # у каждого движка своя пара «мс на запрос, зап/с», а не все мс подряд и потом все зап/с
    header = lines.index("| батч | a: мс/зап | a: зап/с | b: мс/зап | b: зап/с |")
    assert lines[header + 2] == (f"| 4 | {a['ms_per_req']:.2f} | {a['req_per_s']:.0f} | "
                                 f"{b['ms_per_req']:.2f} | {b['req_per_s']:.0f} |")
