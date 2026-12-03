from __future__ import annotations

import time

import pytest

from serving_bench import metrics


def test_percentiles_known_values():
    got = metrics.percentiles(list(range(1, 11)))
    assert set(got) == {"p50", "p95", "p99"}
    assert got["p50"] == pytest.approx(5.5)
    assert got["p95"] == pytest.approx(9.55)
    assert got["p99"] == pytest.approx(9.91)


def test_percentiles_empty_and_custom_qs():
    assert metrics.percentiles([]) == {"p50": None, "p95": None, "p99": None}
    got = metrics.percentiles(range(1, 101), qs=(50, 99.9))
    assert got["p50"] == pytest.approx(50.5)
    assert got["p99.9"] == pytest.approx(99.901)


def test_summarize_known_values():
    assert metrics.summarize([1, 2, 3, 4]) == {"mean_ms": 2.5, "p50_ms": 2.5, "p95_ms": 3.85, "p99_ms": 3.97,
                                             "max_ms": 4.0}
    assert metrics.summarize([]) == {"mean_ms": None, "p50_ms": None, "p95_ms": None, "p99_ms": None, "max_ms": None}


def test_gpu_sampler_unavailable(monkeypatch):
    def no_driver(index):
        raise OSError("нет драйвера")

    monkeypatch.setattr(metrics, "_open_nvml", no_driver)
    sampler = metrics.GpuSampler(interval_s=0.02).start()
    time.sleep(0.05)
    got = sampler.result()
    assert got == {"available": False, "name": None, "util_mean": None, "util_p95": None, "util_max": None,
                   "mem_used_mb_max": None, "power_w_mean": None, "samples": 0}
    assert "нет драйвера" in sampler.error


def test_gpu_sampler_result_without_start():
    assert metrics.GpuSampler().result()["available"] is False


def test_gpu_sampler_live():
    pynvml = pytest.importorskip("pynvml", reason="пакет nvidia-ml-py не установлен")
    try:
        pynvml.nvmlInit()
        pynvml.nvmlShutdown()
    except Exception as exc:  # на CI без драйвера NVML падает на init
        pytest.skip(f"NVML недоступен: {exc}")
    sampler = metrics.GpuSampler(interval_s=0.05).start()
    time.sleep(0.3)
    got = sampler.result()
    assert got["available"] is True and got["name"]
    assert got["samples"] >= 3
    assert 0 <= got["util_mean"] <= 100 and got["util_max"] >= got["util_mean"]
    assert got["mem_used_mb_max"] > 0
