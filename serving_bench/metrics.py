"""Перцентили по выборкам и фоновый замер GPU через NVML."""

from __future__ import annotations

import threading
import time

import numpy as np

from .timers import FineTimers

_UNAVAILABLE = {"available": False, "name": None, "util_mean": None, "util_p95": None, "util_max": None,
                "mem_used_mb_max": None, "power_w_mean": None, "samples": 0}


def percentiles(samples, qs=(50, 95, 99)) -> dict:
    """Ключи p50, p95, p99; пустая выборка даёт None."""
    a = np.asarray(samples, dtype=np.float64)
    if a.size == 0:
        return {f"p{q:g}": None for q in qs}
    return {f"p{q:g}": float(np.percentile(a, q)) for q in qs}


def summarize(samples_ms) -> dict:
    """mean, p50, p95, p99, max в миллисекундах с тремя знаками; пусто — все None."""
    a = np.asarray(samples_ms, dtype=np.float64)
    if a.size == 0:
        return dict.fromkeys(("mean_ms", "p50_ms", "p95_ms", "p99_ms", "max_ms"))
    return {"mean_ms": round(float(a.mean()), 3), "p50_ms": round(float(np.percentile(a, 50)), 3),
            "p95_ms": round(float(np.percentile(a, 95)), 3), "p99_ms": round(float(np.percentile(a, 99)), 3),
            "max_ms": round(float(a.max()), 3)}


def _open_nvml(index: int):
    """Импорт и nvmlInit только здесь: без драйвера модуль metrics всё равно должен импортироваться."""
    import pynvml

    pynvml.nvmlInit()
    return pynvml, pynvml.nvmlDeviceGetHandleByIndex(index)


class GpuSampler:
    """Фоновый поток, раз в interval_s читает загрузку, занятую память и мощность GPU."""

    def __init__(self, interval_s: float = 0.1, index: int = 0):
        self.interval_s = interval_s
        self.index = index
        self.error: str | None = None
        self._name: str | None = None
        self._util: list[float] = []
        self._mem: list[float] = []
        self._power: list[float] = []
        self._power_ok = True
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()

    def start(self) -> GpuSampler:
        if self._thread is None:
            self._thread = threading.Thread(target=self._loop, name="gpu-sampler", daemon=True)
            self._thread.start()
        return self

    def stop(self) -> GpuSampler:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(10)
        return self

    def result(self) -> dict:
        """available=False, если NVML не поднялся или сэмплов ещё нет."""
        self.stop()
        if not self._util:
            return dict(_UNAVAILABLE)
        util = np.asarray(self._util)
        return {"available": True, "name": self._name,
                "util_mean": round(float(util.mean()), 1), "util_p95": round(float(np.percentile(util, 95)), 1),
                "util_max": float(util.max()), "mem_used_mb_max": round(max(self._mem), 1),
                "power_w_mean": round(float(np.mean(self._power)), 2) if self._power else None,
                "samples": len(self._util)}

    def _loop(self) -> None:
        try:
            nvml, handle = _open_nvml(self.index)
        except Exception as exc:  # любая ошибка драйвера или импорта означает одно: GPU не доступен
            self.error = str(exc)
            return
        name = nvml.nvmlDeviceGetName(handle)
        self._name = name.decode() if isinstance(name, bytes) else str(name)
        # Event.wait под Windows просыпается по системному таймеру, без timeBeginPeriod это 15.6 мс
        with FineTimers():
            try:
                next_t = time.perf_counter()
                while not self._stop.is_set():
                    self._sample(nvml, handle)
                    next_t += self.interval_s
                    if self._stop.wait(max(0.0, next_t - time.perf_counter())):
                        break
            except nvml.NVMLError as exc:
                self.error = str(exc)
            finally:
                nvml.nvmlShutdown()

    def _sample(self, nvml, handle) -> None:
        self._util.append(float(nvml.nvmlDeviceGetUtilizationRates(handle).gpu))
        self._mem.append(nvml.nvmlDeviceGetMemoryInfo(handle).used / (1 << 20))
        if self._power_ok:
            try:
                self._power.append(nvml.nvmlDeviceGetPowerUsage(handle) / 1000)
            except nvml.NVMLError_NotSupported:
                self._power_ok = False
