"""Расписания прихода запросов: пуассоновский поток, периодические всплески и суточный профиль."""

from __future__ import annotations

import numpy as np

PROFILES = ("poisson", "burst", "daily")
BURST_KEYS = {"burst_every_s": 5.0, "burst_s": 0.3, "burst_mult": 10.0}


def _check_params(params: dict) -> None:
    unknown = set(params) - set(BURST_KEYS)
    if unknown:
        raise ValueError(f"Неизвестные параметры расписания: {', '.join(sorted(unknown))}")


def _burst_params(params: dict) -> tuple[float, float, float]:
    every = float(params.get("burst_every_s", BURST_KEYS["burst_every_s"]))
    window = float(params.get("burst_s", BURST_KEYS["burst_s"]))
    mult = float(params.get("burst_mult", BURST_KEYS["burst_mult"]))
    if not 0 < window <= every:
        raise ValueError("burst_s должен лежать в (0, burst_every_s]")
    if mult < 1:
        raise ValueError("burst_mult должен быть не меньше 1")
    return every, window, mult


def rate_curve(t, rps, profile, duration_s, **params):
    """Интенсивность (запросов/с) в момент t; скаляр на входе даёт число, массив — массив."""
    t = np.asarray(t, dtype=np.float64)
    if profile == "poisson":
        rate = np.full(t.shape, float(rps))
    elif profile == "burst":
        every, window, mult = _burst_params(params)
        # окна открываются на кратных every, первое — в момент every, а не в нуле
        phase = np.maximum(t - every, 0.0) % every
        rate = np.where((t >= every) & (phase < window), rps * mult, float(rps))
    elif profile == "daily":
        shape = 0.5 - 0.5 * np.cos(2 * np.pi * t / duration_s)
        rate = rps * (0.25 + 0.75 * shape)
    else:
        raise ValueError(f"Неизвестный профиль {profile!r}: {' | '.join(PROFILES)}")
    return float(rate) if rate.ndim == 0 else rate


def _candidates(rate: float, duration_s: float, rng: np.random.Generator) -> np.ndarray:
    """Однородный пуассоновский поток с фиксированным числом точек: N моментов, равномерно брошенных в прогон.
    Это тот же процесс по распределению интервалов, но число приходов не плавает от сида (при 20 зап/с и 15 с
    разброс достигал ±12%, и стадии с разной нагрузкой становились несравнимыми)."""
    n = int(round(rate * duration_s))
    return np.sort(rng.random(n) * duration_s)


def _thinning(peak: float, duration_s: float, rng: np.random.Generator, rate) -> np.ndarray:
    """Неоднородный пуассон: точки равномерного потока пиковой интенсивности принимаем с вероятностью rate(t)/peak."""
    times = _candidates(peak, duration_s, rng)
    keep = rng.random(len(times)) < rate(times) / peak
    return times[keep]


def arrival_times(rps, duration_s, profile: str = "poisson", seed: int = 0, **params) -> np.ndarray:
    """Отсортированные моменты прихода в секундах от начала прогона, все меньше duration_s."""
    if rps <= 0 or duration_s <= 0:
        return np.zeros(0)
    _check_params(params)
    rng = np.random.default_rng(seed)
    if profile == "poisson":
        return _candidates(float(rps), duration_s, rng)
    if profile == "burst":
        peak = rps * _burst_params(params)[2]
    elif profile == "daily":
        peak = float(rps)
    else:
        raise ValueError(f"Неизвестный профиль {profile!r}: {' | '.join(PROFILES)}")
    def curve(t):
        return rate_curve(t, rps, profile, duration_s, **params)

    return _thinning(peak, duration_s, rng, curve)
