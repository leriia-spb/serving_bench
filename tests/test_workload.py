from __future__ import annotations

import numpy as np
import pytest

from serving_bench.workload import arrival_times, rate_curve


def test_poisson_count_near_expected():
    t = arrival_times(50, 20)
    assert abs(len(t) - 1000) <= 150
    assert (np.diff(t) >= 0).all()
    assert t[0] >= 0 and t[-1] < 20


def test_poisson_count_is_fixed_and_gaps_are_exponential():
    t = arrival_times(40, 15)
    assert len(t) == 600
    # у экспоненциального интервала медиана равна ln2 / интенсивность, значит половина промежутков короче неё
    gaps = np.diff(t)
    assert abs(np.mean(gaps < np.log(2) / 40) - 0.5) < 0.05


def test_seed_fixes_schedule():
    a, b, c = arrival_times(100, 5), arrival_times(100, 5), arrival_times(100, 5, seed=1)
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, c)


def test_zero_rate_or_duration_gives_empty():
    assert arrival_times(0, 5).size == 0
    assert arrival_times(100, 0).size == 0


def test_burst_windows_are_hotter_than_background():
    rps, duration, every, window = 200, 20, 5.0, 0.3
    assert rate_curve(0, rps, "burst", duration) == rps
    assert rate_curve(4.9, rps, "burst", duration) == rps
    assert rate_curve(5.1, rps, "burst", duration) == rps * 10
    assert rate_curve(10.2, rps, "burst", duration) == rps * 10
    assert rate_curve(5.31, rps, "burst", duration) == rps
    t = arrival_times(rps, duration, "burst", burst_every_s=every, burst_s=window)
    assert (t >= 0).all() and (t < duration).all() and (np.diff(t) >= 0).all()
    phase = t % every
    inside = (t >= every) & (phase < window)
    in_rate = inside.sum() / (3 * window)
    out_rate = (~inside).sum() / (duration - 3 * window)
    assert in_rate > 5 * out_rate


def test_daily_peaks_in_the_middle():
    rps, duration = 200, 20
    assert rate_curve(0, rps, "daily", duration) == pytest.approx(0.25 * rps)
    assert rate_curve(10, rps, "daily", duration) == pytest.approx(rps)
    curve = rate_curve(np.linspace(0, duration, 7), rps, "daily", duration)
    assert curve.shape == (7,) and curve.max() == pytest.approx(curve[3])
    t = arrival_times(rps, duration, "daily")
    quarters = [((t >= a) & (t < a + 5)).sum() for a in (0, 5, 10, 15)]
    assert quarters[1] > quarters[0] and quarters[2] > quarters[0]
    assert quarters[1] > quarters[3] and quarters[2] > quarters[3]


def test_unknown_profile_and_params_rejected():
    with pytest.raises(ValueError):
        arrival_times(100, 5, "square")
    with pytest.raises(ValueError):
        arrival_times(100, 5, "poisson", burst_every=5)
    with pytest.raises(ValueError):
        arrival_times(100, 5, "burst", burst_s=7)
    with pytest.raises(ValueError):
        rate_curve(0, 100, "burst", 10, burst_mult=0.5)
