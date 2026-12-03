"""Анализ на синтетических замерах: SLO, Парето-фронт, выбор конфигурации, таблицы, графики."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from serving_bench import analysis as an

# rps, max_batch, window_ms, p50_ms, p99_ms, gpu_ms_per_req, batch_mean, errors.
# При 100 rps батч 32 с окном 20 самый дешёвый, но не влезает в SLO 30 мс; батч 1 при 400 rps сыплет ошибками.
GRID = [
    (100, 1, 0, 7.1, 9.0, 7.2, 1.0, 0),
    (100, 1, 5, 12.0, 14.5, 7.2, 1.0, 0),
    (100, 1, 20, 26.8, 29.9, 7.2, 1.0, 0),
    (100, 8, 0, 7.2, 9.2, 6.9, 1.1, 0),
    (100, 8, 5, 16.5, 21.0, 3.1, 2.9, 0),
    (100, 8, 20, 30.1, 41.0, 2.4, 4.3, 0),
    (100, 32, 0, 7.3, 9.5, 7.0, 1.3, 0),
    (99.96, 32, 5, 17.2, 20.5, 3.0, 3.3, 0),
    (100, 32, 20, 32.0, 40.0, 1.8, 6.0, 0),
    (200, 1, 0, 9.0, 400.0, 7.9, 1.0, 40),
    (200, 1, 5, 14.0, 420.0, 7.9, 1.0, 38),
    (200, 1, 20, 28.0, 430.0, 7.9, 1.0, 35),
    (200, 8, 0, 8.0, 14.0, 4.6, 2.2, 0),
    (200, 8, 5, 17.0, 22.0, 2.6, 5.0, 0),
    (200, 8, 20, 30.5, 36.0, 2.1, 6.9, 0),
    (200, 32, 0, 8.2, 16.0, 4.4, 2.6, 0),
    (200, 32, 5, 17.4, 23.5, 2.3, 5.6, 0),
    (200, 32, 20, 31.0, 38.0, 1.5, 10.1, 0),
    (400, 1, 0, 15.0, 900.0, 8.0, 1.0, 12),
    (400, 1, 5, 20.0, 950.0, 8.0, 1.0, 10),
    (400, 1, 20, 33.0, 990.0, 8.0, 1.0, 8),
    (400, 8, 0, 40.0, 260.0, 3.5, 3.9, 0),
    (400, 8, 5, 20.0, 28.0, 2.2, 6.1, 0),
    (400, 8, 20, 35.0, 42.0, 1.9, 7.6, 0),
    (400, 32, 0, 41.0, 210.0, 3.1, 5.2, 0),
    (400, 32, 5, 21.0, 30.0, 1.6, 9.8, 0),
    (400, 32, 20, 36.0, 45.0, 1.1, 16.3, 0),
]


def row(rps, max_batch, window_ms, p50_ms, p99_ms, gpu_ms_per_req, batch_mean, errors=0, **kw) -> dict:
    sent = int(round(rps * 30))
    base = dict(
        model="bert-base-128", provider="cuda", seq_len=128, replicas=1, max_batch=max_batch,
        window_ms=window_ms, rps=rps, profile="poisson", duration_s=30.0, sent=sent, ok=sent - errors,
        errors=errors, achieved_rps=(sent - errors) / 30, p50_ms=p50_ms, p95_ms=(p50_ms + p99_ms) / 2,
        p99_ms=p99_ms, max_ms=p99_ms * 1.5, mean_ms=p50_ms * 1.05, queue_p50_ms=p50_ms * 0.4,
        queue_p95_ms=p99_ms * 0.5, queue_p99_ms=p99_ms * 0.5, infer_p50_ms=p50_ms * 0.6,
        infer_p95_ms=p99_ms * 0.5, infer_p99_ms=p99_ms * 0.5, batch_mean=batch_mean,
        busy_frac=gpu_ms_per_req * rps / 10000 if pd.notna(gpu_ms_per_req) else np.nan,
        gpu_util=round(gpu_ms_per_req * rps / 10, 2) if pd.notna(gpu_ms_per_req) else np.nan,
        gpu_util_p95=round(gpu_ms_per_req * rps / 9, 2) if pd.notna(gpu_ms_per_req) else np.nan,
        gpu_mem_mb=1480.0, gpu_power_w=95.0, gpu_ms_per_req=gpu_ms_per_req,
    )
    return {**base, **kw}


def make_df() -> pd.DataFrame:
    rows = [row(*g) for g in GRID]
    # те же (8, 5) на двух и трёх репликах: латентность хуже, стоимость ниже
    for rps in (100, 200, 400):
        base = next(g for g in GRID if g[0] == rps and g[1] == 8 and g[2] == 5)
        for n, share in ((2, 0.7), (3, 0.55)):
            k = n ** 0.6
            rows.append(row(rps, 8, 5, base[3] * k, base[4] * k, base[5] * share, base[6] * n, replicas=n))
    # профиль burst: p99 выше, стоимость ниже; cpu без NVML — стоимость неизвестна (числа условные)
    rows += [
        row(100, 8, 5, 17.0, 60.0, 1.6, 3.0, profile="burst"),
        row(100, 8, 0, 14.0, 15.0, 4.0, 1.0, profile="burst"),
        row(100, 1, 0, 6.0, 8.0, np.nan, 1.0, provider="cpu"),
    ]
    return pd.DataFrame(rows)


def make_npz(path: Path) -> Path:
    """20 секунд профиля burst: каждые пять секунд интенсивность прыгает с 20 до 200 rps."""
    rng = np.random.default_rng(0)
    n = 4000
    t = np.sort(rng.uniform(0, 20000, n))
    burst = (t // 5000) % 2 == 1
    infer = np.where(burst, rng.uniform(12, 16, n), rng.uniform(7, 8, n))
    queue = np.where(burst, rng.exponential(15, n), rng.uniform(0, 0.5, n))
    np.savez(path, t_ms=t, latency_ms=infer + queue, batch=np.where(burst, rng.integers(4, 9, n), 1),
             queue_ms=queue, infer_ms=infer, rate=np.where(burst, 200.0, 20.0))
    return path


@pytest.fixture
def df() -> pd.DataFrame:
    return make_df()


def grid_at_100(d: pd.DataFrame) -> pd.DataFrame:
    """Девять строк сетки при 100 rps: одна реплика, cuda, poisson."""
    keep = (d["rps"].round(1) == 100) & (d["replicas"] == 1) & (d["provider"] == "cuda")
    return d[keep & (d["profile"] == "poisson")]


def pairs(d: pd.DataFrame) -> list[tuple[int, int]]:
    return sorted(set(zip(d["max_batch"], d["window_ms"])))


WITHIN_30 = [(1, 0), (1, 5), (1, 20), (8, 0), (8, 5), (32, 0), (32, 5)]


def test_feasible_keeps_rows_within_slo():
    # батч 32 с окном 20 — самый дешёвый — остаётся за бортом
    assert pairs(an.feasible(make_df(), 30, 100)) == WITHIN_30


def test_feasible_respects_errors_profile_and_rps_tolerance():
    got = an.feasible(make_df(), 1000, 400)
    assert got[got["replicas"] == 1]["max_batch"].min() == 8
    assert len(an.feasible(make_df(), 1000, 400, max_errors=20)) == len(got) + 3
    assert set(an.feasible(make_df(), 30, 100, profile="burst")["window_ms"]) == {0}
    # строка (32, 5) лежит с rps=99.96: находится и как 100, и как 100.04, но не как 100.2
    assert pairs(an.feasible(make_df(), 30, 100.04)) == WITHIN_30
    assert an.feasible(make_df(), 30, 100.2).empty


def test_pick_skips_cheapest_config_breaking_slo(df):
    best = an.pick(df, 30, 100, replicas=1)
    assert list(best) == ["max_batch", "window_ms", "p99_ms", "p50_ms", "gpu_ms_per_req", "gpu_util",
                          "batch_mean", "rps", "slo_ms", "gpu_share"]
    assert (best["max_batch"], best["window_ms"], best["gpu_ms_per_req"], best["p99_ms"]) == (32, 5.0, 3.0, 20.5)
    assert best["gpu_share"] == pytest.approx(0.3)
    assert (best["rps"], best["slo_ms"]) == (100.0, 30.0)
    assert type(best["max_batch"]) is int


@pytest.mark.parametrize("slo,joint,batch,window", [
    (8, None, None, None),
    (20, (8, 0), (8, 0), (8, 0)),
    (25, (32, 5), (8, 0), (8, 5)),
    (30, (32, 5), (8, 0), (8, 5)),
    (45, (32, 20), (8, 0), (8, 20)),
])
def test_compare_modes_separates_joint_and_stepwise(df, slo, joint, batch, window):
    got = an.compare_modes(df, slo, 100, replicas=1)
    assert list(got) == ["joint", "batch", "window"]
    for mode, want in zip(got, (joint, batch, window)):
        if want is None:
            assert got[mode] is None
        else:
            assert (got[mode]["max_batch"], got[mode]["window_ms"]) == want


def test_pick_batch_mode_is_none_when_window_zero_fails(df):
    got = an.compare_modes(df, 50, 400)
    assert (got["joint"]["max_batch"], got["joint"]["window_ms"]) == (32, 20)
    assert got["batch"] is None and got["window"] is None


def test_pick_narrows_by_filters(df):
    assert (an.pick(df, 30, 100)["max_batch"], an.pick(df, 30, 100)["window_ms"]) == (32, 5)
    burst = an.pick(df, 30, 100, profile="burst")
    assert (burst["max_batch"], burst["window_ms"], burst["p99_ms"]) == (8, 0, 15.0)
    assert an.pick(df, 30, 100, replicas=2) is None
    assert an.pick(df, 40, 100, replicas=2)["max_batch"] == 8
    assert an.pick(df, 30, 100, max_batch=8, window_ms=0)["p99_ms"] == 9.2
    assert an.pick(df, 30, 100, provider="cpu") is None


def test_pick_rejects_unknown_mode(df):
    with pytest.raises(ValueError):
        an.pick(df, 30, 100, "tiered")


def test_analysis_leaves_frame_untouched(df):
    before = df.copy(deep=True)
    an.compare_modes(df, 30, 100)
    an.pareto_front(df)
    an.sweep_table(df, 100)
    pd.testing.assert_frame_equal(df, before)


def test_pareto_front_keeps_only_nondominated(df):
    front = an.pareto_front(grid_at_100(df))
    assert list(zip(front["gpu_ms_per_req"], front["p99_ms"])) == [(1.8, 40.0), (3.0, 20.5), (6.9, 9.2), (7.2, 9.0)]
    assert len(an.pareto_front(grid_at_100(df), x="p99_ms", y="gpu_ms_per_req")) == 4


def test_pareto_front_drops_equal_points_and_nan(df):
    base = grid_at_100(df)
    doubled = pd.concat([base, base.iloc[[3]]], ignore_index=True)
    with_nan = pd.concat([base, df[df["provider"] == "cpu"]], ignore_index=True)
    assert len(an.pareto_front(doubled)) == 4
    front = an.pareto_front(with_nan)
    assert len(front) == 4 and not front["gpu_ms_per_req"].isna().any()


def test_sweep_table_lists_every_cell(df):
    narrow = dict(replicas=1, provider="cuda", profile="poisson")
    lines = an.sweep_table(df, 100, **narrow).strip().splitlines()
    assert lines[0] == "| p99_ms при 100 зап/с | окно 0 | окно 5 | окно 20 |"
    assert "| батч 8 | 9.20 | 21.0 | 41.0 |" in lines
    assert "| батч 32 | 9.50 | 20.5 | 40.0 |" in lines
    cost = an.sweep_table(df, 100, "gpu_ms_per_req", **narrow).splitlines()
    assert "| батч 32 | 7.00 | 3.00 | 1.80 |" in cost
    hole = df.drop(df[(df["max_batch"] == 32) & (df["window_ms"] == 5) & (df["replicas"] == 1)].index)
    assert "| батч 32 | 9.50 | — | 40.0 |" in an.sweep_table(hole, 100, **narrow).splitlines()
    with pytest.raises(ValueError):
        an.sweep_table(df, 777)


def test_results_survive_csv_roundtrip(tmp_path, df):
    path = tmp_path / "results.csv"
    df.to_csv(path, index=False)
    assert an.pick(pd.read_csv(path), 30, 100, replicas=1) == an.pick(df, 30, 100, replicas=1)


def test_plots_are_written_without_display(df, tmp_path):
    npz = make_npz(tmp_path / "burst.npz")
    paths = [
        an.plot_pareto(df, 100, 30, tmp_path, replicas=1),
        an.plot_heatmap(df, 100, tmp_path, slo_ms=30, replicas=1),
        an.plot_latency(df, tmp_path, replicas=1),
        an.plot_latency(df, tmp_path, configs=[(8, 0), (32, 20)], metric="p50_ms", slo_ms=30, replicas=1),
        an.plot_cost(df, tmp_path, replicas=1),
        an.plot_replicas(df, tmp_path, max_batch=8, window_ms=5, profile="poisson"),
        an.plot_timeline(npz, tmp_path),
        an.plot_timeline(npz, tmp_path, overlay="batch"),
    ]
    assert [p.name for p in paths] == ["pareto_rps100.png", "heatmap_p99_rps100.png", "latency_p99_ms.png",
                                       "latency_p50_ms.png", "cost.png", "replicas.png", "timeline_burst.png",
                                       "timeline_burst.png"]
    for p in paths:
        assert p.stat().st_size > 1000 and p.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    named = an.plot_heatmap(df, 100, tmp_path / "heat_cost.png", value="gpu_ms_per_req", replicas=1)
    assert named == tmp_path / "heat_cost.png" and named.exists()


def test_plots_refuse_ambiguous_input(df, tmp_path):
    with pytest.raises(ValueError):
        an.plot_replicas(df, tmp_path)
    with pytest.raises(ValueError):
        an.plot_latency(df[df["rps"] > 1000], tmp_path)


def test_report_collects_modes_tables_and_plots(df, tmp_path):
    first, second = tmp_path / "a", tmp_path / "b"
    res = an.report(df, first, 30, 100, npz=make_npz(tmp_path / "burst.npz"), replicas=1)
    assert '"joint"' in json.dumps(res, ensure_ascii=False)
    assert res["modes"]["joint"]["max_batch"] == 32 and res["modes"]["batch"]["window_ms"] == 0
    assert "| батч 32 | 9.50 | 20.5 | 40.0 |" in res["sweep_p99_ms"]
    assert res["sweep_gpu_ms_per_req"].count("\n") == 5
    assert set(res["plots"]) == {"pareto", "heatmap", "latency", "cost", "timeline"}
    assert sorted(p.name for p in first.iterdir()) == ["cost.png", "heatmap_p99_rps100.png", "latency_p99_ms.png",
                                                       "pareto_rps100.png", "timeline_burst.png"]
    # конфигурация (8, 5) мерялась на трёх репликах — появляется график по репликам
    res = an.report(df, second, 40, 100, max_batch=8, window_ms=5)
    assert "replicas" in res["plots"] and (second / "replicas.png").exists()
    assert res["filters"] == {"max_batch": 8, "window_ms": 5}
