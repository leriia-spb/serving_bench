"""Картинки по прогонам для README одним запуском: python scripts/figures.py
(график движка results/bench.png делает sb bench)"""

from pathlib import Path

import pandas as pd

from serving_bench import analysis
from serving_bench.config import RESULTS

GRID_CONFIGS = [(1, 0), (2, 0), (2, 50), (4, 0), (8, 0), (32, 20)]
GRID32_CONFIGS = [(1, 0), (2, 0), (4, 0), (8, 0), (8, 20), (16, 0)]
TIMELINES = ("r1_b2_w0_burst_rps40", "r1_b8_w20_daily_rps70")


def timeline_title(npz: Path) -> str:
    _, _, batch, window, profile, rps = npz.stem.split("_")
    kind, rate = {"burst": ("Всплески", "фон"), "daily": ("Суточный профиль", "пик")}[profile]
    return f"{kind}: батч {batch[1:]}, окно {window[1:]} мс, {rate} {rps[3:]} зап/с"


def main(results: Path = RESULTS) -> None:
    grid = pd.read_csv(results / "grid.csv")
    analysis.plot_heatmap(grid, 80, results / "grid", slo_ms=100)
    analysis.plot_latency(grid, results / "grid" / "latency_selected.png", configs=GRID_CONFIGS, slo_ms=100)

    grid32 = pd.read_csv(results / "grid32.csv")
    analysis.plot_heatmap(grid32, 200, results / "grid32", slo_ms=40)
    analysis.plot_pareto(grid32, 200, 40, results / "grid32")
    analysis.plot_latency(grid32, results / "grid32" / "latency_selected.png", configs=GRID32_CONFIGS, slo_ms=40)

    analysis.plot_replicas(pd.read_csv(results / "replicas.csv"), results, metric="gpu_util", max_batch=4,
                           window_ms=10)
    for name in TIMELINES:
        npz = results / "raw" / f"profiles_{name}.npz"
        analysis.plot_timeline(npz, results, overlay="rate", title=timeline_title(npz))
    print(f"Готово -> {results}")


if __name__ == "__main__":
    main()
