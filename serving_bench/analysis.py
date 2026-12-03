"""Анализ прогонов: SLO, Парето-фронт, выбор конфигурации, таблицы и графики."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, BASELINE, SURFACE = "#e1e0d9", "#c3c2b7", "#fcfcfb"
SERIES = ("#2a78d6", "#eb6834", "#1baf7a", "#8e6bd6", "#d6456a", "#2aa6b0", "#9b8a2f", "#898781")
MARKERS = ("o", "s", "^", "D", "v", "P", "X")
MODES = ("joint", "batch", "window")
LABELS = {
    "p50_ms": "p50, мс", "p95_ms": "p95, мс", "p99_ms": "p99, мс", "gpu_ms_per_req": "мс GPU на запрос",
    "queue_p99_ms": "очередь p99, мс", "infer_p99_ms": "инференс p99, мс", "gpu_util": "занятость GPU по NVML, %",
}


def feasible(df: pd.DataFrame, slo_ms: float, rps: float, profile: str = "poisson",
             max_errors: int = 0) -> pd.DataFrame:
    """Замеры при нагрузке rps, укладывающиеся в SLO по p99, с числом ошибок не больше max_errors."""
    ok = _close(df["rps"], rps)
    return df[ok & (df["p99_ms"] <= slo_ms) & (df["errors"] <= max_errors) & (df["profile"] == profile)]


def pareto_front(df: pd.DataFrame, x: str = "gpu_ms_per_req", y: str = "p99_ms") -> pd.DataFrame:
    """Недоминируемые строки (минимизируем и x, и y), отсортированные по x; равные точки считаются одной."""
    d = df.dropna(subset=[x, y]).drop_duplicates(subset=[x, y]).sort_values([x, y])
    keep, best = [], np.inf
    for i, yi in enumerate(d[y]):
        if yi < best:
            keep.append(i)
            best = yi
    return d.iloc[keep]


def pick(df: pd.DataFrame, slo_ms: float, rps: float, mode: str = "joint", profile: str = "poisson",
         max_errors: int = 0, **filters) -> dict | None:
    """Самая дешёвая конфигурация, проходящая SLO при нагрузке rps, или None.

    mode="joint" перебирает пары (max_batch, window_ms), "batch" — только window_ms == 0,
    "window" — окно поверх батча из режима "batch" (если там допустимых нет, тоже None).
    """
    if mode not in MODES:
        raise ValueError(f"неизвестный режим {mode!r}: joint | batch | window")
    if mode == "window":
        base = pick(df, slo_ms, rps, "batch", profile, max_errors, **filters)
        if base is None:
            return None
        filters["max_batch"] = base["max_batch"]
    if mode == "batch":
        filters["window_ms"] = 0
    good = feasible(_filter(df, **filters), slo_ms, rps, profile, max_errors)
    good = good.dropna(subset=["gpu_ms_per_req"])
    if good.empty:
        return None
    # при равной стоимости выигрывает меньший p99
    row = good.sort_values(["gpu_ms_per_req", "p99_ms", "max_batch", "window_ms"]).iloc[0]
    return _config(row, rps, slo_ms)


def compare_modes(df: pd.DataFrame, slo_ms: float, rps: float, **filters) -> dict:
    """Конфигурация под SLO в каждом из трёх режимов: {режим: словарь | None}."""
    return {mode: pick(df, slo_ms, rps, mode, **filters) for mode in MODES}


def sweep_table(df: pd.DataFrame, rps: float, value: str = "p99_ms", **filters) -> str:
    """Markdown-таблица max_batch × window_ms со значениями колонки value при заданной нагрузке."""
    d = _filter(df, rps=rps, **filters)
    _need(d, f"rps={_g(rps)}")
    table = d.pivot_table(index="max_batch", columns="window_ms", values=value, aggfunc="mean")
    cols = [_g(w) for w in table.columns]
    lines = [f"| {value} при {_g(rps)} зап/с | " + " | ".join(f"окно {c}" for c in cols) + " |",
             "|---|" + "---:|" * len(cols)]
    for b, cells in table.iterrows():
        lines.append(f"| батч {_g(b)} | " + " | ".join(_fmt(v) for v in cells) + " |")
    return "\n".join(lines) + "\n"


def plot_pareto(df: pd.DataFrame, rps: float, slo_ms: float, out, **filters) -> Path:
    """p99 против gpu_ms_per_req при заданной нагрузке: все конфигурации, Парето-фронт, линия SLO, выбор."""
    from matplotlib.lines import Line2D

    plt = _plt()
    d = _filter(df, rps=rps, **filters).dropna(subset=["gpu_ms_per_req", "p99_ms"])
    _need(d, f"rps={_g(rps)}")
    front = pareto_front(d)
    best = pick(df, slo_ms, rps, **filters)
    batches, windows = sorted(d["max_batch"].unique()), sorted(d["window_ms"].unique())
    top = _ceiling(d["p99_ms"], slo_ms)

    fig, (ax,) = _axes(plt, figsize=(9, 5))
    for bi, b in enumerate(batches):
        color = SERIES[bi % len(SERIES)]
        dx, dy, ha, va = _label_offset(bi, len(batches))
        for w in windows:
            pts = d[(d["max_batch"] == b) & (d["window_ms"] == w)]
            if pts.empty:
                continue
            marker = MARKERS[windows.index(w) % len(MARKERS)]
            above = pts["p99_ms"] > top
            for part, mark in ((pts[~above], marker), (pts[above], "^")):
                if not part.empty:
                    ax.scatter(part["gpu_ms_per_req"], np.minimum(part["p99_ms"], top), s=54, marker=mark,
                               color=color, edgecolor=SURFACE, linewidth=0.8, zorder=3)
            for x, y in zip(pts["gpu_ms_per_req"], pts["p99_ms"]):
                ax.annotate(str(int(b)), (x, min(y, top)), xytext=(dx, dy), textcoords="offset points",
                            ha=ha, va=va, fontsize=8, color=color)
    ax.plot(front["gpu_ms_per_req"], np.minimum(front["p99_ms"], top), color=INK2, linewidth=1.1, zorder=2)
    if slo_ms <= top:
        ax.axhline(slo_ms, color=MUTED, linestyle="--", linewidth=1, zorder=1)
        ax.annotate(f"SLO p99 ≤ {_g(slo_ms)} мс", xy=(1, slo_ms), xycoords=("axes fraction", "data"),
                    xytext=(-4, 4), textcoords="offset points", ha="right", fontsize=8.5, color=MUTED)
    if best is not None:
        ax.scatter([best["gpu_ms_per_req"]], [best["p99_ms"]], s=230, facecolor="none", edgecolor=INK,
                   linewidth=1.3, zorder=4)
        ax.annotate(f"выбрано: батч {best['max_batch']}, окно {_g(best['window_ms'])} мс",
                    (best["gpu_ms_per_req"], best["p99_ms"]), xytext=(12, -12), textcoords="offset points",
                    fontsize=8.5, color=INK, va="top", arrowprops=dict(arrowstyle="-", color=INK, lw=0.8))
    handles = [Line2D([], [], linestyle="none", label="цвет — батч:")]
    handles += [Line2D([], [], marker="o", linestyle="none", color=SERIES[i % len(SERIES)], markersize=6,
                       label=f"батч {b}") for i, b in enumerate(batches)]
    handles += [Line2D([], [], linestyle="none", label="форма — окно, мс:")]
    handles += [Line2D([], [], marker=m, linestyle="none", color=INK2, markersize=6, label=_g(w))
                for m, w in zip(MARKERS, windows)]
    if (d["p99_ms"] > top).any():
        handles.append(Line2D([], [], marker="^", linestyle="none", color=INK2, markersize=6,
                              label=f"выше {_fmt(top)} мс"))
    if slo_ms > top:
        handles.append(Line2D([], [], color=MUTED, linestyle="--", label=f"SLO {_g(slo_ms)} мс выше графика"))
    _style(ax, _title(f"Латентность против стоимости при {_g(rps)} зап/с", filters), "мс GPU на запрос", "p99, мс")
    ax.set_ylim(0, top * 1.12)
    ax.margins(x=0.1)
    _legend(ax, handles=handles, loc="upper left", bbox_to_anchor=(1.02, 1))
    fig.tight_layout()
    return _save(plt, fig, out, f"pareto_rps{_g(rps)}.png")


def plot_heatmap(df: pd.DataFrame, rps: float, out, value: str = "p99_ms", slo_ms: float | None = None,
                 **filters) -> Path:
    """Теплокарта max_batch × window_ms при заданной нагрузке; ячейки вне SLO по p99 заштрихованы."""
    from matplotlib.patches import Rectangle

    plt = _plt()
    d = _filter(df, rps=rps, **filters)
    _need(d, f"rps={_g(rps)}")
    table = d.pivot_table(index="max_batch", columns="window_ms", values=value, aggfunc="mean")
    p99 = d.pivot_table(index="max_batch", columns="window_ms", values="p99_ms", aggfunc="mean")
    p99 = p99.reindex(index=table.index, columns=table.columns)

    fig, (ax,) = _axes(plt, figsize=(7.4, 4.4))
    ax.set_facecolor(SURFACE)
    cmap = plt.get_cmap("OrRd").with_extremes(bad=SURFACE)
    mesh = ax.imshow(np.ma.masked_invalid(table.to_numpy()), cmap=cmap, aspect="auto")
    if value == "p99_ms" and slo_ms is not None:
        mesh.set_clim(0, _ceiling(table.stack(), slo_ms))
    for i in range(table.shape[0]):
        for j in range(table.shape[1]):
            v = table.iat[i, j]
            if pd.isna(v):
                text, color = "—", MUTED
            else:
                text = _fmt(v)
                color = SURFACE if _luminance(mesh, v) < 0.5 else INK
            if slo_ms is not None and p99.iat[i, j] > slo_ms:
                box = (j - 0.5, i - 0.5)
                ax.add_patch(Rectangle(box, 1, 1, facecolor=SURFACE, alpha=0.6, edgecolor="none", zorder=2))
                ax.add_patch(Rectangle(box, 1, 1, facecolor="none", edgecolor=MUTED, hatch="/", linewidth=0,
                                       zorder=2))
                color = INK2
            ax.text(j, i, text, ha="center", va="center", fontsize=8.5, color=color, zorder=3)
    ax.set_xticks(range(table.shape[1]), [f"окно {_g(w)}" for w in table.columns])
    ax.set_yticks(range(table.shape[0]), [f"батч {_g(b)}" for b in table.index])
    ax.tick_params(colors=MUTED, labelsize=9, length=0)
    for side in ax.spines:
        ax.spines[side].set_visible(False)
    if slo_ms is not None:
        ax.set_xlabel(f"заштрихованы ячейки с p99 > {_g(slo_ms)} мс", fontsize=9, color=INK2)
    ax.set_title(_title(f"{LABELS.get(value, value)} при {_g(rps)} зап/с", filters), fontsize=10.5, color=INK,
                 loc="left")
    bar = fig.colorbar(mesh, ax=ax, fraction=0.04, pad=0.03)
    bar.set_label(LABELS.get(value, value), fontsize=9, color=INK2)
    bar.outline.set_visible(False)
    bar.ax.tick_params(colors=MUTED, labelsize=8.5)
    fig.tight_layout()
    return _save(plt, fig, out, f"heatmap_p99_rps{_g(rps)}.png")


def plot_latency(df: pd.DataFrame, out, configs=None, metric: str = "p99_ms", slo_ms: float | None = None,
                 **filters) -> Path:
    """Латентность (p50/p95/p99 или другая колонка metric) против rps, линия на конфигурацию (batch, окно)."""
    return _lines(df, out, f"latency_{metric}.png", metric, "Латентность", slo_ms, configs, filters)


def plot_cost(df: pd.DataFrame, out, metric: str = "gpu_ms_per_req", **filters) -> Path:
    """Стоимость запроса против rps по конфигурациям."""
    return _lines(df, out, "cost.png", metric, "Стоимость запроса", None, None, filters)


def plot_replicas(df: pd.DataFrame, out, metric: str = "gpu_ms_per_req", **filters) -> Path:
    """Две панели, p99 и metric против rps, линия на каждое число реплик; конфигурация одна.
    metric="gpu_util" берёт занятость всей карты по NVML: сумма времени движков по репликам цену искажает."""
    plt = _plt()
    if "replicas" not in df:
        raise ValueError("нет колонки replicas")
    d = _filter(df, **filters)
    pairs = _pairs(d)
    if len(pairs) != 1:
        raise ValueError(f"нужна одна конфигурация (max_batch, window_ms), найдено {len(pairs)}")
    d = d.assign(rps=d["rps"].round(1))
    reps = sorted(d["replicas"].unique())
    fig, axes = _axes(plt, figsize=(10, 4.2), cols=2)
    words = {"p99_ms": "Латентность", "gpu_util": "Занятость карты"}
    for ax, column in zip(axes, ("p99_ms", metric)):
        for i, n in enumerate(reps):
            pts = d[d["replicas"] == n].groupby("rps")[column].mean().sort_index()
            ax.plot(pts.index, pts.to_numpy(), "o-", color=SERIES[i % len(SERIES)], markersize=4.5,
                    linewidth=1.3, label=f"{n} " + ("реплика" if n == 1 else "реплики"))
        _style(ax, f"{words.get(column, 'Стоимость')}, батч {pairs[0][0]}, окно {_g(pairs[0][1])} мс",
               "зап/с", LABELS[column])
        _rps_ticks(ax, d["rps"])
        _legend(ax)
    fig.tight_layout()
    return _save(plt, fig, out, "replicas.png")


def plot_timeline(npz_path, out, overlay: str = "rate", window_ms: float = 1000.0, title: str | None = None) -> Path:
    """Латентность по времени из .npz: запросы, скользящий p99 за окно и на второй оси rate или batch.

    overlay="rate" — интенсивность по расписанию, "batch" — средний размер батча за то же окно.
    """
    plt = _plt()
    if overlay not in ("rate", "batch"):
        raise ValueError(f"неизвестный overlay {overlay!r}: rate | batch")
    with np.load(npz_path) as data:
        t, lat = (np.asarray(data[k], dtype=float) for k in ("t_ms", "latency_ms"))
        batch, rate = (np.asarray(data[k], dtype=float) for k in ("batch", "rate"))
    order = np.argsort(t, kind="stable")
    t, lat, batch, rate = t[order], lat[order], batch[order], rate[order]
    if len(t) == 0:
        raise ValueError(f"в {npz_path} нет запросов")
    grid = np.arange(t[0], t[-1], max(25.0, (t[-1] - t[0]) / 1000))
    lo, hi = np.searchsorted(t, grid - window_ms), np.searchsorted(t, grid, side="right")
    p99, batch_mean = np.full(len(grid), np.nan), np.full(len(grid), np.nan)
    for i, (a, b) in enumerate(zip(lo, hi)):
        if b - a >= 10:  # p99 по горсти запросов — шум
            p99[i] = np.percentile(lat[a:b], 99)
        if b > a:
            batch_mean[i] = batch[a:b].mean()

    fig, (ax,) = _axes(plt, figsize=(10, 4.4))
    ax.plot(t / 1000, lat, ".", ms=2.5, color=INK2, alpha=0.25, label="запросы", zorder=2)
    ax.plot(grid / 1000, p99, color=SERIES[1], linewidth=1.6, label="p99 за 1 с", zorder=3)
    _style(ax, title or f"Латентность по времени: {Path(npz_path).stem}", "время, с", "латентность, мс", pad=28)
    if overlay == "rate":
        over, label = rate[np.maximum(hi - 1, 0)], "зап/с по расписанию"
    else:
        over, label = batch_mean, "средний батч"
    ax2 = ax.twinx()
    ax2.plot(grid / 1000, over, color=SERIES[0], linewidth=1.0, drawstyle="steps-post", label=label)
    ax2.set_ylabel(label, fontsize=9, color=SERIES[0])
    ax2.tick_params(colors=MUTED, labelsize=9)
    for side in ("top", "left", "bottom"):
        ax2.spines[side].set_visible(False)
    ax2.spines["right"].set_color(BASELINE)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    _legend(ax, handles=h1 + h2, labels=l1 + l2, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3)
    fig.tight_layout()
    return _save(plt, fig, out, f"timeline_{Path(npz_path).stem}.png")


def report(df: pd.DataFrame, out_dir, slo_ms: float, rps: float, npz=None, **filters) -> dict:
    """Конфигурации в трёх режимах, таблицы и все графики в out_dir; словарь годится для json.dumps."""
    modes = compare_modes(df, slo_ms, rps, **filters)
    plots = {
        "pareto": plot_pareto(df, rps, slo_ms, out_dir, **filters),
        "heatmap": plot_heatmap(df, rps, out_dir, slo_ms=slo_ms, **filters),
        "latency": plot_latency(df, out_dir, slo_ms=slo_ms, **filters),
        "cost": plot_cost(df, out_dir, **filters),
    }
    fixed = dict(filters)
    if modes["joint"] is not None:
        fixed.setdefault("max_batch", modes["joint"]["max_batch"])
        fixed.setdefault("window_ms", modes["joint"]["window_ms"])
    if {"max_batch", "window_ms"} <= fixed.keys():
        d = _filter(df, **fixed)
        if "replicas" in d and d["replicas"].nunique() >= 2:
            plots["replicas"] = plot_replicas(df, out_dir, **fixed)
    if npz is not None:
        plots["timeline"] = plot_timeline(npz, out_dir)
    return {
        "slo_ms": float(slo_ms), "rps": float(rps), "filters": filters, "modes": modes,
        "sweep_p99_ms": sweep_table(df, rps, "p99_ms", **filters),
        "sweep_gpu_ms_per_req": sweep_table(df, rps, "gpu_ms_per_req", **filters),
        "plots": {name: str(path) for name, path in plots.items()},
    }


def _close(have: pd.Series, want) -> pd.Series:
    """Числа считаются равными, если совпадают с точностью до 0.1 (rps вроде 99.96 — это 100)."""
    return have.round(1) == round(float(want), 1)


def _filter(df: pd.DataFrame, **filters) -> pd.DataFrame:
    """Фильтры по точному совпадению; числа сверяются с точностью до 0.1."""
    mask = pd.Series(True, index=df.index)
    for col, want in filters.items():
        have = df[col]
        if pd.api.types.is_numeric_dtype(have) and pd.api.types.is_number(want):
            mask &= _close(have, want)
        else:
            mask &= have == want
    return df[mask]


def _config(row: pd.Series, rps: float, slo_ms: float) -> dict:
    cost = float(row["gpu_ms_per_req"])
    return {
        "max_batch": int(row["max_batch"]), "window_ms": float(row["window_ms"]),
        "p99_ms": round(float(row["p99_ms"]), 2), "p50_ms": round(float(row["p50_ms"]), 2),
        "gpu_ms_per_req": round(cost, 4), "gpu_util": round(float(row["gpu_util"]), 2),
        "batch_mean": round(float(row["batch_mean"]), 2), "rps": float(rps), "slo_ms": float(slo_ms),
        "gpu_share": round(cost * rps / 1000, 4),
    }


def _need(d: pd.DataFrame, what: str) -> None:
    if d.empty:
        raise ValueError(f"нет замеров: {what}")


def _pairs(d: pd.DataFrame) -> list[tuple[int, float]]:
    return sorted({(int(b), float(w)) for b, w in zip(d["max_batch"], d["window_ms"])})


def _even(items: list, n: int) -> list:
    """Не больше n элементов, взятых равномерно по списку."""
    if len(items) <= n:
        return items
    idx = np.linspace(0, len(items) - 1, n).round().astype(int)
    return [items[i] for i in idx]


def _lines(df: pd.DataFrame, out, name: str, metric: str, word: str, slo_ms, configs, filters: dict) -> Path:
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

    plt = _plt()
    d = _filter(df, **filters)
    _need(d, f"{word.lower()} ({metric})")
    configs = _even(_pairs(d), 8) if configs is None else list(configs)
    fig, (ax,) = _axes(plt)
    for i, (b, w) in enumerate(configs):
        pts = d[(d["max_batch"] == b) & (d["window_ms"] == w)]
        pts = pts.assign(rps=pts["rps"].round(1)).groupby("rps")[metric].mean().dropna().sort_index()
        if not pts.empty:
            ax.plot(pts.index, pts.to_numpy(), "o-", color=SERIES[i % len(SERIES)], markersize=4.5,
                    linewidth=1.3, label=f"батч {b}, окно {_g(w)}")
    if slo_ms is not None:
        ax.axhline(slo_ms, color=MUTED, linestyle="--", linewidth=1, zorder=1)
        ax.plot([], [], color=MUTED, linestyle="--", label=f"SLO {_g(slo_ms)} мс")
    _style(ax, _title(f"{word} против нагрузки", filters), "зап/с", LABELS.get(metric, metric))
    values = d[metric].dropna()
    if values.max() > 15 * values.min() > 0:  # выбросы перегруженных конфигураций сплющат линейную ось
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(LogLocator(subs=(1, 2, 5)))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: _g(v)))
        ax.yaxis.set_minor_formatter(NullFormatter())
    else:
        ax.set_ylim(bottom=0)
    _rps_ticks(ax, d["rps"].round(1))
    _legend(ax, loc="best", ncol=1 if len(configs) <= 4 else 2)
    fig.tight_layout()
    return _save(plt, fig, out, name)


def _rps_ticks(ax, rps: pd.Series) -> None:
    xs = sorted(rps.unique())
    if len(xs) <= 12:
        ax.set_xticks(xs, [_g(x) for x in xs])


def _title(base: str, filters: dict) -> str:
    note = ", ".join(f"{k}={v}" for k, v in filters.items())
    return f"{base}  ({note})" if note else base


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def _axes(plt, figsize=(9, 4.6), cols: int = 1):
    fig, axes = plt.subplots(1, cols, figsize=figsize, dpi=160)
    fig.set_facecolor(SURFACE)
    return fig, list(np.atleast_1d(axes))


def _style(ax, title: str, xlabel: str, ylabel: str, pad: float = 6.0) -> None:
    ax.set_facecolor(SURFACE)
    ax.set_title(title, fontsize=10.5, color=INK, loc="left", pad=pad)
    ax.set_xlabel(xlabel, fontsize=9, color=INK2)
    ax.set_ylabel(ylabel, fontsize=9, color=INK2)
    ax.grid(color=GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(BASELINE)
    ax.tick_params(colors=MUTED, labelsize=9)


def _legend(ax, **kw) -> None:
    ax.legend(frameon=False, fontsize=8.5, labelcolor=INK2, **kw)


def _luminance(mesh, v: float) -> float:
    r, g, b, _ = mesh.cmap(mesh.norm(v))
    return 0.299 * r + 0.587 * g + 0.114 * b


def _save(plt, fig, out, name: str) -> Path:
    path = _png(out, name)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)
    return path


def _png(out, name: str) -> Path:
    """out — либо путь к .png, либо каталог (тогда имя файла по шаблону)."""
    path = Path(out)
    return path if path.suffix.lower() == ".png" else path / name


def _ceiling(p99: pd.Series, slo_ms: float) -> float:
    """Верх оси p99: всё, что близко к SLO, видно, остальное уходит за край и отмечается стрелками."""
    if slo_ms > 2.2 * p99.max():
        return 1.15 * p99.max()  # SLO сильно выше всех замеров — не подгоняем ось под него
    near = p99[p99 <= 2.2 * slo_ms]
    return 1.1 * slo_ms if near.empty else max(1.15 * near.max(), 1.1 * slo_ms)


def _label_offset(i: int, n: int) -> tuple[float, float, str, str]:
    """Куда сдвинуть подпись: у каждого батча своё направление, чтобы подписи совпадающих точек не слипались."""
    theta = np.radians(90 - 360 * i / n)
    dx, dy = 13 * np.cos(theta), 13 * np.sin(theta)
    ha = "center" if abs(dx) < 5 else ("left" if dx > 0 else "right")
    va = "center" if abs(dy) < 5 else ("bottom" if dy > 0 else "top")
    return dx, dy, ha, va


def _fmt(v) -> str:
    if pd.isna(v):
        return "—"
    return f"{v:.0f}" if abs(v) >= 100 else f"{v:.1f}" if abs(v) >= 10 else f"{v:.2f}"


def _g(v) -> str:
    """Число без лишних нулей: 5.0 → '5', 2.5 → '2.5'."""
    return f"{float(v):g}"
