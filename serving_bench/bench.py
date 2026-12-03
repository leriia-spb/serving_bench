"""Инференс без сервера: сколько стоит батч каждого размера. Отсюда потолок пропускной способности и цена запроса."""

from __future__ import annotations

import json
import platform
import time
from importlib import metadata
from pathlib import Path

import numpy as np

from .config import RESULTS

BATCHES = (1, 2, 4, 8, 16, 32, 64)
COLORS = ("#2a78d6", "#eb6834", "#1baf7a", "#8e6bd6", "#d6456a")
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, BASELINE, SURFACE = "#e1e0d9", "#c3c2b7", "#fcfcfb"


def run_bench(engines: dict, batches=BATCHES, repeats: int = 50, warmup_s: float = 1.5,
              vocab: int = 30522) -> list[dict]:
    """engines: имя серии -> движок. Внутри размера батча серии чередуются, чтобы троттлинг CPU не разносил их."""
    rng = np.random.default_rng(0)
    rows = []
    for b in batches:
        for name, engine in engines.items():
            tokens = rng.integers(0, vocab, size=(b, engine.seq_len or 8)).astype(np.int64)
            # GPU под WDDM выходит из простоя (300 МГц) на ~1800 не сразу, без прогрева по времени замеры завышены
            deadline = time.perf_counter() + warmup_s
            while time.perf_counter() < deadline:
                engine.run(tokens)
            times = []
            for _ in range(repeats):
                t0 = time.perf_counter()
                engine.run(tokens)
                times.append((time.perf_counter() - t0) * 1000)
            a = np.asarray(times)
            row = {"engine": name, "seq_len": engine.seq_len, "batch": b, "mean_ms": float(a.mean()),
                   "p50_ms": float(np.percentile(a, 50)), "p95_ms": float(np.percentile(a, 95)),
                   "min_ms": float(a.min())}
            row["ms_per_req"] = row["p50_ms"] / b
            row["req_per_s"] = b * 1000 / row["p50_ms"]
            rows.append(row)
            print(f"{name:<10} батч {b:<3} p50 {row['p50_ms']:8.3f} мс  p95 {row['p95_ms']:8.3f}  "
                  f"{row['ms_per_req']:7.3f} мс/запрос  {row['req_per_s']:8.0f} зап/с")
    return rows


def _env() -> dict:
    def ver(pkg: str) -> str:
        try:
            return metadata.version(pkg)
        except metadata.PackageNotFoundError:
            return "?"

    return {"machine": f"{platform.machine()} · {platform.processor()} · {platform.platform()}",
            "onnxruntime": ver("onnxruntime-gpu") if ver("onnxruntime") == "?" else ver("onnxruntime"),
            "date": time.strftime("%Y-%m-%d")}


def to_markdown(rows: list[dict], title: str, env: dict | None = None) -> str:
    env = env or _env()
    lines = [f"# Инференс по батчам — {title}", "", f"Машина: {env['machine']}  ",
             f"onnxruntime {env['onnxruntime']} · {env['date']}"]
    for seq_len in sorted({r["seq_len"] for r in rows}, reverse=True):
        part = {(r["engine"], r["batch"]): r for r in rows if r["seq_len"] == seq_len}
        engines = list(dict.fromkeys(e for e, _ in part))
        batches = sorted({b for _, b in part})

        lines += ["", f"## seq_len {seq_len}", "", "Время на батч, мс (p50 / p95)", "",
                  "| батч | " + " | ".join(engines) + " |", "|---:|" + "---:|" * len(engines)]
        for b in batches:
            cells = [f"{r['p50_ms']:.2f} / {r['p95_ms']:.2f}" for (_, batch), r in part.items() if batch == b]
            lines.append(f"| {b} | " + " | ".join(cells) + " |")
        lines += ["", "Мс на запрос и потолок зап/с (по p50)", "",
                  "| батч | " + " | ".join(f"{e}: мс/зап | {e}: зап/с" for e in engines) + " |",
                  "|---:|" + "---:|---:|" * len(engines)]
        for b in batches:
            cells = [f"{r['ms_per_req']:.2f} | {r['req_per_s']:.0f}" for (_, batch), r in part.items() if batch == b]
            lines.append(f"| {b} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def plot(rows: list[dict], out_png: Path, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    engines = list(dict.fromkeys(r["engine"] for r in rows))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.2), dpi=160)
    fig.set_facecolor(SURFACE)
    for ax, key, title_, log in ((ax1, "p50_ms", "Время инференса на батч", False),
                                 (ax2, "ms_per_req", "В пересчёте на один запрос", True)):
        ax.set_facecolor(SURFACE)
        for i, name in enumerate(engines):
            pts = sorted((r["batch"], r[key]) for r in rows if r["engine"] == name)
            ax.plot([p[0] for p in pts], [p[1] for p in pts], "o-", color=COLORS[i % len(COLORS)], label=name,
                    lw=1.8, ms=4)
        if log:
            ax.set_xscale("log", base=2)
            ax.set_yscale("log")
        ax.set_title(title_, fontsize=10.5, color=INK, loc="left")
        ax.set_xlabel("размер батча", fontsize=9, color=INK2)
        ax.set_ylabel("мс", fontsize=9, color=INK2)
        ax.grid(color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(BASELINE)
        ax.tick_params(colors=MUTED, labelsize=9)
    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(engines), frameon=False, fontsize=9,
               labelcolor=INK2, bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)


def write_report(rows: list[dict], title: str, out_dir: Path = RESULTS) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    md = out_dir / "bench.md"
    md.write_text(to_markdown(rows, title), encoding="utf-8")
    (out_dir / "bench.json").write_text(json.dumps({"env": _env(), "title": title, "rows": rows}, indent=1),
                                        encoding="utf-8")
    plot(rows, out_dir / "bench.png", title)
    print(f"Отчёт -> {md}")
    return md
