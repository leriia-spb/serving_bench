"""Прогоны: поднимает реплики сервера, гоняет нагрузку по стадиям, пишет строки в CSV.
После остановки продолжается с того же места."""

from __future__ import annotations

import itertools
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .client import fetch_stats, reset_stats, run_load, stop_server
from .config import RESULTS, model_file
from .metrics import GpuSampler
from .workload import rate_curve

PROFILE_KEYS = ("burst_every_s", "burst_s", "burst_mult")


def as_list(value) -> list:
    return value if isinstance(value, list) else [value]


def fmt(value) -> str:
    return f"{value:.2f}" if isinstance(value, (int, float, np.floating)) else "—"


def sample_gpu(seconds: float = 1.0) -> dict:
    sampler = GpuSampler()
    sampler.start()
    time.sleep(seconds)
    sampler.stop()
    return sampler.result()


def wait_idle(ports: list[int], timeout: float = 30.0) -> None:
    """Серверы разгребли хвост: счётчики перестали расти."""
    last = None
    deadline = time.perf_counter() + timeout
    while time.perf_counter() < deadline:
        stats = [fetch_stats(port) for port in ports]
        now = tuple(s["requests"] + s["rejected"] for s in stats)
        if now == last:
            return
        last = now
        time.sleep(0.25)


class ServerSet:
    """Несколько процессов-реплик с одной конфигурацией на одной машине."""

    def __init__(self, cfg: dict, replicas: int, max_batch: int, window_ms: float, base_port: int):
        self.cfg, self.replicas = cfg, replicas
        self.max_batch, self.window_ms = max_batch, window_ms
        self.model = cfg["model"] if str(cfg["model"]).endswith(".onnx") else model_file(cfg["model"])
        self.ports = [base_port + i for i in range(replicas)]
        self.procs: list[subprocess.Popen] = []

    def start(self, timeout: float = 120.0) -> None:
        for port in self.ports:
            cmd = [sys.executable, "-m", "serving_bench", "serve", "--model", str(self.model),
                   "--provider", self.cfg["provider"], "--batch", str(self.max_batch),
                   "--window", str(self.window_ms), "--port", str(port),
                   "--threads", str(self.cfg.get("threads", 0))]
            self.procs.append(subprocess.Popen(cmd))
        deadline = time.perf_counter() + timeout
        pending = list(self.ports)
        while pending:
            for port in pending[:]:
                try:
                    fetch_stats(port)
                    pending.remove(port)
                except OSError:
                    if self.procs[self.ports.index(port)].poll() is not None:
                        raise RuntimeError(f"сервер на порту {port} упал при старте")
            if time.perf_counter() > deadline:
                raise RuntimeError(f"серверы не поднялись за {timeout:g} с: порты {pending}")
            time.sleep(0.2)

    def stop(self) -> None:
        for port, proc in zip(self.ports, self.procs):
            try:
                stop_server(port)
            except OSError:
                pass
            try:
                proc.wait(15)
            except subprocess.TimeoutExpired:
                proc.kill()


def run_stage(ports: list[int], rps: float, duration_s: float, warmup_s: float, profile: str, seq_len: int,
              vocab: int, params: dict, raw_path: Path | None = None) -> dict:
    feed = {"seq_len": seq_len, "vocab": vocab}
    # фон карты меряем до всякой нагрузки: сразу после прогона NVML ещё догоняет
    idle = sample_gpu(1.5)
    if warmup_s > 0:
        run_load(ports, rps, warmup_s, profile, **feed, **params)
    wait_idle(ports)
    for port in ports:
        reset_stats(port)
    sampler = GpuSampler()
    res = run_load(ports, rps, duration_s, profile, gpu=sampler, **feed, **params)
    stats = [fetch_stats(port) for port in ports]
    if raw_path is not None:
        raw_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(raw_path, t_ms=res.t_ms, latency_ms=res.latency_ms, batch=res.batch,
                            queue_ms=res.queue_ms, infer_ms=res.infer_ms,
                            rate=rate_curve(res.t_ms / 1000, rps, profile, duration_s, **params))

    row = {"rps": rps, "profile": profile, "duration_s": duration_s, **res.summary()}
    batches = sum(s["batches"] for s in stats)
    # у клиента средний батч взвешен по запросам (крупные батчи весят больше), здесь нужен средний по батчам
    row["batch_mean_req"] = row["batch_mean"]
    row["batch_mean"] = (sum(s["batch_mean"] * s["batches"] for s in stats) / batches) if batches else None
    row["server_requests"] = sum(s["requests"] for s in stats)
    row["rejected"] = sum(s["rejected"] for s in stats)
    row["busy_frac"] = sum(s["busy_frac"] for s in stats)
    # цена запроса — время движка по часам сервера: NVML под WDDM на карте с монитором шумит на десятки процентов,
    # поэтому его число (gpu_ms_per_req_nvml) идёт рядом как проверка, а не как основа для сравнения конфигураций
    row["gpu_ms_per_req_nvml"] = row["gpu_ms_per_req"]
    row["gpu_util_idle"] = idle.get("util_mean") if idle.get("available") else None
    if row["ok"]:
        row["gpu_ms_per_req"] = sum(s["busy_frac"] * s["wall_s"] for s in stats) * 1000 / row["ok"]
    print(f"  rps {rps:>6g} {profile:<8} p50 {fmt(row['p50_ms'])}  p95 {fmt(row['p95_ms'])}  "
          f"p99 {fmt(row['p99_ms'])} мс  ошибки {row['errors']:<5} батч {fmt(row['batch_mean'])}  "
          f"gpu {fmt(row['gpu_util'])}% (фон {fmt(row['gpu_util_idle'])})  {fmt(row['gpu_ms_per_req'])} мс на запрос")
    return row


def run_sweep(config_path: Path | str, name: str | None = None, base_port: int = 7100, resume: bool = True,
              out_dir: Path = RESULTS, raw: bool = False) -> Path:
    cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    name = name or Path(config_path).stem
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f"{name}.csv"
    rows = pd.read_csv(csv_path).to_dict("records") if resume and csv_path.exists() else []
    done = {(r["replicas"], r["max_batch"], r["window_ms"], r["rps"], r["profile"]) for r in rows}

    profiles = as_list(cfg.get("profile", "poisson"))
    levels = as_list(cfg["rps"])
    combos = list(itertools.product(as_list(cfg.get("replicas", 1)), as_list(cfg["max_batch"]),
                                    as_list(cfg["window_ms"])))
    stages = [(replicas, b, w, rps, prof) for replicas, b, w in combos for prof in profiles for rps in levels]
    todo = [s for s in stages if s not in done]
    print(f"{name}: {len(todo)} стадий из {len(stages)}")
    started = time.perf_counter()
    groups: dict[tuple, list] = {}
    for stage in todo:
        groups.setdefault(stage[:3], []).append(stage[3:])
    n = 0
    params = {k: cfg[k] for k in PROFILE_KEYS if k in cfg}
    for (replicas, max_batch, window_ms), runs in groups.items():
        print(f"реплики {replicas}, батч {max_batch}, окно {window_ms} мс")
        servers = ServerSet(cfg, replicas, max_batch, window_ms, base_port)
        try:
            servers.start()
        except RuntimeError as exc:
            print(f"  пропускаю: {exc}")
            servers.stop()
            continue
        try:
            for rps, profile in runs:
                n += 1
                row = run_stage(servers.ports, rps, cfg.get("duration_s", 15), cfg.get("warmup_s", 4), profile,
                                cfg.get("seq_len", 128), cfg.get("vocab", 30522), params,
                                raw_path_for(out_dir, name, replicas, max_batch, window_ms, profile, rps, raw))
                row.update({"model": Path(servers.model).stem, "provider": cfg["provider"],
                            "seq_len": cfg.get("seq_len", 128), "replicas": replicas,
                            "max_batch": max_batch, "window_ms": window_ms})
                rows.append(row)
                pd.DataFrame(rows).to_csv(csv_path, index=False)
                eta = (time.perf_counter() - started) / n * (len(todo) - n)
                print(f"  готово {n}/{len(todo)}, осталось ~{eta / 60:.1f} мин")
        finally:
            servers.stop()
    return csv_path


def raw_path_for(out_dir: Path, name, replicas, max_batch, window_ms, profile, rps, enabled: bool) -> Path | None:
    if not enabled:
        return None
    return out_dir / "raw" / f"{name}_r{replicas}_b{max_batch}_w{window_ms}_{profile}_rps{rps:g}.npz"
