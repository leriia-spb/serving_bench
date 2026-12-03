"""Команды: sb model | bench | serve | load | sweep | pick | report | info."""

from __future__ import annotations

import json
import os
import platform
import sys
from importlib import metadata
from pathlib import Path

import typer

from .config import load_spec, model_file, spec_file

app = typer.Typer(
    add_completion=False,
    help="Динамический батчинг в инференсе: сервер, нагрузка, p99 и цена запроса на GPU.",
)


def _list(text: str, cast=float) -> list:
    return [cast(x) for x in text.split(",") if x.strip()]


def _fmt(value) -> str:
    return f"{value:.2f}" if isinstance(value, (int, float)) else "—"


@app.command()
def model(seq_len: int = typer.Option(128, help="Длина последовательности; модель называется bert-base-<seq_len>"),
          force: bool = typer.Option(False, help="Перекачать и переэкспортировать")):
    """Скачать BERT-base и экспортировать его в ONNX."""
    from .model import export_bert

    spec = export_bert(seq_len, force=force)
    print(f"{spec['source']} -> {model_file(spec['name'])}  {spec['size_mb']} МБ")
    print(f"seq_len {spec['seq_len']}, hidden {spec['hidden']}, расхождение с PyTorch {spec['parity_max_abs']:.1e}")


@app.command()
def bench(models: str = typer.Option("bert-base-128", help="Через запятую; каждая должна быть экспортирована"),
          providers: str = typer.Option("cuda,cpu"), batches: str = typer.Option("1,2,4,8,16,32,64"),
          repeats: int = typer.Option(30), warmup_s: float = typer.Option(1.5)):
    """Время инференса по размерам батча, без сервера."""
    from .bench import run_bench, write_report
    from .engine import OnnxEngine

    engines = {}
    for name in _list(models, str):
        spec = load_spec(name)
        for provider in _list(providers, str):
            try:
                engines[f"{provider} · seq {spec['seq_len']}"] = OnnxEngine(model_file(name), provider)
            except RuntimeError as exc:
                print(f"Пропускаю {provider} ({name}): {exc}")
    write_report(run_bench(engines, _list(batches, int), repeats, warmup_s), spec["source"])


@app.command()
def serve(
    model: Path = typer.Option(None, help="ONNX-файл; по умолчанию models/bert-base-128.onnx"),
    provider: str = typer.Option("auto", help="auto | cuda | cpu"),
    batch: int = typer.Option(8, help="max_batch_size"),
    window: float = typer.Option(5.0, help="max_queue_delay, мс"),
    queue: int = typer.Option(1024, help="Максимальная длина очереди, свыше — отказ"),
    port: int = 7000,
    host: str = "127.0.0.1",
    threads: int = typer.Option(0, help="Потоки CPU-провайдера, 0 — как решит ORT"),
):
    """Сервер с динамическим батчингом. Останавливается по Ctrl+C или кадру STOP."""
    from .engine import make_engine
    from .server import serve as run_server

    run_server(make_engine(model or model_file(), provider, threads), batch, window, queue, host, port)


@app.command()
def load(
    port: list[int] = typer.Option([7000], help="Порт сервера; для нескольких реплик повторить"),
    rps: float = typer.Option(100),
    duration: float = typer.Option(10, help="Длительность замера, с"),
    profile: str = typer.Option("poisson", help="poisson | burst | daily"),
    conns: int = typer.Option(8, help="Соединений к серверу"),
    seq_len: int = typer.Option(128),
    seed: int = 0,
    raw: Path = typer.Option(None, help="Куда сохранить по-запросные массивы"),
    burst_every_s: float = 5.0,
    burst_s: float = 0.3,
    burst_mult: float = 10.0,
):
    """Погонять сервер нагрузкой и напечатать p50/p95/p99."""
    import numpy as np

    from .client import run_load
    from .metrics import GpuSampler

    params = {"burst_every_s": burst_every_s, "burst_s": burst_s, "burst_mult": burst_mult}
    res = run_load(port, rps, duration, profile, conns, seq_len, seed=seed, gpu=GpuSampler(),
                   **(params if profile == "burst" else {}))
    s = res.summary()
    print(f"отправлено {s['sent']}, ошибок {s['errors']}, {s['achieved_rps']:.0f} зап/с")
    print(f"латентность, мс: p50 {_fmt(s['p50_ms'])}  p95 {_fmt(s['p95_ms'])}  "
          f"p99 {_fmt(s['p99_ms'])}  max {_fmt(s['max_ms'])}")
    print(f"очередь p50/p99: {_fmt(s['queue_p50_ms'])} / {_fmt(s['queue_p99_ms'])} мс   инференс p50/p99: "
          f"{_fmt(s['infer_p50_ms'])} / {_fmt(s['infer_p99_ms'])} мс   средний батч {_fmt(s['batch_mean'])}")
    if s.get("gpu_util") is not None:
        # это NVML всей карты, вместе с рабочим столом; в sweep цена считается по времени движка
        print(f"GPU по NVML, вместе с рабочим столом: занятость {_fmt(s['gpu_util'])}%, "
              f"{_fmt(s['gpu_ms_per_req'])} мс на запрос")
    if raw is not None:
        raw.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(raw, t_ms=res.t_ms, latency_ms=res.latency_ms, batch=res.batch,
                            queue_ms=res.queue_ms, infer_ms=res.infer_ms)
        print(f"По-запросные данные -> {raw}")


@app.command()
def sweep(
    config: Path,
    name: str = typer.Option(None),
    base_port: int = typer.Option(7100),
    fresh: bool = typer.Option(False, help="Начать заново, а не продолжить"),
    raw: bool = typer.Option(False, help="Сохранять по-запросные массивы в results/raw"),
):
    """Прогнать сетку из yaml: реплики × батч × окно × нагрузка."""
    from .sweep import run_sweep

    csv_path = run_sweep(config, name, base_port, resume=not fresh, raw=raw)
    print(f"Результаты -> {csv_path}")


@app.command()
def pick(
    csv: Path,
    slo: float,
    rps: float,
    mode: str = typer.Option("joint", help="joint | batch | window"),
    replicas: int = typer.Option(None),
    provider: str = typer.Option(None),
    profile: str = typer.Option("poisson"),
):
    """Самая дешёвая конфигурация, укладывающаяся в SLO по p99."""
    import pandas as pd

    from .analysis import pick as pick_config

    filters = {k: v for k, v in {"replicas": replicas, "provider": provider, "profile": profile}.items()
               if v is not None}
    found = pick_config(pd.read_csv(csv), slo, rps, mode, **filters)
    print(json.dumps(found, ensure_ascii=False, indent=1) if found else "Нет конфигурации, проходящей SLO")


@app.command()
def report(csv: Path, out: Path = typer.Option(None), slo: float = typer.Option(50.0),
           rps: float = typer.Option(None, help="Нагрузка для Парето и теплокарты; по умолчанию медиана")):
    """Графики, Парето и выбор конфигурации по готовому CSV."""
    import pandas as pd

    from .analysis import report as build_report

    df = pd.read_csv(csv)
    res = build_report(df, out or csv.parent, slo, rps if rps is not None else float(df["rps"].median()))
    print(json.dumps(res, ensure_ascii=False, indent=1, default=str))


@app.command()
def info():
    """Что есть на машине: провайдеры ONNX Runtime, GPU, модель."""
    import onnxruntime as ort

    from .engine import add_nvidia_dll_dirs

    add_nvidia_dll_dirs()

    def ver(pkg: str) -> str:
        try:
            return metadata.version(pkg)
        except metadata.PackageNotFoundError:
            return "?"

    print(f"Python {sys.version.split()[0]}, onnxruntime {ort.__version__}, numpy {ver('numpy')}, "
          f"{platform.machine()}, {platform.processor()}")
    print(f"Процессоры: {os.cpu_count()}")
    print(f"Провайдеры ORT: {', '.join(ort.get_available_providers())}")
    try:
        import pynvml

        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
        util = pynvml.nvmlDeviceGetUtilizationRates(handle)
        print(f"GPU: {pynvml.nvmlDeviceGetName(handle)}, {mem.total / 2**20:.0f} МиБ (занято {mem.used / 2**20:.0f}), "
              f"занятость {util.gpu}%, драйвер {pynvml.nvmlSystemGetDriverVersion()}")
    except Exception as exc:
        print(f"GPU через NVML недоступен: {exc}")
    if spec_file().exists():
        spec = load_spec()
        print(f"Модель: {model_file(spec['name'])} ({spec['size_mb']} МБ, seq_len {spec['seq_len']})")
    else:
        print("Модели нет: sb model")


main = app

if __name__ == "__main__":
    app()
