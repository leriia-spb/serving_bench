"""Движок инференса: ONNX Runtime (CUDA или CPU) и фейковый для тестов.
На входе (B, L) int64, на выходе (B, H) float32."""

from __future__ import annotations

import os
import sys
import sysconfig
import time
from pathlib import Path

import numpy as np

_NVIDIA_DIRS = ("cublas", "cudnn", "cuda_nvrtc", "cuda_runtime", "cufft", "curand", "nvjitlink")


def add_nvidia_dll_dirs() -> list[str]:
    """CUDA-библиотеки приезжают wheel'ами в site-packages/nvidia, а загрузчик их там не ищет."""
    site = Path(sysconfig.get_paths()["purelib"])
    dirs = [str(site / "nvidia" / name / "bin") for name in _NVIDIA_DIRS]
    dirs = [d for d in dirs if Path(d).is_dir()]
    for d in dirs:
        os.add_dll_directory(d)
    if dirs:
        os.environ["PATH"] = os.pathsep.join(dirs + [os.environ.get("PATH", "")])
    return dirs


class OnnxEngine:
    def __init__(self, model_path: Path | str, provider: str = "auto", threads: int = 0):
        add_nvidia_dll_dirs()
        import onnxruntime as ort

        available = ort.get_available_providers()
        if provider == "auto":
            provider = "cuda" if "CUDAExecutionProvider" in available else "cpu"
        if provider == "cuda" and "CUDAExecutionProvider" not in available:
            raise RuntimeError("CUDA EP недоступен в этой сборке onnxruntime")
        if provider not in ("cuda", "cpu"):
            raise ValueError(f"Неизвестный провайдер {provider!r}: auto | cuda | cpu")

        opts = ort.SessionOptions()
        if threads > 0:
            opts.intra_op_num_threads = threads
        opts.log_severity_level = 3
        names = ["CUDAExecutionProvider", "CPUExecutionProvider"] if provider == "cuda" else ["CPUExecutionProvider"]
        self.session = ort.InferenceSession(Path(model_path).read_bytes(), sess_options=opts, providers=names)
        if provider == "cuda" and self.session.get_providers()[0] != "CUDAExecutionProvider":
            raise RuntimeError(f"Сессия встала не на CUDA: {self.session.get_providers()}")

        self.provider = provider
        self.name = provider
        self.input_name = self.session.get_inputs()[0].name
        shape = self.session.get_inputs()[0].shape
        self.seq_len = shape[1] if len(shape) > 1 and isinstance(shape[1], int) else None
        self.hidden = int(self.session.get_outputs()[0].shape[-1])

    def run(self, tokens: np.ndarray) -> np.ndarray:
        tokens = np.ascontiguousarray(tokens, dtype=np.int64)
        return self.session.run(None, {self.input_name: tokens})[0]

    def warmup(self, batches=(1, 8)) -> None:
        for b in batches:
            tokens = np.zeros((b, self.seq_len or 8), dtype=np.int64)
            self.run(tokens)


class FakeEngine:
    """Спит base_ms + per_item_ms × B и возвращает нули. Считает вызовы, чтобы проверять батчинг."""

    name = "fake"

    def __init__(self, seq_len: int = 8, hidden: int = 4, base_ms: float = 2.0, per_item_ms: float = 0.5):
        self.seq_len, self.hidden = seq_len, hidden
        self.base_ms, self.per_item_ms = base_ms, per_item_ms
        self.calls: list[int] = []

    def run(self, tokens: np.ndarray) -> np.ndarray:
        self.calls.append(len(tokens))
        time.sleep((self.base_ms + self.per_item_ms * len(tokens)) / 1000)
        return np.zeros((len(tokens), self.hidden), np.float32)

    def warmup(self, batches=(1,)) -> None:
        self.calls.clear()


def make_engine(model_path: Path | str | None, provider: str = "auto", threads: int = 0):
    """None или 'fake' — фейковый движок, иначе ONNX-файл."""
    if model_path in (None, "fake"):
        return FakeEngine()
    return OnnxEngine(model_path, provider, threads)
