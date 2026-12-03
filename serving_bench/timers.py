"""Таймеры Windows: без timeBeginPeriod сон длится не меньше 15.6 мс, а с ним всё равно просыпается
с точностью около миллисекунды."""

from __future__ import annotations

import ctypes
import sys
import time

SPIN_S = 0.0015


class FineTimers:
    """Внутри блока системный таймер тикает миллисекундами."""

    def __enter__(self):
        if sys.platform == "win32":
            ctypes.windll.winmm.timeBeginPeriod(1)
        return self

    def __exit__(self, *exc):
        if sys.platform == "win32":
            ctypes.windll.winmm.timeEndPeriod(1)


def sleep_until(deadline: float, spin: float = SPIN_S) -> None:
    """Спит до дедлайна perf_counter; последний кусок ждёт поллингом, потому что sleep точнее миллисекунды не умеет."""
    rest = deadline - time.perf_counter()
    if rest > spin:
        time.sleep(rest - spin)
    while time.perf_counter() < deadline:
        pass
