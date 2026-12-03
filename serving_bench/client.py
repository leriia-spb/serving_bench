"""Клиент: разовые запросы к серверу и генератор нагрузки с открытым циклом."""

from __future__ import annotations

import selectors
import socket
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass

import numpy as np

from . import protocol as p
from .metrics import summarize
from .timers import FineTimers, sleep_until
from .workload import arrival_times

HOST = "127.0.0.1"
GRACE_S = 2.0
IO_TIMEOUT_S = 10.0
NO_REPLY = -1  # ключ в error_codes для запросов, на которые ничего не пришло
# отправитель последние полторы миллисекунды перед кадром крутится в питоновском цикле и держит GIL;
# приёмник получит его не раньше переключателя, поэтому на время прогона он становится частым
SWITCH_S = 0.0005


@dataclass
class LoadResult:
    latency_ms: np.ndarray
    queue_ms: np.ndarray
    infer_ms: np.ndarray
    batch: np.ndarray
    t_ms: np.ndarray
    errors: int
    error_codes: dict[int, int]
    sent: int
    duration_s: float
    gpu: dict

    @property
    def ok(self) -> int:
        return len(self.latency_ms)

    @property
    def achieved_rps(self) -> float:
        return self.sent / self.duration_s if self.duration_s else 0.0

    def summary(self) -> dict:
        """Плоская строка для CSV; ключи всегда одни, чтобы таблица была прямоугольной."""
        lat, queue, infer = summarize(self.latency_ms), summarize(self.queue_ms), summarize(self.infer_ms)
        util = self.gpu.get("util_mean")
        per_req = None
        if util is not None and self.ok:
            per_req = round(util / 100 * self.duration_s * 1000 / self.ok, 3)
        return {
            "sent": self.sent, "ok": self.ok, "errors": self.errors, "achieved_rps": round(self.achieved_rps, 2),
            "p50_ms": lat["p50_ms"], "p95_ms": lat["p95_ms"], "p99_ms": lat["p99_ms"], "max_ms": lat["max_ms"],
            "mean_ms": lat["mean_ms"],
            "queue_p50_ms": queue["p50_ms"], "queue_p95_ms": queue["p95_ms"], "queue_p99_ms": queue["p99_ms"],
            "infer_p50_ms": infer["p50_ms"], "infer_p95_ms": infer["p95_ms"], "infer_p99_ms": infer["p99_ms"],
            "batch_mean": round(float(self.batch.mean()), 2) if self.ok else None,
            "gpu_util": util, "gpu_util_p95": self.gpu.get("util_p95"), "gpu_mem_mb": self.gpu.get("mem_used_mb_max"),
            "gpu_power_w": self.gpu.get("power_w_mean"), "gpu_ms_per_req": per_req,
        }


class _Conn:
    """Соединение с готовым кадром, парсером и очередью летящих запросов (номер, момент отправки)."""

    def __init__(self, sock: socket.socket, frame: bytes):
        self.sock = sock
        self.frame = frame
        self.parser = p.FrameParser()
        self.pending: deque[tuple[int, float]] = deque()
        self.alive = True


def _ask(port: int, body: bytes, host: str = HOST) -> bytes | None:
    with socket.create_connection((host, port), timeout=IO_TIMEOUT_S) as sock:
        sock.sendall(p.frame(body))
        return p.recv_frame(sock)


def fetch_stats(port, host: str = HOST) -> dict:
    return p.parse_stats(_ask(port, p.stats_request(), host))


def reset_stats(port, host: str = HOST) -> bool:
    return _ask(port, p.control(p.RESET), host) == bytes([p.OK])


def stop_server(port, host: str = HOST) -> bool:
    return _ask(port, p.control(p.STOP), host) == bytes([p.STOPPED])


def send_request(port, tokens, host: str = HOST) -> p.Reply:
    return p.parse_reply(_ask(port, p.infer_request(tokens), host))


def _connect(port: int, tokens: np.ndarray) -> _Conn:
    sock = socket.create_connection((HOST, port), timeout=IO_TIMEOUT_S)
    # без Nagle: второй кадр в конвейере не должен ждать ACK первого, иначе расписание поплывёт
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    return _Conn(sock, p.frame(p.infer_request(tokens)))


def _pending(links: list[_Conn]) -> int:
    return sum(len(c.pending) for c in links)


def run_load(port, rps, duration_s, profile="poisson", conns=8, seq_len=128, vocab=30522,
             seed=0, gpu=None, **profile_params) -> LoadResult:
    """Гонит нагрузку по расписанию duration_s секунд. port — один порт или список реплик: соединения раздаются им
    по кругу, поэтому для ровного деления conns стоит делать кратным числу реплик."""
    ports = [int(x) for x in port] if isinstance(port, (list, tuple)) else [int(port)]
    if conns < 1:
        raise ValueError("conns должен быть положительным")
    schedule = arrival_times(rps, duration_s, profile, seed, **profile_params)
    n = len(schedule)
    rng = np.random.default_rng(seed)
    links = []
    for i in range(conns):
        try:
            links.append(_connect(ports[i % len(ports)], rng.integers(0, vocab, seq_len)))
        except OSError:
            for conn in links:
                conn.sock.close()
            raise

    lat = np.full(n, np.nan)
    queue = np.full(n, np.nan)
    infer = np.full(n, np.nan)
    batch = np.zeros(n, dtype=np.int64)
    t_ms = np.full(n, np.nan)
    good = np.zeros(n, dtype=bool)
    codes: dict[int, int] = {}
    sent = 0
    origin: list[float] = []
    began, done = threading.Event(), threading.Event()

    def fail_pending(conn: _Conn) -> None:
        while conn.pending:
            conn.pending.popleft()
            codes[NO_REPLY] = codes.get(NO_REPLY, 0) + 1

    def send_loop() -> None:
        nonlocal sent
        live = list(links)
        try:
            origin.append(time.perf_counter())
            began.set()
            for i, t in enumerate(schedule):
                sleep_until(origin[0] + t)
                conn = live[i % len(live)]
                # метку ставим до sendall: ответ не может прийти раньше, чем сервер увидит кадр
                conn.pending.append((i, time.perf_counter()))
                sent += 1
                try:
                    conn.sock.sendall(conn.frame)
                except OSError:
                    conn.alive = False
                if not conn.alive:
                    live.remove(conn)
                    if not live:
                        break
        finally:
            done.set()

    def recv_loop() -> None:
        sel = selectors.DefaultSelector()
        for conn in links:
            sel.register(conn.sock, selectors.EVENT_READ, conn)
        try:
            began.wait(IO_TIMEOUT_S)
            if not origin:
                return
            deadline = origin[0] + duration_s + GRACE_S
            while True:
                if (done.is_set() and not _pending(links)) or time.perf_counter() >= deadline:
                    break
                for key, _ in sel.select(min(0.05, max(0.0, deadline - time.perf_counter()))):
                    conn = key.data
                    now = time.perf_counter()
                    try:
                        data = conn.sock.recv(1 << 16)
                        if data:
                            conn.parser.feed(data)
                            while (body := conn.parser.pop()) is not None:
                                seq, t_sent = conn.pending.popleft()
                                reply = p.parse_reply(body)
                                if reply.ok:
                                    good[seq] = True
                                    t_ms[seq] = (t_sent - origin[0]) * 1000
                                    lat[seq] = (now - t_sent) * 1000
                                    queue[seq] = reply.queue_us / 1000
                                    infer[seq] = reply.infer_us / 1000
                                    batch[seq] = reply.batch
                                else:
                                    codes[reply.code] = codes.get(reply.code, 0) + 1
                            continue
                    except (OSError, p.ProtocolError):
                        pass
                    # закрыто или мусор в потоке: всё, что летело по соединению, остаётся без ответа
                    conn.alive = False
                    sel.unregister(conn.sock)
                    fail_pending(conn)
        finally:
            sel.close()

    old_switch = sys.getswitchinterval()
    sys.setswitchinterval(SWITCH_S)
    if gpu is not None:
        gpu.start()
    try:
        with FineTimers():
            receiver = threading.Thread(target=recv_loop, daemon=True)
            sender = threading.Thread(target=send_loop, daemon=True)
            receiver.start()
            sender.start()
            sender.join()
            receiver.join()
    finally:
        sys.setswitchinterval(old_switch)
        if gpu is not None:
            gpu.stop()
        for conn in links:
            conn.sock.close()

    for conn in links:
        fail_pending(conn)
    if sent < n:  # соединения кончились раньше расписания: неотправленное тоже ошибки
        codes[NO_REPLY] = codes.get(NO_REPLY, 0) + n - sent
    return LoadResult(latency_ms=lat[good], queue_ms=queue[good], infer_ms=infer[good], batch=batch[good],
                      t_ms=t_ms[good], errors=sum(codes.values()), error_codes=codes, sent=sent,
                      duration_s=duration_s, gpu=gpu.result() if gpu is not None else {})


def client_overhead(port, rps=500, duration_s=2.0, seq_len=8) -> dict:
    """Шум клиента и транспорта: RTT к серверу на мгновенном движке — FakeEngine(base_ms=0, per_item_ms=0), max_batch=1.
    В одном процессе с сервером держится только до ~200 rps: дальше поллинг отправителя съедает GIL."""
    res = run_load(port, rps, duration_s, seq_len=seq_len)
    s = res.summary()
    return {"rps": rps, "sent": res.sent, "errors": res.errors,
            "p50_ms": s["p50_ms"], "p95_ms": s["p95_ms"], "p99_ms": s["p99_ms"]}
