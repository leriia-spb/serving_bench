"""Сервер с динамическим батчингом: собирает запросы в батч до max_batch, но первый не ждёт дольше max_delay."""

from __future__ import annotations

import asyncio
import threading
import time
from collections import deque
from concurrent.futures import Future

import numpy as np

from . import protocol as p
from .timers import FineTimers, SPIN_S

START_S = 60
JOIN_S = 30
FLUSH_S = 2.0


class BatchingServer:
    """Свой поток с event loop: читает кадры, копит очередь и по одному гоняет батчи через движок."""

    def __init__(self, engine, max_batch: int = 8, max_delay_ms: float = 5.0, max_queue: int = 1024,
                 host: str = "127.0.0.1", port: int = 0):
        if max_batch < 1 or max_queue < 1:
            raise ValueError("max_batch и max_queue должны быть положительными")
        self.engine = engine
        self.max_batch = max_batch
        self.max_delay = max_delay_ms / 1000
        self.max_queue = max_queue
        self.host, self.port = host, port
        self.loop: asyncio.AbstractEventLoop | None = None
        self._pending: deque[tuple] = deque()  # (токены, future ответа, время прихода)
        self._wakeup: asyncio.Future | None = None
        self._conns: dict[asyncio.Task, tuple[asyncio.Queue, asyncio.StreamWriter]] = {}
        self._server: asyncio.AbstractServer | None = None
        self._batcher: asyncio.Task | None = None
        self._drain_task: asyncio.Task | None = None
        self._thread: threading.Thread | None = None
        self._ready = threading.Event()
        self.stopped = threading.Event()
        self._error: BaseException | None = None
        self._closing = False
        self._reset_counters()

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.stop()

    def start(self):
        if self._thread is not None:
            raise RuntimeError("сервер уже запускался")
        self._thread = threading.Thread(target=self._run, name="batching-server", daemon=True)
        self._thread.start()
        if not self._ready.wait(START_S):
            raise RuntimeError(f"Сервер не поднялся за {START_S} с")
        if self._error:
            raise RuntimeError(f"Сервер не поднялся: {self._error}") from self._error
        return self

    def stop(self):
        thread = self._thread
        if thread is None or not thread.is_alive():
            return
        loop, server = self.loop, self._server
        if loop is not None and server is not None:
            try:
                loop.call_soon_threadsafe(self._shutdown)
            except RuntimeError:
                pass  # цикл уже закрылся, поток выходит сам
        thread.join(JOIN_S)

    def wait(self):
        if self._thread is not None:
            self._thread.join()

    def stats(self) -> dict:
        return self._in_loop(self._stats)

    def reset(self) -> None:
        self._in_loop(self._reset_counters)

    def _run(self):
        try:
            self.engine.warmup((1, self.max_batch))
            with FineTimers():
                loop = asyncio.new_event_loop()
                # часы цикла по умолчанию шагают по 15.6 мс (GetTickCount64): таймер срабатывает с такой же грубостью
                loop.time = time.perf_counter
                loop._clock_resolution = time.get_clock_info("perf_counter").resolution
                try:
                    loop.run_until_complete(self._main())
                finally:
                    loop.close()
        except BaseException as exc:
            self._error = exc
        finally:
            self._ready.set()
            self.stopped.set()

    async def _main(self):
        self.loop = asyncio.get_running_loop()
        self._server = await asyncio.start_server(self._handle, self.host, self.port)
        self.port = self._server.sockets[0].getsockname()[1]
        self._batcher = asyncio.create_task(self._batch_loop())
        self._ready.set()
        try:
            await self._server.serve_forever()
        finally:
            await self._start_drain()

    def _shutdown(self):
        """Остановка: закрывает слушающий сокет и сразу запускает разбор соединений."""
        self._closing = True
        self._server.close()
        self._start_drain()

    def _start_drain(self) -> asyncio.Task:
        # с Python 3.12 serve_forever() после close() ждёт, пока закроются соединения, поэтому _drain нельзя
        # оставлять на после него: он запускается здесь же, повторный вызов возвращает ту же задачу
        if self._drain_task is None:
            self._drain_task = self.loop.create_task(self._drain())
        return self._drain_task

    async def _batch_loop(self):
        while True:
            item = await self._next(None)
            if item is None:
                break
            batch = [item]
            deadline = item[2] + self.max_delay
            while len(batch) < self.max_batch:
                item = await self._next(deadline)
                if item is None:
                    break
                batch.append(item)
            await self._run_batch(batch)
            if self._closing:
                break
        while self._pending:
            self._pending.popleft()[1].set_result(p.error_reply(p.SHUTTING_DOWN, "сервер останавливается"))
            self._n_rejected += 1

    async def _next(self, deadline: float | None):
        """Первый запрос из очереди; с дедлайном — None, если до него никого не прислали."""
        self._wakeup = self.loop.create_future()
        while not self._pending:
            if self._closing:
                return None
            rest = None if deadline is None else deadline - time.perf_counter()
            if rest is not None and rest <= 0:
                return None
            if rest is not None and rest <= SPIN_S:
                await asyncio.sleep(0)
            else:
                # спим до дедлайна минус 1.5 мс, остаток поллингом: sleep и таймеры asyncio просыпаются с опозданием
                await asyncio.wait({self._wakeup}, timeout=None if rest is None else rest - SPIN_S)
        self._wakeup = None
        return self._pending.popleft()

    def _wake(self):
        if self._wakeup is not None and not self._wakeup.done():
            self._wakeup.set_result(None)

    def _infer(self, tokens: np.ndarray):
        t0 = time.perf_counter()
        rows = self.engine.run(tokens)
        return rows, time.perf_counter() - t0

    async def _run_batch(self, batch: list):
        t0 = time.perf_counter()
        size = len(batch)
        try:
            tokens = np.stack([item[0] for item in batch])
            rows, infer_s = await self.loop.run_in_executor(None, self._infer, tokens)
            infer_us = int(infer_s * 1e6)
            bodies = [p.infer_reply(int((t0 - item[2]) * 1e6), infer_us, size, rows[i]) for i, item in enumerate(batch)]
        except Exception as exc:
            bodies = [p.error_reply(p.BAD_REQUEST, f"движок: {exc}")] * size
        for item, body in zip(batch, bodies):
            item[1].set_result(body)
        if bodies[0][0] != p.ERROR:
            self._n_ok += size
            self._sizes.append(size)
            self._infer_times.append(infer_s)
            self._queue_waits.extend(t0 - item[2] for item in batch)

    def _bad(self, fut: asyncio.Future, message: str) -> asyncio.Future:
        self._n_bad += 1
        fut.set_result(p.error_reply(p.BAD_REQUEST, message))
        return fut

    def _submit(self, body: bytes) -> asyncio.Future:
        """Разбирает один кадр и возвращает future с ответом, даже если ответ готов сразу."""
        fut = self.loop.create_future()
        if not body:
            return self._bad(fut, "пустой кадр")
        try:
            op, tokens = p.parse_request(body)
        except p.ProtocolError as exc:
            return self._bad(fut, str(exc))
        if op == p.INFER:
            if self._closing:
                fut.set_result(p.error_reply(p.SHUTTING_DOWN, "сервер останавливается"))
                self._n_rejected += 1
            elif self.engine.seq_len is not None and len(tokens) != self.engine.seq_len:
                return self._bad(fut, f"нужно {self.engine.seq_len} токенов, пришло {len(tokens)}")
            elif len(self._pending) >= self.max_queue:
                fut.set_result(p.error_reply(p.OVERLOADED, "очередь переполнена"))
                self._n_rejected += 1
            else:
                self._pending.append((tokens, fut, time.perf_counter()))
                self._wake()
        elif op == p.STATS:
            fut.set_result(p.encode_stats(self._stats()))
        elif op == p.RESET:
            self._reset_counters()
            fut.set_result(bytes([p.OK]))
        elif op == p.STOP:
            fut.set_result(bytes([p.STOPPED]))
            self._shutdown()
        else:
            return self._bad(fut, f"неизвестный op {op}")
        return fut

    async def _handle(self, reader, writer):
        # запросы читаем не дожидаясь ответов (pipelining), иначе клиент упирается в RTT
        task = asyncio.current_task()
        out: asyncio.Queue = asyncio.Queue()
        self._conns[task] = (out, writer)
        sender = asyncio.create_task(self._send(writer, out))
        try:
            while (body := await p.aread_frame(reader)) is not None:
                await out.put(self._submit(body))
        except p.ProtocolError as exc:
            # кадр битый на уровне потока байт, дальше читать бессмысленно: сообщаем и закрываем
            out.put_nowait(self._bad(self.loop.create_future(), str(exc)))
        except (ConnectionError, OSError):
            pass
        finally:
            out.put_nowait(None)
            try:
                await asyncio.wait_for(sender, timeout=FLUSH_S)
            except asyncio.TimeoutError:
                sender.cancel()
                writer.transport.abort()
            finally:
                self._conns.pop(task, None)

    async def _send(self, writer, out: asyncio.Queue):
        while (fut := await out.get()) is not None:
            writer.write(p.frame(await fut))
            try:
                await writer.drain()
            except (ConnectionError, OSError):
                break
        await self._flush(writer)
        writer.close()

    async def _flush(self, writer):
        """Ждёт, пока опустеет буфер отправки: drain() возвращается раньше, а close() с недописанными данными
        на Proactor'е надолго оставляет сокет в состоянии closing, если запись потом сорвётся."""
        deadline = time.perf_counter() + FLUSH_S
        while writer.transport.get_write_buffer_size() and time.perf_counter() < deadline:
            try:
                await writer.drain()
            except (ConnectionError, OSError):
                return
            await asyncio.sleep(0)

    async def _drain(self):
        self._closing = True
        self._wake()
        await self._batcher
        # ответы на лету готовы: отправители дописывают своё и закрывают сокеты, читатели просыпаются по EOF
        conns = dict(self._conns)
        for out, _ in conns.values():
            out.put_nowait(None)
        handlers = list(conns)
        if handlers:
            await asyncio.wait(handlers, timeout=FLUSH_S)
            for task in handlers:
                task.cancel()
                conns[task][1].transport.abort()
            await asyncio.gather(*handlers, return_exceptions=True)

    def _reset_counters(self):
        self._n_ok = self._n_rejected = self._n_bad = 0
        self._sizes: list[int] = []
        self._infer_times: list[float] = []
        self._queue_waits: list[float] = []
        self._t_reset = time.perf_counter()

    def _stats(self) -> dict:
        def pct(values, q):
            return round(float(np.percentile(values, q) * 1000), 3) if len(values) else None

        queue_ms = np.asarray(self._queue_waits)
        infer_ms = np.asarray(self._infer_times)
        wall = time.perf_counter() - self._t_reset
        return {
            "requests": self._n_ok, "rejected": self._n_rejected, "bad": self._n_bad,
            "batches": len(self._sizes),
            "batch_mean": round(float(np.mean(self._sizes)), 2) if self._sizes else None,
            "batch_max": max(self._sizes) if self._sizes else None,
            "queue_ms_p50": pct(queue_ms, 50), "queue_ms_p95": pct(queue_ms, 95), "queue_ms_p99": pct(queue_ms, 99),
            "infer_ms_p50": pct(infer_ms, 50), "infer_ms_p95": pct(infer_ms, 95), "infer_ms_p99": pct(infer_ms, 99),
            "busy_frac": round(sum(self._infer_times) / wall, 4) if wall > 0 else None,
            "wall_s": round(wall, 3),
        }

    def _in_loop(self, fn):
        loop = self.loop
        if loop is None or loop.is_closed():
            raise RuntimeError("Сервер не запущен")
        fut = Future()

        def call():
            try:
                fut.set_result(fn())
            except Exception as exc:
                fut.set_exception(exc)

        loop.call_soon_threadsafe(call)
        return fut.result(timeout=10)


def serve(engine, max_batch: int = 8, max_delay_ms: float = 5.0, max_queue: int = 1024,
          host: str = "127.0.0.1", port: int = 7000) -> None:
    """Блокирует поток до STOP по сети или Ctrl+C."""
    with BatchingServer(engine, max_batch, max_delay_ms, max_queue, host, port) as srv:
        print(f"Слушаю {srv.host}:{srv.port}  батч ≤ {max_batch}  окно {max_delay_ms:g} мс  движок {engine.name}",
              flush=True)
        try:
            # не join(): под Windows он не просыпается по Ctrl+C, а wait с таймаутом выходит каждые 200 мс
            while not srv.stopped.wait(0.2):
                pass
        except KeyboardInterrupt:
            print("Останавливаюсь", flush=True)
    print("Остановлен", flush=True)
