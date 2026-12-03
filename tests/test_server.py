"""Сервер батчинга через настоящий TCP: окна, перегрузка, остановка, разрывы, настоящий ONNX."""

from __future__ import annotations

import socket
import struct
import time

import numpy as np
import pytest

from serving_bench import protocol as p
from serving_bench.engine import FakeEngine, OnnxEngine
from serving_bench.model import write_tiny_model
from serving_bench.server import BatchingServer

TOKENS = np.arange(8, dtype=np.int64)
sockets: list[socket.socket] = []


class FlakyEngine(FakeEngine):
    """Первые failures вызовов падают, дальше как обычный фейковый."""

    def __init__(self, failures: int = 1, **params):
        super().__init__(**params)
        self.failures = failures

    def run(self, tokens: np.ndarray) -> np.ndarray:
        self.calls.append(len(tokens))
        if len(self.calls) <= self.failures:
            raise RuntimeError("весов нет")
        return super().run(tokens)


def connect(port: int) -> tuple[socket.socket, p.FrameParser]:
    sock = socket.create_connection(("127.0.0.1", port), timeout=10)
    sockets.append(sock)
    return sock, p.FrameParser()


def call(sock, parser, body: bytes) -> bytes:
    sock.sendall(p.frame(body))
    return p.recv_frame(sock, parser)


def ask(sock, parser, body: bytes) -> p.Reply:
    return p.parse_reply(call(sock, parser, body))


def burst(sock, parser, count: int) -> list[p.Reply]:
    """count запросов одной записью (pipelining), ответы в том же порядке."""
    sock.sendall(b"".join(p.frame(p.infer_request(TOKENS)) for _ in range(count)))
    return [p.parse_reply(p.recv_frame(sock, parser)) for _ in range(count)]


def wait_until(cond, timeout: float = 5.0) -> bool:
    deadline = time.perf_counter() + timeout
    while time.perf_counter() < deadline and not cond():
        time.sleep(0.01)
    return cond()


def finished(srv: BatchingServer, timeout: float = 5.0) -> bool:
    srv._thread.join(timeout)
    return not srv._thread.is_alive()


@pytest.fixture(autouse=True)
def close_sockets():
    yield
    while sockets:
        sockets.pop().close()


@pytest.fixture
def make_server():
    started = []

    def make(engine, **params) -> BatchingServer:
        srv = BatchingServer(engine, **params).start()
        started.append(srv)
        return srv

    yield make
    for srv in started:
        srv.stop()


def test_single_request_waits_the_window(make_server):
    engine = FakeEngine()
    srv = make_server(engine, max_batch=8, max_delay_ms=20)
    sock, parser = connect(srv.port)
    queue, infer = [], []
    for _ in range(5):
        reply = ask(sock, parser, p.infer_request(TOKENS))
        assert reply.ok and reply.batch == 1 and len(reply.row) == engine.hidden
        queue.append(reply.queue_us / 1000)
        infer.append(reply.infer_us / 1000)
    assert engine.calls == [1] * 5
    # берём минимум из нескольких попыток: под нагрузкой всё просыпается позже, но не раньше
    assert 15 <= min(queue) <= 30
    expected = engine.base_ms + engine.per_item_ms
    assert abs(min(infer) - expected) <= 3


def test_burst_forms_batches_up_to_max_batch(make_server):
    engine = FakeEngine()
    srv = make_server(engine, max_batch=4, max_delay_ms=20)
    sock, parser = connect(srv.port)
    replies = burst(sock, parser, 6)
    assert all(r.ok for r in replies)
    assert engine.calls == [4, 2]
    assert [r.batch for r in replies] == [4, 4, 4, 4, 2, 2]
    # первые четыре заполнили батч и ушли сразу, двоим пришлось ждать своё окно
    assert min(r.queue_us for r in replies[4:]) > 15_000


def test_full_batch_does_not_wait_for_window(make_server):
    with BatchingServer(FakeEngine(), max_batch=1, max_delay_ms=1000) as srv:
        sock, parser = connect(srv.port)
        reply = ask(sock, parser, p.infer_request(TOKENS))
    assert reply.ok and reply.batch == 1
    assert reply.queue_us < 15_000


def test_zero_window_slow_engine(make_server):
    engine = FakeEngine(base_ms=30, per_item_ms=0)
    srv = make_server(engine, max_batch=8, max_delay_ms=0)
    sock, parser = connect(srv.port)
    replies = burst(sock, parser, 10)
    assert all(r.ok for r in replies)
    assert all(r.batch <= 8 for r in replies)
    assert sum(engine.calls) == 10 and max(engine.calls) <= 8


def test_stats_frame_and_reset(make_server):
    srv = make_server(FakeEngine(), max_batch=8, max_delay_ms=5)
    sock, parser = connect(srv.port)
    assert all(r.ok for r in burst(sock, parser, 3))
    stats = p.parse_stats(call(sock, parser, p.stats_request()))
    assert stats["requests"] == 3 and stats["batches"] == 1
    assert stats["batch_mean"] == 3.0 and stats["batch_max"] == 3
    local = srv.stats()
    assert all(local[k] == stats[k] for k in ("requests", "rejected", "bad", "batches", "batch_mean", "batch_max"))
    assert call(sock, parser, p.control(p.RESET)) == bytes([p.OK])
    stats = p.parse_stats(call(sock, parser, p.stats_request()))
    assert stats["requests"] == 0 and stats["batches"] == 0
    assert stats["batch_mean"] is None and stats["queue_ms_p50"] is None


def test_reset_from_code(make_server):
    srv = make_server(FakeEngine(), max_batch=8, max_delay_ms=5)
    sock, parser = connect(srv.port)
    assert ask(sock, parser, p.infer_request(TOKENS)).ok
    assert srv.stats()["requests"] == 1
    srv.reset()
    assert srv.stats()["requests"] == 0 and srv.stats()["batches"] == 0


def test_bad_request_keeps_connection_alive(make_server):
    srv = make_server(FakeEngine(), max_batch=4, max_delay_ms=5)
    sock, parser = connect(srv.port)
    reply = ask(sock, parser, p.infer_request(np.arange(5, dtype=np.int64)))
    assert not reply.ok and reply.code == p.BAD_REQUEST
    assert "8" in reply.message
    assert not ask(sock, parser, bytes([0x7F])).ok
    assert not ask(sock, parser, b"").ok
    assert ask(sock, parser, p.infer_request(TOKENS)).ok
    assert srv.stats()["bad"] == 3 and srv.stats()["requests"] == 1


def test_truncated_frame_gets_error_then_eof(make_server):
    srv = make_server(FakeEngine(), max_batch=4, max_delay_ms=5)
    sock, parser = connect(srv.port)
    sock.sendall(struct.pack("<I", 10) + b"abc")
    sock.shutdown(socket.SHUT_WR)
    reply = p.parse_reply(p.recv_frame(sock, parser))
    assert not reply.ok and reply.code == p.BAD_REQUEST
    assert p.recv_frame(sock, parser) is None


def test_oversized_frame_gets_error_then_eof(make_server):
    srv = make_server(FakeEngine(), max_batch=4, max_delay_ms=5)
    sock, parser = connect(srv.port)
    sock.sendall(struct.pack("<I", p.MAX_FRAME + 1))
    reply = p.parse_reply(p.recv_frame(sock, parser))
    assert not reply.ok and reply.code == p.BAD_REQUEST
    assert p.recv_frame(sock, parser) is None


def test_queue_overflow_rejects_with_overloaded(make_server):
    engine = FakeEngine(base_ms=60, per_item_ms=0)
    srv = make_server(engine, max_batch=1, max_delay_ms=0, max_queue=2)
    sock, parser = connect(srv.port)
    # первый запрос должен успеть уйти в движок, тогда в очереди остаётся место ровно для двух
    assert ask(sock, parser, p.infer_request(TOKENS)).ok
    replies = burst(sock, parser, 4)
    assert [r.code for r in replies] == [0, 0, p.OVERLOADED, p.OVERLOADED]
    assert srv.stats()["requests"] == 3 and srv.stats()["rejected"] == 2


def test_stop_over_network(make_server):
    srv = make_server(FakeEngine(), max_batch=4, max_delay_ms=5)
    sock, parser = connect(srv.port)
    other, _ = connect(srv.port)
    assert ask(sock, parser, p.infer_request(TOKENS)).ok
    assert call(sock, parser, p.control(p.STOP)) == bytes([p.STOPPED])
    assert p.recv_frame(sock, parser) is None
    assert other.recv(1) == b""
    assert finished(srv)
    with pytest.raises(RuntimeError):
        srv.stats()


def test_stop_from_another_thread(make_server):
    srv = make_server(FakeEngine(base_ms=200, per_item_ms=0), max_batch=4, max_delay_ms=5)
    sock, parser = connect(srv.port)
    sock.sendall(p.frame(p.infer_request(TOKENS)))
    time.sleep(0.03)
    t0 = time.perf_counter()
    srv.stop()
    assert finished(srv, timeout=0.1)
    assert time.perf_counter() - t0 < 5


def test_dropped_client_does_not_block_others(make_server):
    srv = make_server(FakeEngine(base_ms=5), max_batch=8, max_delay_ms=30)
    dropped = socket.create_connection(("127.0.0.1", srv.port), timeout=10)
    dropped.sendall(b"".join(p.frame(p.infer_request(TOKENS)) for _ in range(6)))
    dropped.close()
    sock, parser = connect(srv.port)
    reply = ask(sock, parser, p.infer_request(TOKENS))
    assert reply.ok and reply.batch == 7
    assert srv.stats()["requests"] == 7
    sock.close()
    assert wait_until(lambda: not srv._conns)


def test_engine_exception_fails_whole_batch(make_server):
    engine = FlakyEngine()
    srv = make_server(engine, max_batch=8, max_delay_ms=20)
    sock, parser = connect(srv.port)
    replies = burst(sock, parser, 3)
    assert [r.code for r in replies] == [p.BAD_REQUEST] * 3
    assert all("весов нет" in r.message for r in replies)
    assert ask(sock, parser, p.infer_request(TOKENS)).ok
    assert srv.stats()["requests"] == 1 and srv.stats()["batches"] == 1


def test_two_servers_in_one_process(make_server):
    first = make_server(FakeEngine(base_ms=3), max_delay_ms=5)
    second = make_server(FakeEngine(base_ms=3, hidden=2), max_delay_ms=5)
    assert first.port != second.port
    a, pa = connect(first.port)
    b, pb = connect(second.port)
    assert len(ask(a, pa, p.infer_request(TOKENS)).row) == 4
    assert len(ask(b, pb, p.infer_request(TOKENS)).row) == 2
    assert len(ask(a, pa, p.infer_request(TOKENS)).row) == 4
    assert first.stats()["requests"] == 2 and second.stats()["requests"] == 1


def test_busy_port_fails_fast():
    blocker = socket.create_server(("127.0.0.1", 0))
    srv = BatchingServer(FakeEngine(), port=blocker.getsockname()[1])
    try:
        with pytest.raises(RuntimeError) as info:
            srv.start()
        assert "не поднялся" in str(info.value)
        assert finished(srv)
    finally:
        blocker.close()


def test_real_onnx_engine_end_to_end(make_server, tmp_path):
    engine = OnnxEngine(write_tiny_model(tmp_path / "tiny.onnx"), "cpu")
    assert engine.seq_len == 8 and engine.hidden == 4
    srv = make_server(engine, max_batch=4, max_delay_ms=20)
    sock, parser = connect(srv.port)
    replies = burst(sock, parser, 4)
    assert all(r.ok and r.batch == 4 for r in replies)
    for reply in replies:
        assert len(reply.row) == 4
        assert np.isfinite(reply.row).all()
    assert all(r.infer_us > 0 for r in replies)


def test_serve_returns_on_keyboard_interrupt(monkeypatch, capsys):
    # KeyboardInterrupt приходит в главный поток, когда тот ждёт сервер: serve() должен выйти и погасить поток
    import _thread
    import threading

    from serving_bench import server as server_module

    original_start = server_module.BatchingServer.start

    def start(srv):
        original_start(srv)
        threading.Timer(0.3, _thread.interrupt_main).start()
        return srv

    monkeypatch.setattr(server_module.BatchingServer, "start", start)
    blocker = socket.create_server(("127.0.0.1", 0))
    port = blocker.getsockname()[1]
    blocker.close()
    t0 = time.perf_counter()
    server_module.serve(FakeEngine(), max_batch=2, max_delay_ms=5, port=port)
    assert time.perf_counter() - t0 < 5
    assert "Останавливаюсь" in capsys.readouterr().out
