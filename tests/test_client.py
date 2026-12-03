from __future__ import annotations

import numpy as np
import pytest

from serving_bench import client, protocol as p
from serving_bench.engine import FakeEngine
from serving_bench.server import BatchingServer


@pytest.fixture
def make_server():
    servers = []

    def start(engine=None, **kw):
        srv = BatchingServer(engine or FakeEngine(seq_len=8), **kw).start()
        servers.append(srv)
        return srv

    yield start
    for srv in servers:
        srv.stop()


def test_run_load_basic(make_server):
    srv = make_server(FakeEngine(seq_len=8, base_ms=2))
    res = client.run_load(srv.port, 200, 1.0, seq_len=8)
    assert abs(res.sent - 200) <= 30
    assert res.sent == len(res.t_ms) + res.errors
    assert res.errors == 0 and res.error_codes == {}
    assert len(res.latency_ms) == len(res.queue_ms) == len(res.infer_ms) == len(res.batch) == len(res.t_ms)
    assert (res.batch >= 1).all()
    assert (np.diff(res.t_ms) >= 0).all() and res.t_ms.max() < 1000
    assert 0 < np.percentile(res.latency_ms, 50) < 50
    assert res.ok == res.sent and res.achieved_rps == pytest.approx(res.sent, rel=0.01)
    assert res.gpu == {}


def test_run_load_over_two_replicas(make_server):
    a = make_server(FakeEngine(seq_len=8, base_ms=1))
    b = make_server(FakeEngine(seq_len=8, base_ms=1))
    res = client.run_load([a.port, b.port], 200, 1.0, seq_len=8)
    assert res.errors == 0
    got_a, got_b = a.stats()["requests"], b.stats()["requests"]
    assert got_a + got_b == res.sent
    assert abs(got_a - got_b) <= 1


def test_run_load_overload_is_counted(make_server):
    srv = make_server(FakeEngine(seq_len=8, base_ms=50), max_batch=1, max_queue=2)
    res = client.run_load(srv.port, 400, 0.3, seq_len=8)
    assert res.errors > 0
    assert p.OVERLOADED in res.error_codes
    assert res.errors == sum(res.error_codes.values())
    assert res.errors + res.ok == res.sent


def test_summary_has_fixed_keys(make_server):
    srv = make_server(FakeEngine(seq_len=8, base_ms=2))
    row = client.run_load(srv.port, 100, 0.3, seq_len=8).summary()
    assert list(row) == ["sent", "ok", "errors", "achieved_rps", "p50_ms", "p95_ms", "p99_ms", "max_ms", "mean_ms",
                         "queue_p50_ms", "queue_p95_ms", "queue_p99_ms", "infer_p50_ms", "infer_p95_ms",
                         "infer_p99_ms", "batch_mean", "gpu_util", "gpu_util_p95", "gpu_mem_mb", "gpu_power_w",
                         "gpu_ms_per_req"]
    assert all(v is not None for k, v in row.items() if not k.startswith("gpu_"))
    empty = client.LoadResult(*(np.zeros(0) for _ in range(5)), 0, {}, 0, 1.0, {}).summary()
    assert all(v is None for k, v in empty.items() if k not in ("sent", "ok", "errors", "achieved_rps"))
    fake_gpu = client.LoadResult(np.ones(4), np.ones(4), np.ones(4), np.ones(4), np.ones(4), 0, {}, 4, 2.0,
                                 {"util_mean": 50.0}).summary()
    assert fake_gpu["gpu_ms_per_req"] == pytest.approx(250.0)


def test_helpers_talk_to_server(make_server):
    srv = make_server()
    assert client.fetch_stats(srv.port)["requests"] == 0
    reply = client.send_request(srv.port, np.arange(8))
    assert reply.ok and reply.batch == 1
    assert client.fetch_stats(srv.port)["requests"] == 1
    assert client.reset_stats(srv.port) is True
    assert client.fetch_stats(srv.port)["requests"] == 0
    assert client.send_request(srv.port, np.arange(3)).ok is False
    assert client.stop_server(srv.port) is True
    srv._thread.join(5)
    assert not srv._thread.is_alive()


def test_client_overhead(make_server):
    srv = make_server(FakeEngine(seq_len=8, base_ms=0, per_item_ms=0), max_batch=1)
    got = client.client_overhead(srv.port, rps=100, duration_s=1.0)
    assert got["errors"] == 0
    assert got["p50_ms"] < 2
