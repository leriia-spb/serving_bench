from __future__ import annotations

import asyncio
import socket

import numpy as np
import pytest

from serving_bench import protocol as p


def test_infer_roundtrip():
    tokens = np.array([5, 0, 99, 7, 1, 2, 3, 4], dtype=np.int64)
    body = p.infer_request(tokens)
    op, got = p.parse_request(body)
    assert op == p.INFER
    np.testing.assert_array_equal(got, tokens)
    assert got.dtype == np.int64


def test_reply_roundtrip():
    row = np.array([0.25, -1, 3.5, 0], dtype=np.float32)
    reply = p.parse_reply(p.infer_reply(1200, 3400, 8, row))
    assert reply.ok and reply.queue_us == 1200 and reply.infer_us == 3400 and reply.batch == 8
    np.testing.assert_array_equal(reply.row, row)


def test_error_reply():
    reply = p.parse_reply(p.error_reply(p.OVERLOADED, "очередь переполнена"))
    assert not reply.ok and reply.code == p.OVERLOADED and reply.message == "очередь переполнена"


def test_stats_roundtrip():
    stats = {"requests": 10, "batch_hist": {"1": 4, "8": 1}}
    assert p.parse_stats(p.encode_stats(stats)) == stats


def test_frame_adds_length():
    assert p.frame(b"\x81abc") == b"\x04\x00\x00\x00\x81abc"


def test_control_rejects_infer():
    assert p.control(p.RESET) == b"\x03"
    with pytest.raises(ValueError):
        p.control(p.INFER)


def test_parser_handles_fragments_and_several_frames():
    parser = p.FrameParser()
    wire = p.frame(b"ab") + p.frame(b"cde") + p.frame(b"")
    for chunk in (wire[:3], wire[3:5], wire[5:9], wire[9:]):
        parser.feed(chunk)
    assert [parser.pop() for _ in range(4)] == [b"ab", b"cde", b"", None]
    assert not parser.pending


def test_parser_rejects_oversized_frame():
    parser = p.FrameParser()
    with pytest.raises(p.ProtocolError):
        parser.feed((p.MAX_FRAME + 1).to_bytes(4, "little"))


def test_bad_request_payload():
    with pytest.raises(p.ProtocolError):
        p.parse_request(bytes([p.INFER, 1, 2, 3]))


def test_unexpected_op():
    with pytest.raises(p.ProtocolError):
        p.parse_reply(b"\x7f")


def _pair():
    listener = socket.create_server(("127.0.0.1", 0))
    client = socket.create_connection(listener.getsockname())
    conn, _ = listener.accept()
    return listener, client, conn


def test_recv_frame_returns_none_on_clean_close():
    listener, client, conn = _pair()
    client.close()
    assert p.recv_frame(conn) is None
    conn.close()
    listener.close()


def test_recv_frame_raises_on_truncated_frame():
    listener, client, conn = _pair()
    client.sendall(b"\x10\x00\x00\x00abc")
    client.close()
    with pytest.raises(p.ProtocolError):
        p.recv_frame(conn)
    conn.close()
    listener.close()


def test_recv_frame_keeps_second_frame_in_same_packet():
    listener, client, conn = _pair()
    parser = p.FrameParser()
    client.sendall(p.frame(b"\x01ab") + p.frame(b"\x02c"))
    assert p.recv_frame(conn, parser) == b"\x01ab"
    assert p.recv_frame(conn, parser) == b"\x02c"
    client.close()
    conn.close()
    listener.close()


def test_aread_frame():
    async def run():
        async def echo(reader, writer):
            while (body := await p.aread_frame(reader)) is not None:
                writer.write(p.frame(body))
                await writer.drain()
            writer.close()

        server = await asyncio.start_server(echo, "127.0.0.1", 0)
        port = server.sockets[0].getsockname()[1]
        reader, writer = await asyncio.open_connection("127.0.0.1", port)
        writer.write(p.frame(p.infer_request([1, 2])))
        await writer.drain()
        body = await p.aread_frame(reader)
        assert p.parse_request(body)[1].tolist() == [1, 2]
        writer.close()
        await writer.wait_closed()
        assert await p.aread_frame(reader) is None
        server.close()
        await server.wait_closed()

    asyncio.run(run())
