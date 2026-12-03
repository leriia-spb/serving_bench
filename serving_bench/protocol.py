"""Кадр: u32 длина | op | тело. Запрос несёт int64-токены, ответ — float32-эмбеддинг и тайминги сервера.

Все *_request / *_reply собирают тело кадра, frame() добавляет длину."""

from __future__ import annotations

import asyncio
import json
import struct
from collections import deque
from dataclasses import dataclass

import numpy as np

INFER, STATS, RESET, STOP = 1, 2, 3, 4
REPLY, STATS_REPLY, OK, STOPPED, ERROR = 0x81, 0x82, 0x83, 0x84, 0x85

BAD_REQUEST, OVERLOADED, SHUTTING_DOWN = 1, 2, 3

MAX_FRAME = 16 << 20
_TIMING = struct.Struct("<IIHH")


class ProtocolError(Exception):
    pass


def frame(body: bytes) -> bytes:
    return struct.pack("<I", len(body)) + body


def infer_request(tokens) -> bytes:
    data = np.ascontiguousarray(tokens, dtype=np.int64).tobytes()
    return bytes([INFER]) + data


def parse_request(body: bytes):
    op, payload = body[0], body[1:]
    if op == INFER:
        if len(payload) % 8:
            raise ProtocolError("число токенов должно быть int64-кратным")
        return op, np.frombuffer(payload, dtype=np.int64)
    return op, None


@dataclass
class Reply:
    queue_us: int = 0
    infer_us: int = 0
    batch: int = 0
    row: np.ndarray | None = None
    code: int = 0
    message: str = ""

    @property
    def ok(self) -> bool:
        return self.code == 0


def infer_reply(queue_us: int, infer_us: int, batch: int, row) -> bytes:
    row = np.ascontiguousarray(row, dtype=np.float32)
    return bytes([REPLY]) + _TIMING.pack(queue_us, infer_us, batch, 0) + row.tobytes()


def parse_reply(body: bytes) -> Reply:
    op, payload = body[0], body[1:]
    if op == REPLY:
        queue_us, infer_us, batch, _ = _TIMING.unpack_from(payload)
        row = np.frombuffer(payload[_TIMING.size:], dtype=np.float32)
        return Reply(queue_us, infer_us, batch, row)
    if op == ERROR:
        return Reply(code=payload[0], message=payload[1:].decode("utf-8", "replace"))
    raise ProtocolError(f"неожиданный op {op:#x}")


def stats_request() -> bytes:
    return bytes([STATS])


def encode_stats(stats: dict) -> bytes:
    return bytes([STATS_REPLY]) + json.dumps(stats).encode("utf-8")


def parse_stats(body: bytes) -> dict:
    return json.loads(body[1:])


def control(op: int) -> bytes:
    if op not in (RESET, STOP):
        raise ValueError(f"op {op} не управляющий")
    return bytes([op])


def error_reply(code: int, message: str = "") -> bytes:
    return bytes([ERROR, code]) + message.encode("utf-8")


class FrameParser:
    """Копит байты и отдаёт целые кадры по одному."""

    def __init__(self):
        self.buf = bytearray()
        self.need = 4
        self.frames: deque[bytes] = deque()

    @property
    def pending(self) -> int:
        """Незавершённый кадр уже начат, но не дочитан."""
        return self.need != 4 or bool(self.buf)

    def feed(self, data: bytes) -> None:
        self.buf += data
        while True:
            if self.need == 4:
                if len(self.buf) < 4:
                    return
                self.need = 4 + struct.unpack_from("<I", self.buf)[0]
                if self.need > MAX_FRAME + 4:
                    raise ProtocolError("кадр больше MAX_FRAME")
            if len(self.buf) < self.need:
                return
            self.frames.append(bytes(self.buf[4:self.need]))
            del self.buf[:self.need]
            self.need = 4

    def pop(self) -> bytes | None:
        return self.frames.popleft() if self.frames else None


async def aread_frame(reader: asyncio.StreamReader) -> bytes | None:
    """None, если соединение закрыто на границе кадров."""
    try:
        head = await reader.readexactly(4)
    except asyncio.IncompleteReadError as exc:
        if exc.partial:
            raise ProtocolError("оборванный заголовок") from None
        return None
    (size,) = struct.unpack("<I", head)
    if size > MAX_FRAME:
        raise ProtocolError("кадр больше MAX_FRAME")
    try:
        return await reader.readexactly(size)
    except asyncio.IncompleteReadError:
        raise ProtocolError("оборванный кадр") from None


def recv_frame(sock, parser: FrameParser | None = None) -> bytes | None:
    """Блокирующее чтение одного кадра; None — соединение закрыто на границе кадров."""
    parser = parser if parser is not None else FrameParser()
    while (body := parser.pop()) is None:
        data = sock.recv(65536)
        if not data:
            if parser.pending:
                raise ProtocolError("оборванный кадр")
            return None
        parser.feed(data)
    return body
