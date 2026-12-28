"""The two pipes of the web app, standard library only.

* ``read_message`` / ``pack_message``: length-prefixed messages between the server and the process
  that drives (a loopback TCP socket, Nagle off: an E-STOP must not wait for the previous packet).
* ``WebSocket``: the server side of RFC 6455, enough for one browser page: text and binary
  messages, ping / pong and close.
"""

from __future__ import annotations

import base64
import hashlib
import json
import socket
import struct
import threading
from typing import BinaryIO, Optional, Tuple, Union

JSON, FRAME = b"J", b"F"  # message kinds: a JSON object, a JPEG picture
_HEAD = struct.Struct(">cI")
MAX_MESSAGE = 32 * 1024 * 1024
_WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
MAX_PAGE_MESSAGE = 64 * 1024


def pack_message(kind: bytes, payload: Union[bytes, dict]) -> bytes:
    if isinstance(payload, dict):
        payload = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    return _HEAD.pack(kind, len(payload)) + payload


def read_message(stream: BinaryIO) -> Optional[Tuple[bytes, Union[bytes, dict]]]:
    """The next ``(kind, payload)``; None when the other side is gone."""
    try:
        head = stream.read(_HEAD.size)
        if len(head) < _HEAD.size:
            return None
        kind, size = _HEAD.unpack(head)
        if size > MAX_MESSAGE:
            return None
        payload = stream.read(size)
    except (OSError, ValueError):
        return None
    if len(payload) < size:
        return None
    return kind, json.loads(payload.decode("utf-8")) if kind == JSON else payload


class WebSocket:
    """One accepted connection. ``receive`` belongs to one thread; ``send`` is safe from any."""

    TEXT, BINARY, CLOSE, PING, PONG = 0x1, 0x2, 0x8, 0x9, 0xA

    def __init__(self, sock: socket.socket, stream: BinaryIO) -> None:
        self._sock, self._stream = sock, stream
        self._lock = threading.Lock()
        self.closed = False

    @staticmethod
    def accept_key(key: str) -> str:
        return base64.b64encode(hashlib.sha1((key + _WS_GUID).encode("ascii")).digest()).decode("ascii")

    def send(self, data: Union[dict, bytes]) -> bool:
        """A dict as JSON text, bytes as a binary message; False once the page is gone."""
        if isinstance(data, dict):
            return self._write(self.TEXT, json.dumps(data, ensure_ascii=False).encode("utf-8"))
        return self._write(self.BINARY, data)

    def _write(self, opcode: int, payload: bytes) -> bool:
        n = len(payload)
        head = bytes([0x80 | opcode])
        if n < 126:
            head += bytes([n])
        elif n < 1 << 16:
            head += bytes([126]) + struct.pack(">H", n)
        else:
            head += bytes([127]) + struct.pack(">Q", n)
        try:
            with self._lock:
                self._sock.sendall(head + payload)
            return True
        except OSError:
            self.closed = True
            return False

    def _exactly(self, n: int) -> bytes:
        data = self._stream.read(n)
        if len(data) < n:
            raise ConnectionError("page gone")
        return data

    def receive(self) -> Optional[dict]:
        """The page's next JSON object (blocks); None when it closed or broke the protocol."""
        message = b""
        try:
            while True:
                first, second = self._exactly(2)
                opcode, size = first & 0x0F, second & 0x7F
                if size == 126:
                    size = struct.unpack(">H", self._exactly(2))[0]
                elif size == 127:
                    size = struct.unpack(">Q", self._exactly(8))[0]
                if not second & 0x80 or size + len(message) > MAX_PAGE_MESSAGE:
                    return self._gone()  # a browser always masks; nothing it sends is this big
                mask = self._exactly(4)
                payload = bytes(b ^ mask[i & 3] for i, b in enumerate(self._exactly(size)))
                if opcode == self.CLOSE:
                    self._write(self.CLOSE, payload[:2])
                    return self._gone()
                if opcode == self.PING:
                    self._write(self.PONG, payload)
                    continue
                if opcode == self.PONG:
                    continue
                message += payload
                if first & 0x80:
                    data = json.loads(message.decode("utf-8"))
                    return data if isinstance(data, dict) else self._gone()
        except (OSError, ValueError):
            return self._gone()

    def _gone(self) -> None:
        self.closed = True
        return None

    def close(self) -> None:
        self._write(self.CLOSE, b"\x03\xe8")
        self.closed = True
        try:
            self._sock.shutdown(socket.SHUT_RDWR)  # wakes a thread blocked in receive()
        except OSError:
            pass
