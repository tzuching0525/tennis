"""Run a page in headless Edge/Chrome and read a result off it, over the DevTools
protocol (standard library only).

--dump-dom cannot be used for pages that decode audio: under its virtual time
the decoding never finishes. Here the page runs in real time and is polled.
"""

from __future__ import annotations

import base64
import json
import os
import socket
import struct
import subprocess
import time
import urllib.request
from pathlib import Path


class DevTools:
    """A minimal WebSocket client for one page's DevTools endpoint."""

    def __init__(self, ws_url: str) -> None:
        host_port, path = ws_url[len("ws://") :].split("/", 1)
        host, port = host_port.split(":")
        self.sock = socket.create_connection((host, int(port)), timeout=60)
        key = base64.b64encode(os.urandom(16)).decode()
        self.sock.sendall(
            (
                f"GET /{path} HTTP/1.1\r\nHost: {host_port}\r\nUpgrade: websocket\r\n"
                f"Connection: Upgrade\r\nSec-WebSocket-Key: {key}\r\n"
                "Sec-WebSocket-Version: 13\r\n\r\n"
            ).encode()
        )
        reply = b""
        while b"\r\n\r\n" not in reply:
            reply += self.sock.recv(1)
        if b" 101 " not in reply.split(b"\r\n")[0]:
            raise ConnectionError(reply.decode(errors="replace"))
        self.next_id = 0

    def close(self) -> None:
        self.sock.close()

    def _send(self, text: str) -> None:
        data = text.encode()
        mask = os.urandom(4)
        n = len(data)
        if n < 126:
            head = bytes([0x81, 0x80 | n])
        elif n < 65536:
            head = bytes([0x81, 0x80 | 126]) + struct.pack(">H", n)
        else:
            head = bytes([0x81, 0x80 | 127]) + struct.pack(">Q", n)
        self.sock.sendall(head + mask + bytes(b ^ mask[i % 4] for i, b in enumerate(data)))

    def _exactly(self, n: int) -> bytes:
        buf = b""
        while len(buf) < n:
            chunk = self.sock.recv(n - len(buf))
            if not chunk:
                raise ConnectionError("closed")
            buf += chunk
        return buf

    def _receive(self) -> str:
        parts = b""
        while True:
            b0, b1 = self._exactly(2)
            n = b1 & 0x7F
            if n == 126:
                n = struct.unpack(">H", self._exactly(2))[0]
            elif n == 127:
                n = struct.unpack(">Q", self._exactly(8))[0]
            parts += self._exactly(n)
            if b0 & 0x80:
                return parts.decode("utf-8", "replace")

    def evaluate(self, expression: str):
        self.next_id += 1
        me = self.next_id
        params = {"expression": expression, "returnByValue": True}
        self._send(json.dumps({"id": me, "method": "Runtime.evaluate", "params": params}))
        while True:
            msg = json.loads(self._receive())
            if msg.get("id") == me:
                if "error" in msg:
                    raise RuntimeError(msg["error"])
                return msg["result"]["result"].get("value")


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _kill(proc: subprocess.Popen) -> None:
    if os.name == "nt":  # also its renderer and GPU processes
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True)
    proc.kill()
    proc.communicate()


def page_result(
    browser: str, url: str, profile: Path, expression: str, timeout_s: float = 120
) -> str | None:
    """Open url and evaluate expression every half second until it gives a
    string; None if the browser never shows the page or time runs out."""
    port = _free_port()
    proc = subprocess.Popen(
        [
            browser,
            "--headless=new",
            "--disable-gpu",
            "--mute-audio",
            "--no-first-run",
            "--disable-sync",
            f"--remote-debugging-port={port}",
            f"--user-data-dir={profile.resolve()}",
            url,
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    tools = None
    try:
        deadline = time.monotonic() + timeout_s
        while tools is None and time.monotonic() < deadline:
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/json", timeout=5) as r:
                    targets = json.load(r)
                # A fresh profile can open an extra first tab: find ours by URL.
                page = next(
                    (t for t in targets if t.get("type") == "page" and t.get("url") == url), None
                )
                if page:
                    tools = DevTools(page["webSocketDebuggerUrl"])
            except OSError:
                pass
            if tools is None:
                time.sleep(0.2)
        while tools is not None and time.monotonic() < deadline:
            value = tools.evaluate(expression)
            if isinstance(value, str):
                return value
            time.sleep(0.5)
        return None
    finally:
        if tools is not None:
            tools.close()
        _kill(proc)
