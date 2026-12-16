"""`tennis-ai ui`: the app, served from this computer.

The web version and the phone version are one app (phone/): the same files,
so they always change together. Everything runs in the browser, as on the
phone (the pose model, finding the ball, the analysis); this only serves the
files, fresh on every load. The same app is online at PAGES_URL.
"""

from __future__ import annotations

import functools
import threading
import webbrowser
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

PAGES_URL = "https://tzuching0525.github.io/tennis/phone/"
PHONE_DIR = Path(__file__).resolve().parents[2] / "phone"
# Module scripts must be served as JavaScript (Windows may map .js otherwise).
CONTENT_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".json": "application/json",
    ".webmanifest": "application/manifest+json",
    ".wasm": "application/wasm",
}


class Handler(SimpleHTTPRequestHandler):
    extensions_map = {**SimpleHTTPRequestHandler.extensions_map, **CONTENT_TYPES}

    def end_headers(self) -> None:
        self.send_header("Cache-Control", "no-cache")  # always this checkout's files
        super().end_headers()

    def log_message(self, format: str, *args) -> None:
        pass


def make_server(
    host: str = "127.0.0.1", port: int = 8000, directory: Path = PHONE_DIR
) -> ThreadingHTTPServer:
    server = ThreadingHTTPServer((host, port), functools.partial(Handler, directory=str(directory)))
    server.daemon_threads = True
    return server


def serve(port: int = 8000, open_browser: bool = True) -> None:
    if not (PHONE_DIR / "index.html").is_file():
        raise SystemExit(
            f"找不到 App 的檔案（{PHONE_DIR}）：要從 repo 安裝（pip install -e .）。"
            f"也可以直接打開網路上的同一個 App：{PAGES_URL}"
        )
    try:
        server = make_server(port=port)
    except OSError as exc:
        raise SystemExit(
            f"無法使用連接埠 {port}（{exc}）。換一個試試：tennis-ai ui --port {port + 1}"
        ) from exc
    url = f"http://127.0.0.1:{server.server_address[1]}/"
    print(f"網球分析（和手機版是同一個 App）：{url}　（瀏覽器沒有自動打開的話，手動開這個網址）")
    print(f"  不用開這個視窗也可以：直接在瀏覽器打開 {PAGES_URL}")
    print()
    print("用網頁的期間，這個視窗不要關。用完了再按 Ctrl+C（或直接關掉視窗）停止。", flush=True)
    if open_browser:
        threading.Timer(0.5, webbrowser.open, args=(url,)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n已結束。")
    finally:
        server.server_close()
