"""The phone app's upload of its analysis data to GitHub (phone/core/github.js).

Runs phone/tests/github.html in a headless browser against a stand-in for the
GitHub REST API on a local server: no real GitHub, no real token.
"""

from __future__ import annotations

import base64
import functools
import hashlib
import json
import threading
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

import pytest
from browser_page import page_result
from test_phone import PHONE_DIR, REPORT, find_browser

REPO = "/api/repos/me/up"


class FakeGitHub:
    """The contents endpoint of one repository, me/up, for the token "good"."""

    def __init__(self) -> None:
        self.files: dict[str, tuple[str, bytes]] = {}  # path -> (sha, content)
        self.requests: list[dict] = []

    def handle(self, method: str, path: str, headers, body: bytes | None) -> tuple[int, dict]:
        self.requests.append(
            {"method": method, "path": path, "auth": headers.get("Authorization"),
             "accept": headers.get("Accept"), "body": body}
        )  # fmt: skip
        if headers.get("Authorization") != "Bearer good":
            return 401, {"message": "Bad credentials"}
        if path == REPO:
            return 200, {"full_name": "me/up", "private": True}
        if not path.startswith(REPO + "/contents/"):
            return 404, {"message": "Not Found"}
        name = path[len(REPO + "/contents/") :]
        if method == "GET":
            if name not in self.files:
                return 404, {"message": "Not Found"}
            return 200, {"path": name, "sha": self.files[name][0], "content": ""}
        data = json.loads(body)
        old = self.files.get(name)
        if (old and data.get("sha") != old[0]) or (not old and "sha" in data):
            return 409, {"message": "sha does not match"}
        content = base64.b64decode(data["content"])
        sha = hashlib.sha1(content).hexdigest()
        self.files[name] = (sha, content)
        return (200 if old else 201), {"content": {"path": name, "sha": sha}}


def serve(fake: FakeGitHub) -> ThreadingHTTPServer:
    class Handler(SimpleHTTPRequestHandler):
        def _api(self, method: str) -> None:
            n = int(self.headers.get("Content-Length") or 0)
            status, out = fake.handle(
                method, self.path, self.headers, self.rfile.read(n) if n else None
            )
            data = json.dumps(out).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:
            if self.path.startswith("/api/"):
                self._api("GET")
            else:
                super().do_GET()

        def do_PUT(self) -> None:
            self._api("PUT")

        def log_message(self, format: str, *args) -> None:
            pass

    server = ThreadingHTTPServer(
        ("127.0.0.1", 0), functools.partial(Handler, directory=str(PHONE_DIR))
    )
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


@pytest.mark.skipif(find_browser() is None, reason="needs Edge or Chrome for headless JavaScript")
def test_the_analysis_data_is_uploaded_to_github(tmp_path):
    fake = FakeGitHub()
    server = serve(fake)
    try:
        url = f"http://127.0.0.1:{server.server_address[1]}/tests/github.html"
        report = None
        for attempt in range(3):  # headless Edge now and then never shows the page
            report = page_result(find_browser(), url, tmp_path / f"profile-{attempt}", REPORT)
            if report is not None:
                break
    finally:
        server.shutdown()
        server.server_close()
    assert report is not None, "no report from the browser"
    r = json.loads(report)
    assert "error" not in r, r.get("error")
    assert r["parse"] == ["tzuching0525/tennis-uploads", "a-b/c.d", None, None, "x/y"]
    assert base64.b64decode(r["base64"]).decode() == "發球 ok"
    assert r["path"] == "uploads/2026-12-15-13-37-26_IMG_1234_2_.json"
    assert r["check"] == {"private": True}
    # Created, then replaced (with the version id of the first).
    assert r["first"] == {"path": r["path"], "updated": False}
    assert r["second"] == {"path": r["path"], "updated": True}
    sha, content = fake.files[r["path"]]
    assert content.decode() == r["text"] + "!"
    puts = [q for q in fake.requests if q["method"] == "PUT" and q["auth"] == "Bearer good"]
    assert "sha" not in json.loads(puts[0]["body"])
    assert json.loads(puts[1]["body"])["sha"] == hashlib.sha1(r["text"].encode()).hexdigest()
    gets = [q for q in fake.requests if q["method"] == "GET" and "/contents/" in q["path"]]
    assert all(q["accept"] == "application/vnd.github.object+json" for q in gets)
    # The token is sent trimmed, and only to the API.
    assert {q["auth"] for q in fake.requests} == {"Bearer good", "Bearer bad"}
    assert r["badToken"] == [401, "權杖不對或已經過期"]
    assert r["missing"][0] == 404 and r["checkMissing"][0] == 404
