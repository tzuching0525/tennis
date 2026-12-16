"""`tennis-ai ui`: the web version is the phone app, the same files."""

import threading
import urllib.error
import urllib.request

import pytest

from tennis_ai import ui
from tennis_ai.cli import build_parser, cmd_ui


@pytest.fixture
def base():
    server = ui.make_server(port=0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


def _get(url: str):
    with urllib.request.urlopen(url, timeout=10) as r:
        return r.read(), r.headers


def test_the_web_version_serves_the_phone_apps_files(base):
    for name in ("index.html", "app.js", "sw.js", "core/analysis.js", "core/learned-model.js"):
        body, headers = _get(f"{base}/{name}")
        assert body == (ui.PHONE_DIR / name).read_bytes(), name
        assert headers["Cache-Control"] == "no-cache"
    assert _get(f"{base}/")[0] == (ui.PHONE_DIR / "index.html").read_bytes()
    # Module scripts load only when served as JavaScript.
    assert _get(f"{base}/core/ball.js")[1]["Content-Type"].startswith("text/javascript")
    assert _get(f"{base}/manifest.webmanifest")[1]["Content-Type"] == "application/manifest+json"


def test_nothing_outside_the_app_is_served(base):
    for path in ("/../README.md", "/%2e%2e/README.md", "/../src/tennis_ai/learned.py"):
        with pytest.raises(urllib.error.HTTPError) as err:
            _get(base + path)
        assert err.value.code == 404


def test_ui_command():
    args = build_parser().parse_args(["ui", "--port", "8123", "--no-browser"])
    assert args.func is cmd_ui and args.port == 8123 and args.no_browser
