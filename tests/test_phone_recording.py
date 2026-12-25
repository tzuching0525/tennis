"""Live mode's recording (phone/core/recording.js, core/mp4.js) as the browser makes it.

A picture is drawn frame after frame and recorded with MediaRecorder, as the
camera is during live analysis; a small grey picture (signature) is taken of
every third frame as it is drawn. The recording (fragmented MP4) must decode,
and lined up with the signatures, each must land on the frame it was taken of,
also when the recorder's own start time is off.
"""

from __future__ import annotations

import functools
import json
import threading
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

import pytest
from browser_page import page_result
from test_phone import PHONE_DIR, REPORT, find_browser


@pytest.mark.skipif(find_browser() is None, reason="needs Edge or Chrome for headless JavaScript")
def test_the_recording_lines_up_with_what_was_seen_live(tmp_path):
    server = ThreadingHTTPServer(
        ("127.0.0.1", 0),
        functools.partial(SimpleHTTPRequestHandler, directory=str(PHONE_DIR)),
    )
    server.RequestHandlerClass.log_message = lambda *a: None
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        url = f"http://127.0.0.1:{server.server_address[1]}/tests/recording.html"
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
    if "no MP4 recording here" in r.get("error", ""):
        pytest.skip("this browser does not record MP4")
    assert "error" not in r, r.get("error")
    assert r["fragmented"] and r["decoded"] >= 0.8 * r["drawn"]
    # (most frames are their own picture in the recording)
    assert r["numbers"] >= 0.8 * r["drawn"]
    assert r["matched"] >= 0.8 * r["sigs"] and r["spread"] is not None and r["spread"] <= 0.04
    assert r["same"] >= 0.9 * r["sigs"]
    # Told a start 0.2 s off (6 frames), the frames found put it right.
    assert r["sameUnaligned"] <= 0.2 * r["sigs"] and r["sameLate"] >= 0.9 * r["sigs"]
