"""The phone app's live analysis (phone/core/live.js) and the routine before a serve.

Recorded poses are fed to it frame by frame in a headless browser, as the
camera would. Once the session has had a serve, a much slower swing waits
before it is reported: if a serve follows, it was that serve's routine
(bouncing the ball) and is never reported.
"""

from __future__ import annotations

import functools
import json
import threading
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

import pytest
from browser_page import page_result
from test_phone import PHONE_DIR, REPORT, find_browser, with_world

from tennis_ai.synthetic import SwingSpec, make_rally

JOINTS = [
    "nose", "left_shoulder", "right_shoulder", "left_elbow", "right_elbow", "left_wrist",
    "right_wrist", "left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle",
]  # fmt: skip
FOREHAND = SwingSpec("groundstroke", "forehand", "topspin")
VOLLEY = SwingSpec("volley", "forehand")  # here a third as fast as a serve


def live_case(name: str, specs: list[SwingSpec], interval_s: float, config: dict) -> dict:
    from tennis_ai.pose import LANDMARKS

    seq = with_world(make_rally(specs, interval_s=interval_s, seed=4)[0], 0)
    index = [LANDMARKS[j] for j in JOINTS]
    frames = [
        [
            k / seq.fps,
            seq.keypoints[k, index].ravel().tolist(),
            seq.world[k, index].ravel().tolist(),
        ]
        for k in range(seq.num_frames)
    ]
    return {
        "name": name, "joints": JOINTS, "width": seq.width, "height": seq.height,
        "config": config, "frames": frames,
    }  # fmt: skip


def serve(cases: list[dict]) -> ThreadingHTTPServer:
    body = json.dumps(cases).encode()

    class Handler(SimpleHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path != "/live-cases.json":
                super().do_GET()
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args) -> None:
            pass

    server = ThreadingHTTPServer(
        ("127.0.0.1", 0), functools.partial(Handler, directory=str(PHONE_DIR))
    )
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


@pytest.mark.skipif(find_browser() is None, reason="needs Edge or Chrome for headless JavaScript")
def test_live_analysis_leaves_out_the_routine_before_a_serve(tmp_path):
    # Here a forehand is as fast as a serve (these swings are made up): the
    # ratios are raised so that it counts as much slower.
    slow = {"serve_routine_ratio": 2.0, "serve_pause_ratio": 2.0}
    practice = [FOREHAND, SwingSpec("overhead")] * 3  # every 3 s
    cases = [
        live_case("practice", practice, 3.0, slow),
        live_case("practice-no-routine", practice, 3.0, {**slow, "serve_routine_ratio": 0.0}),
        # A slow swing long after the last serve is reported, late.
        live_case("late", [SwingSpec("overhead"), VOLLEY], 10.0, {}),
        # A slow volley, then a forehand that counts: both reported, in order.
        live_case("released", [SwingSpec("overhead"), VOLLEY, FOREHAND], 3.0, {}),
    ]
    server = serve(cases)
    try:
        url = f"http://127.0.0.1:{server.server_address[1]}/tests/live.html"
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

    def strokes(name):
        return [(round(t), stroke) for t, stroke, *_ in r[name]]

    # The first forehand comes before any serve; the later ones wait and are
    # then left out as the next serve's routine.
    assert strokes("practice") == [(2, "groundstroke"), (5, "serve"), (11, "serve"), (17, "serve")]
    assert strokes("practice-no-routine") == [
        (2, "groundstroke"), (5, "serve"), (8, "groundstroke"),
        (11, "serve"), (14, "groundstroke"), (17, "serve"),
    ]  # fmt: skip
    # Reported 1.6 s after contact (on the next update, every 0.5 s) ...
    delays = [now - t for t, _, now, _ in r["practice-no-routine"]]
    assert all(1.6 <= d <= 2.1 for d in delays), delays
    # ... except a much slower swing after a serve: 8 s.
    assert [t for t, _ in strokes("late")] == [2, 12]
    assert 8.0 <= r["late"][1][2] - r["late"][1][0] <= 8.5
    assert [t for t, _ in strokes("released")] == [2, 5, 8]
    volley, forehand = r["released"][1], r["released"][2]
    assert volley[2] == forehand[2] and forehand[2] - forehand[0] <= 2.2
