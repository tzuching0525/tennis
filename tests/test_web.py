import json
import tempfile
import threading
import time
import urllib.error
import urllib.request

import pytest

from tennis_ai.classify import explain_swing
from tennis_ai.pipeline import analyze
from tennis_ai.synthetic import DEMO_RALLY, make_rally, rules_config
from tennis_ai.web.server import App, label_options, make_server


def _fake_extractor(path, model, on_progress):
    assert path.read_bytes() == b"not really a video"
    seq, _ = make_rally(DEMO_RALLY[:4], camera_view="behind")
    on_progress(seq.num_frames // 2, seq.num_frames)
    return seq


def _broken_extractor(path, model, on_progress):
    raise FileNotFoundError("Cannot open video")


@pytest.fixture
def server(tmp_path):
    started = []

    def start(extractor=_fake_extractor, runs_dir=tmp_path / "runs"):
        srv = make_server("127.0.0.1", 0, App(extractor=extractor, runs_dir=runs_dir))
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        started.append(srv)
        return f"http://127.0.0.1:{srv.server_address[1]}"

    yield start
    for srv in started:
        srv.shutdown()
        srv.server_close()


def _request(url, data=None, json_body=None, method=None):
    headers = {}
    if json_body is not None:
        data = json.dumps(json_body).encode()
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=30) as res:
            return res.status, res.read()
    except urllib.error.HTTPError as err:
        return err.code, err.read()


def _json(url, **kwargs):
    status, body = _request(url, **kwargs)
    # Strict parsing, as browsers do: NaN would be rejected.
    return status, json.loads(body, parse_constant=lambda c: pytest.fail(f"{c} in JSON"))


def test_page_and_static_files(server):
    base = server()
    status, body = _request(base + "/")
    assert status == 200 and "網球擊球分析".encode() in body
    for name in ("app.js", "style.css"):
        assert _request(f"{base}/static/{name}")[0] == 200
    assert _request(f"{base}/static/../server.py")[0] == 404
    assert _request(f"{base}/static/nothing.js")[0] == 404


def test_demo_matches_truth(server):
    base = server()
    status, r = _json(base + "/api/demo", json_body={"hand": "left", "view": "front"})
    assert status == 200 and r["demo"]
    assert len(r["frames"]) == r["num_frames"]
    assert len(r["frames"][0]) == 2 * 13  # 13 joints, x and y
    keys = {o["key"] for o in r["label_options"]}
    truth_keys = [t["key"] for t in r["truth"]]
    assert set(truth_keys) <= keys
    assert [s["key"] for s in r["shots"]] == truth_keys
    for shot in r["shots"]:
        assert shot["reasons"] and 0 <= shot["wrist_joint"] < 13
    assert "accuracy  100.0%" in r["evaluation"]


def test_demo_rejects_bad_settings(server):
    base = server()
    status, r = _json(base + "/api/demo", json_body={"hand": "both"})
    assert status == 400 and "hand" in r["error"]


def _wait_for(base, job_id):
    for _ in range(200):
        status, job = _json(f"{base}/api/jobs/{job_id}")
        assert status == 200
        if job["status"] in ("done", "error"):
            return job
        time.sleep(0.05)
    pytest.fail("job did not finish")


def test_upload_runs_a_job_and_saves_the_pose(server, tmp_path, monkeypatch):
    uploads = tmp_path / "uploads"
    uploads.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(uploads))
    base = server()
    status, job = _json(
        base + "/api/analyze?name=%E6%88%91%E7%9A%84%E5%BD%B1%E7%89%87.mp4&hand=auto&model=lite",
        data=b"not really a video",
    )
    assert status == 202 and job["status"] in ("queued", "running", "done")
    job = _wait_for(base, job["id"])
    assert job["status"] == "done", job["error"]
    result = job["result"]
    assert result["source"] == "我的影片.mp4"
    # Uploads go to the learned models, which call flat drives topspin (the
    # side of the last, a drawn flat drive, is left to them).
    keys = [s["key"] for s in result["shots"]]
    assert keys[:3] == ["serve||", "groundstroke|forehand|topspin", "groundstroke|backhand|topspin"]
    assert keys[3].startswith("groundstroke|") and keys[3].endswith("|topspin")
    assert all(s["reasons"][-1].startswith("球速") for s in result["shots"])
    assert result["job_id"] == job["id"] and result["forehand_side"] == "right"

    # Swapping the racket arm re-analyses the kept pose: forehands become backhands.
    other = "left" if result["racket_arm"] == "right" else "right"
    status, swapped = _json(f"{base}/api/jobs/{job['id']}/reanalyze", json_body={"hand": other})
    assert status == 200 and swapped["racket_arm"] == other
    assert swapped["forehand_side"] == "left" and swapped["saved_to"] == result["saved_to"]
    sides = [s["side"] for s in swapped["shots"] if s["side"]]
    assert sides and sides != [s["side"] for s in result["shots"] if s["side"]]
    assert _json(f"{base}/api/jobs/{job['id']}/reanalyze", json_body={"hand": "x"})[0] == 400

    saved = list((tmp_path / "runs").glob("*_我的影片.*"))
    assert sorted(p.suffix for p in saved) == [".json", ".npz"]
    assert not list(uploads.iterdir())  # the uploaded video is deleted afterwards


def test_failed_job_reports_the_error(server):
    base = server(extractor=_broken_extractor)
    _, job = _json(base + "/api/analyze?name=a.mov", data=b"x")
    job = _wait_for(base, job["id"])
    assert job["status"] == "error" and "Cannot open video" in job["error"]


def test_upload_validation(server):
    base = server()
    assert _json(base + "/api/analyze?hand=both", data=b"x")[0] == 400
    assert _json(base + "/api/analyze?model=huge", data=b"x")[0] == 400
    assert _json(base + "/api/analyze", data=b"")[0] == 400
    assert _json(base + "/api/jobs/0123abcd")[0] == 404


def test_score_endpoint(server):
    base = server()
    status, s = _json(base + "/api/score", json_body={"points": "AAAA" + "BBB", "server": "B"})
    assert status == 200
    assert s["games"] == [1, 0] and s["points"] == ["0", "40"] and s["server"] == 0
    _, s = _json(base + "/api/score", json_body={"points": "AAABBBA"})
    assert s["points"] == ["AD", ""]
    # One set to win and 24 points for A: the match ends and later points are ignored.
    _, s = _json(base + "/api/score", json_body={"points": "A" * 30, "best_of": 1})
    assert s["winner"] == 0 and s["points_used"] == 24 and s["sets"] == [[6, 0]]
    assert _json(base + "/api/score", json_body={"best_of": 4})[0] == 400


def test_label_options_cover_every_class():
    keys = [o["key"] for o in label_options()]
    assert len(keys) == len(set(keys)) == 12
    assert "serve||" in keys and "volley|backhand|" in keys


def test_explanations_follow_the_classification():
    seq, _ = make_rally(DEMO_RALLY)
    cfg = rules_config()
    result = analyze(seq, cfg)
    words = {"slice": "切削", "topspin": "上旋", "flat": "平擊", "lob": "高吊球", "volley": "截擊"}
    for shot in result.shots:
        reasons = explain_swing(shot.features, cfg)
        last = reasons[-1]
        if shot.stroke in ("serve", "overhead"):
            assert "過頭揮拍" in last
        elif shot.stroke == "volley":
            assert words["volley"] in last
        else:
            assert words[shot.spin] in last
