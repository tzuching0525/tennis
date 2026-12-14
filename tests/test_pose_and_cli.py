import json

import numpy as np

from tennis_ai.cli import main
from tennis_ai.pose import PoseSequence, fill_gaps, true_runs
from tennis_ai.synthetic import DEMO_RALLY, make_rally


def test_true_runs():
    assert true_runs(np.array([0, 1, 1, 0, 1], dtype=bool)) == [(1, 3), (4, 5)]
    assert true_runs(np.zeros(3, dtype=bool)) == []


def test_fill_gaps_only_short_interior_gaps():
    x = np.array([0.0, np.nan, 2.0, np.nan, np.nan, np.nan, 6.0, np.nan])
    out = fill_gaps(x, max_gap=2)
    assert out[1] == 1.0
    assert np.isnan(out[3:6]).all()  # gap of 3 is too long
    assert np.isnan(out[7])  # trailing gap has no right neighbour


def test_pose_save_load_roundtrip(tmp_path):
    seq, _ = make_rally(DEMO_RALLY[:2])
    path = tmp_path / "骨架.npz"
    seq.save(path)
    loaded = PoseSequence.load(path)
    np.testing.assert_array_equal(loaded.keypoints, seq.keypoints)
    assert loaded.fps == seq.fps and loaded.visibility is None


def test_cli_demo_writes_json(tmp_path, capsys):
    out = tmp_path / "result.json"
    main(["demo", "--json", str(out)])
    text = capsys.readouterr().out
    assert "正拍上旋" in text and "100.0%" in text
    data = json.loads(out.read_text(encoding="utf-8"))
    assert len(data["shots"]) == len(DEMO_RALLY)


def test_cli_analyze_pose(tmp_path, capsys):
    seq, _ = make_rally(DEMO_RALLY[:3])
    path = tmp_path / "pose.npz"
    seq.save(path)
    main(["analyze-pose", str(path)])
    assert "反拍上旋" in capsys.readouterr().out


def test_cli_speed_and_score(capsys):
    main(["speed", "--distance", "20", "--time", "0.8", "--fps", "30"])
    assert "km/h" in capsys.readouterr().out
    main(["score", "AAAA" * 12])
    assert "勝者: A" in capsys.readouterr().out
