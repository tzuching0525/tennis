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


def test_small_player_gets_a_crop_and_a_large_one_does_not():
    from tennis_ai.video import _crop_around

    small = np.full((33, 2), np.nan)
    small[[0, 11, 12, 15, 16, 27, 28]] = [
        [500, 400],
        [480, 430],
        [520, 430],
        [470, 500],
        [530, 500],
        [490, 600],
        [510, 600],
    ]
    box = _crop_around(small, 1920, 1080)
    assert box is not None
    x0, y0, side = box
    assert side == round(200 * 2.2)  # 200 px tall player
    assert x0 < 470 and x0 + side > 530 and y0 < 400 and y0 + side > 600
    # Head room: the crop sits higher than centred, for raised arms.
    assert 400 - y0 > y0 + side - 600
    # Kept while the player stays inside it.
    assert _crop_around(small + [10, 5], 1920, 1080, box) == box
    # A player filling the frame is analysed on the full frame.
    assert _crop_around(small * [1, 3] - [0, 900], 1920, 1080) is None
    assert _crop_around(np.full((33, 2), np.nan), 1920, 1080) is None


def test_search_tiles_cover_the_frame_and_cut_pads_with_black():
    from tennis_ai.video import _cut, _search_tiles

    tiles = _search_tiles(1920, 1080)
    covered = np.zeros((1080, 1920), dtype=bool)
    for x, y, side in tiles:
        assert x >= 0 and y >= 0 and x + side <= 1920 and y + side <= 1080
        covered[y : y + side, x : x + side] = True
    assert covered.all()

    rgb = np.full((100, 200, 3), 7, dtype=np.uint8)
    piece = _cut(rgb, (150, -20, 80))
    assert piece.shape == (80, 80, 3)
    assert (piece[:20] == 0).all() and (piece[20:, :50] == 7).all() and (piece[20:, 50:] == 0).all()
