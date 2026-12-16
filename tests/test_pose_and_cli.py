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
    # A player filling the frame is analysed on the full frame ...
    assert _crop_around(small * [1, 5] - [0, 1700], 1920, 1080) is None
    # ... but one as tall as a wide, low frame still gets a crop (taller than
    # the frame, black above and below): on the whole frame they would be small.
    tall = _crop_around(small * [1, 3] - [0, 900], 1920, 1080)
    assert tall is not None and tall[2] == round(600 * 2.2) > 1080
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


def _person_at(x: float, y: float, torso: float, lying: bool = False):
    """A made-up person: shoulders above the hips (or beside them, lying)."""
    points = np.full((33, 2), np.nan)
    shoulders, hips = ([0.0, -1.0], [0.0, 0.0]) if not lying else ([-1.0, 0.0], [0.0, 0.0])
    points[[11, 12]] = np.array(shoulders) * torso + [x, y] + [[-0.2 * torso, 0], [0.2 * torso, 0]]
    points[[23, 24]] = np.array(hips) * torso + [x, y] + [[-0.15 * torso, 0], [0.15 * torso, 0]]
    points[[0, 27, 28]] = [[x, y - 1.4 * torso], [x - 5, y + 1.6 * torso], [x + 5, y + 1.6 * torso]]
    return points, np.full(33, 0.9), np.full((33, 3), np.nan)


def test_people_found_by_the_search_are_standing_whole_people():
    from tennis_ai.video import _whole_person

    assert _whole_person(_person_at(500, 400, 40), None)
    assert _whole_person(_person_at(500, 400, 40), (400, 300, 200))
    # A shadow on the ground, a piece of someone big, someone outside the tile.
    assert not _whole_person(_person_at(500, 400, 40, lying=True), None)
    assert not _whole_person(_person_at(500, 400, 90), (400, 300, 200))
    assert not _whole_person(_person_at(900, 400, 40), (400, 300, 200))
    unseen = _person_at(500, 400, 40)
    assert not _whole_person((unseen[0], np.full(33, 0.2), unseen[2]), None)


def test_the_tracker_keeps_numbers_and_counts_people():
    from tennis_ai.video import CONFIRM_FRAMES, FORGET_AFTER_S, PeopleTracker

    tracker = PeopleTracker(1280, 720)
    follow, search = tracker.plan(0.0, everywhere=True)
    assert follow == [] and search[0] is None and len(search) > 10  # everywhere at the start
    a, b = _person_at(300, 500, 70), _person_at(900, 300, 30)
    here = dict(tracker.update(0.0, {}, [(None, a), ((700, 100, 400), b), ((750, 150, 400), b)]))
    # b was found in two tiles, so first.
    assert here[1] is b and here[2] is a
    assert tracker.confirmed() == []  # found by the search only
    slot = {tr.number: tr.slot for tr in tracker.followed()}
    t = 0.0
    for _ in range(CONFIRM_FRAMES):
        t += 1 / 30
        follow, _ = tracker.plan(t)
        assert len(follow) == 2
        # a's crop has b in it too: b is still b.
        here = dict(tracker.update(t, {slot[2]: [b, a], slot[1]: [b]}, []))
        assert here[1] is b and here[2] is a
    assert tracker.confirmed() == [1, 2]
    # b is missed for a while: no longer followed ...
    while t < 0.2 + FORGET_AFTER_S:
        t += 1 / 30
        tracker.plan(t)
        tracker.update(t, {slot[2]: [a]}, [])
    assert [tr.number for tr in tracker.followed()] == [2]
    # ... and found again a little further on, with the same number.
    t += 1.0
    _, search = tracker.plan(t)
    moved = _person_at(960, 310, 32)
    assert [n for n, _ in tracker.update(t, {}, [(search[0], moved)])] == [1]
    # Someone new of another size there is someone else.
    t += 0.1
    tracker.plan(t)
    assert [n for n, _ in tracker.update(t, {}, [(None, _person_at(600, 200, 12))])] == [3]


def test_someone_lost_and_found_again_is_the_same_person():
    """The tracker lost 1 (a bad pose, a dive) and took them for someone new:
    found again soon, near, about their size, they are 1 again."""
    from tennis_ai.video import JOIN_OVERLAP_S, JOIN_S, _joined

    def seen(t0: float, t1: float, x: float, size: float, y: float = 400.0):
        return [(float(t), x, y, size) for t in np.arange(t0, t1, 1 / 30)]

    one = seen(0, 3, 500, 30)
    other = seen(0, 12, 900, 15, y=200)  # the other player, all along
    assert _joined([(1, one), (2, other), (3, seen(4.2, 12, 560, 45))]) == {3: 1}
    # Lost twice: both later numbers are 1.
    # Seen twice at once a moment (a bad pose next to them): still them.
    assert _joined([(1, one), (2, other), (3, seen(3 - JOIN_OVERLAP_S / 2, 12, 520, 32))]) == {3: 1}
    three = seen(4.2, 7, 560, 45)
    assert _joined([(3, three), (1, one), (4, seen(8, 12, 600, 40)), (2, other)]) == {3: 1, 4: 1}
    for later in (
        seen(3 + JOIN_S + 0.1, 12, 560, 45),  # lost too long
        seen(4.2, 12, 560, 70),  # much bigger
        seen(4.2, 12, 500 + 30 * 20, 30),  # too far to have run there
        seen(2, 12, 560, 30),  # seen with 1 at once: someone else
        seen(3 - 2 * JOIN_OVERLAP_S, 12, 520, 32),  # ... even briefly
    ):
        assert _joined([(1, one), (2, other), (3, later)]) == {}
    assert _joined([]) == {} and _joined([(1, [])]) == {}


def test_people_on_court_leave_out_those_passing_by():
    from tennis_ai.video import _people_on_court

    people = [(1, [50.0] * 300), (2, [20.0] * 280), (3, [120.0] * 40), (4, [90.0] * 20)]
    # 4 was seen for 0.67 s; 3 for 13% of the time 1 was. 1 x 50 > 2 x 20.
    assert _people_on_court(people, 1 / 30) == [1, 2]
    # Someone in front of the camera half the time, looking twice as large.
    assert _people_on_court([(1, [60.0] * 135), (2, [25.0] * 274)], 1 / 30) == [2, 1]
    assert _people_on_court([], 1 / 30) == []
