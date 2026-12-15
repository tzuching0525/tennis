"""The ball near the player, and whether swings sent it away (ball.py, pipeline.by_ball)."""

import numpy as np
import pytest

from tennis_ai import ball
from tennis_ai.config import AnalysisConfig
from tennis_ai.pipeline import analyze
from tennis_ai.pose import LANDMARKS, PoseSequence
from tennis_ai.synthetic import DEMO_RALLY, SwingSpec, make_ball_frames, make_rally

BALL = (215, 235, 90)  # optic yellow in sunlight
TREES = (40, 60, 30)
FENCE = (40, 60, 90)
COURT = (60, 90, 150)
W, H = 1280, 720


def scene() -> np.ndarray:
    img = np.zeros((H, W, 3), np.uint8)
    img[: H // 3] = TREES
    img[H // 3 : H // 2] = FENCE
    img[H // 2 :] = COURT
    return img


def disc(img: np.ndarray, x: float, y: float, r: float, colour=BALL, mix: float = 1.0) -> None:
    yy, xx = np.ogrid[:H, :W]
    inside = (xx - x) ** 2 + (yy - y) ** 2 <= r * r
    img[inside] = (mix * np.array(colour) + (1 - mix) * img[inside]).astype(np.uint8)


def standing() -> tuple[PoseSequence, np.ndarray]:
    """A player standing still for 3 s, and their pose."""
    seq, _ = make_rally([SwingSpec("groundstroke", "forehand", "topspin")], seed=1)
    kp = seq.keypoints[0].copy()
    return PoseSequence(np.repeat(kp[None], 90, axis=0), 30.0, W, H), kp


def torso(kp: np.ndarray) -> float:
    return ball._hip_and_torso(kp)[2]


def region(img: np.ndarray, box: ball.Box) -> np.ndarray:
    import cv2

    cut = img[box.y0 : box.y0 + box.height, box.x0 : box.x0 + box.width]
    return cv2.resize(cut, box.size, interpolation=cv2.INTER_AREA) if box.scale < 1 else cut


def test_a_yellow_ball_is_found_but_not_on_the_body():
    _, kp = standing()
    box = ball.ball_box(kp, W, H)
    L = torso(kp)
    hand = kp[LANDMARKS["right_wrist"]]
    img = scene()
    bx, by = hand[0] + 1.5 * L, hand[1] - 2.0 * L
    disc(img, bx, by, 0.065 * L)
    disc(img, *kp[LANDMARKS["left_hip"]], 0.065 * L)  # a yellow logo on the shorts
    blobs = ball.find_blobs(region(img, box), box, kp)
    assert len(blobs) == 1
    assert blobs[0].x == pytest.approx(bx, abs=2) and blobs[0].y == pytest.approx(by, abs=2)
    assert blobs[0].size == pytest.approx(0.13, abs=0.03)


def test_a_blurred_ball_is_found_by_how_it_changed():
    _, kp = standing()
    box = ball.ball_box(kp, W, H)
    L = torso(kp)
    hand = kp[LANDMARKS["right_wrist"]]
    before, now, after = scene(), scene(), scene()
    y = H // 3 + 40  # over the blue fence, where a half-there ball looks grey
    disc(now, hand[0] + 1.5 * L, y, 0.08 * L, mix=0.5)
    assert ball.find_blobs(region(now, box), box, kp) == []
    found = ball.find_blobs(region(now, box), box, kp, region(before, box), region(after, box))
    assert len(found) == 1 and found[0].x == pytest.approx(hand[0] + 1.5 * L, abs=2)


def test_both_ways_of_finding_regions_agree():
    rng = np.random.default_rng(3)
    for _ in range(5):
        mask = rng.random((60, 80)) < 0.3
        assert sorted(ball.components(mask)) == sorted(ball.components(mask, fast=False))


def test_the_region_follows_the_player_only_when_needed():
    _, kp = standing()
    box = ball.ball_box(kp, W, H)
    L = torso(kp)
    assert box.scale == pytest.approx(min(1.0, ball.TORSO_PX / L))
    assert ball.ball_box(kp + (0.3 * L, 0), W, H, box) is box
    assert ball.ball_box(kp + (2.0 * L, 0), W, H, box) is not box
    assert ball.ball_box(np.full_like(kp, np.nan), W, H) is None


def film(path, kp, frames=45):
    """Frames of the scene with the ball at path(t) (None: not there)."""
    for i in range(frames):
        img = scene()
        p = path(i / 30)
        if p is not None:
            disc(img, *p, 0.065 * torso(kp))
        yield i, img


def ball_frames(seq, kp, path):
    finder = ball.BallFinder(W, H)
    for i, img in film(path, kp):
        finder.add(i / 30, img, kp)
    return finder.finish()


def test_a_ball_hit_away_from_the_racket():
    seq, kp = standing()
    L = torso(kp)
    hand = kp[LANDMARKS["right_wrist"]]
    contact = 0.7
    top = hand + (0.0, -1.0 * L)

    def served(t):
        dt = t - contact
        if dt < 0:  # the toss coming down
            return top[0], top[1] + 5 * L * dt
        return top[0] + 25 * L * dt, top[1] - 8 * L * dt

    frames = ball_frames(seq, kp, served)
    assert ball.hit(frames, seq, contact)
    assert ball.hit(frames, seq, contact - 0.15)  # the pose's contact is often early
    assert not ball.hit(frames, seq, contact + 1.0)


def test_a_ball_hit_is_seen_when_frames_are_skipped():
    """A busy phone skips a frame now and then: the ball's path is followed by time."""
    seq, kp = standing()
    L = torso(kp)
    hand = kp[LANDMARKS["right_wrist"]]
    contact = 0.7
    top = hand + (0.0, -1.0 * L)

    def served(t):
        dt = t - contact
        if dt < 0:
            return top[0], top[1] + 5 * L * dt
        return top[0] + 25 * L * dt, top[1] - 8 * L * dt

    frames = ball_frames(seq, kp, served)
    for every in (3, 4):  # every third or fourth frame missing, starting here and there
        for skip in range(every):
            some = [f for k, f in enumerate(frames) if k % every != skip]
            assert ball.hit(some, seq, contact), (every, skip)
    # Not when the frames are too far apart to join.
    assert not ball.hit(frames[::3], seq, contact)


def test_a_ball_coming_down_and_caught_or_bounced_is_not_hit():
    seq, kp = standing()
    L = torso(kp)
    hand = kp[LANDMARKS["left_wrist"]]
    contact = 0.7

    def caught(t):  # tossed and caught: up and down at the toss's speed
        dt = t - contact
        return hand[0], hand[1] - 2 * L + 3 * L * dt * dt * 4

    assert not ball.hit(ball_frames(seq, kp, caught), seq, contact)
    feet = kp[LANDMARKS["left_ankle"]]

    def bounced(t):  # dropped, bounced near the feet, caught again
        dt = abs(t - contact)
        return hand[0] + 0.5 * L, feet[1] - 0.2 * L - 6 * L * dt

    assert not ball.hit(ball_frames(seq, kp, bounced), seq, contact)
    assert not ball.hit(ball_frames(seq, kp, lambda t: None), seq, contact)


def test_balls_lying_still_are_not_hit():
    seq, kp = standing()
    L = torso(kp)
    hand = kp[LANDMARKS["right_wrist"]]
    frames = ball_frames(seq, kp, lambda t: (hand[0] + L, hand[1] - L))
    assert any(f.blobs for f in frames)
    assert not ball.hit(frames, seq, 0.7)


def _rally(seed: int = 2):
    seq, _ = make_rally(DEMO_RALLY, seed=seed)
    shots = analyze(seq, AnalysisConfig()).shots
    by_speed = sorted(range(len(shots)), key=lambda k: shots[k].swing_speed_ms)
    return seq, [s.time_s for s in shots], by_speed


def test_swings_that_do_not_send_the_ball_away_are_dropped():
    seq, contacts, by_speed = _rally()
    hit = sorted(by_speed[2:])  # all but the two slowest swings
    frames = make_ball_frames(seq, [contacts[k] for k in hit], still=[(80, 60), (1200, 650)])
    result = analyze(seq, AnalysisConfig(), balls=frames)
    assert [s.time_s for s in result.shots] == [contacts[k] for k in hit]
    assert result.ball == {
        "frames": len(frames),
        "confirmed": len(hit),
        "dropped": 2,
        "seen": 1.0,
        "used": True,
    }
    # Taken from the pose when not given.
    seq.balls = frames
    assert [s.time_s for s in analyze(seq, AnalysisConfig()).shots] == [contacts[k] for k in hit]


def test_the_ball_is_ignored_unless_seen_in_most_swings():
    seq, contacts, by_speed = _rally()
    few = make_ball_frames(seq, [contacts[k] for k in sorted(by_speed[-2:])])
    result = analyze(seq, AnalysisConfig(), balls=few)
    assert [s.time_s for s in result.shots] == contacts
    assert result.ball["used"] is False and result.ball["confirmed"] == 2
    assert result.ball["seen"] < AnalysisConfig().ball_min_seen
    none = make_ball_frames(seq, [])
    assert len(analyze(seq, AnalysisConfig(), balls=none).shots) == len(contacts)
    all_hit = make_ball_frames(seq, contacts)
    result = analyze(seq, AnalysisConfig(use_ball=False), balls=all_hit)
    assert len(result.shots) == len(contacts) and result.ball is None
    assert analyze(seq, AnalysisConfig()).ball is None


def test_serve_practice_keeps_only_the_serves():
    """Serves, with the ball bounced a few seconds before each (no ball sent away)."""
    specs = [SwingSpec("groundstroke", "forehand", "topspin"), SwingSpec("overhead")] * 3
    seq, _ = make_rally(specs, interval_s=3.0, seed=4)
    cfg = AnalysisConfig()
    contacts = [s.time_s for s in analyze(seq, cfg).shots]
    assert len(contacts) == 6
    result = analyze(seq, cfg, balls=make_ball_frames(seq, contacts[1::2]))
    assert [s.time_s for s in result.shots] == contacts[1::2]
    assert [s.stroke for s in result.shots] == ["serve", "serve", "serve"]


def test_ball_frames_are_saved_with_the_pose(tmp_path):
    seq, contacts, _ = _rally()
    seq.balls = make_ball_frames(seq, contacts[:4], still=[(80, 60)])
    seq.save(tmp_path / "p.npz")
    back = PoseSequence.load(tmp_path / "p.npz")
    assert back.balls == seq.balls
    seq.balls = None
    seq.save(tmp_path / "q.npz")
    assert PoseSequence.load(tmp_path / "q.npz").balls is None


def test_a_phone_analysis_file_is_read_back(tmp_path):
    """scripts/phone_data.py: the phone's poses and ball spots give the same shots."""
    import importlib.util
    import json
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "scripts" / "phone_data.py"
    spec = importlib.util.spec_from_file_location("phone_data", path)
    phone_data = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(phone_data)

    seq, contacts, _ = _rally()
    balls = make_ball_frames(seq, contacts[2:])
    names = list(LANDMARKS)  # the phone's JOINT_NAMES
    index = [LANDMARKS[name] for name in names]
    frames = [
        [i / seq.fps, seq.keypoints[i, index].ravel().tolist(), None] for i in range(seq.num_frames)
    ]
    data = {
        "kind": "tennis-phone-analysis",
        "fps": seq.fps,
        "width": seq.width,
        "height": seq.height,
        "duration": (seq.num_frames - 1) / seq.fps,
        "joints": names,
        "config": {"handedness": "auto"},
        "frames": frames,
        "balls": [[f.t, [[b.x, b.y, b.size, b.aspect] for b in f.blobs]] for f in balls],
        "shots": [],
    }
    (tmp_path / "a.json").write_text(json.dumps(data), encoding="utf-8")
    back, back_balls, _ = phone_data.load(tmp_path / "a.json")
    assert back_balls == balls
    cfg = phone_data.config(data)
    want = [s.time_s for s in analyze(seq, cfg, balls=balls).shots]
    assert [s.time_s for s in analyze(back, cfg, balls=back_balls).shots] == want
    assert want == contacts[2:]
    # Version 2: a list of players, each with their frames and ball spots.
    nobody = [[t, None, None] for t, _, _ in frames]
    two = {
        **{k: v for k, v in data.items() if k not in ("frames", "balls")},
        "version": 2,
        "players": [
            {"p": 1, "frames": nobody, "balls": None},
            {"p": 2, "frames": frames, "balls": data["balls"]},
        ],
        "shots": [{"t": 1.0, "p": 1, "key": "serve||"}, {"t": 2.0, "p": 2, "key": "serve||"}],
    }
    (tmp_path / "b.json").write_text(json.dumps(two), encoding="utf-8")
    assert phone_data.players(tmp_path / "b.json") == 2
    second, second_balls, mine = phone_data.load(tmp_path / "b.json", 2)
    assert second_balls == balls and [s["t"] for s in mine["shots"]] == [2.0]
    assert [s.time_s for s in analyze(second, cfg, balls=second_balls).shots] == want
    first, first_balls, _ = phone_data.load(tmp_path / "b.json", 1)
    assert first_balls is None and analyze(first, cfg).shots == []
