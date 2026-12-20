"""Where the ball is, who sent it away, and shots counted from it (ball.py, analyze_people)."""

import math
from dataclasses import replace

import numpy as np
import pytest

from tennis_ai import ball, learned
from tennis_ai.config import AnalysisConfig
from tennis_ai.pipeline import analyze, analyze_people, ball_side, ball_x_at
from tennis_ai.pose import LANDMARKS, PoseSequence
from tennis_ai.synthetic import DEMO_RALLY, SwingSpec, make_ball_frames, make_rally

W, H = 1280, 720
TREES = (40, 60, 30)
FENCE = (40, 60, 90)
COURT = (60, 90, 150)


def scene() -> np.ndarray:
    img = np.zeros((H, W, 3), np.uint8)
    img[: H // 3] = TREES
    img[H // 3 : H // 2] = FENCE
    img[H // 2 :] = COURT
    return img


def disc(img: np.ndarray, x: float, y: float, r: float, colour) -> None:
    yy, xx = np.ogrid[: img.shape[0], : img.shape[1]]
    img[(xx - x) ** 2 + (yy - y) ** 2 <= r * r] = colour


def find(frames) -> list[ball.BallFrame]:
    finder = ball.BallFinder(frames[0].shape[1], frames[0].shape[0])
    for i, img in enumerate(frames):
        finder.add(i / 30, img)
    return finder.finish()


def test_both_ways_of_finding_regions_agree():
    rng = np.random.default_rng(3)
    for _ in range(5):
        mask = rng.random((60, 80)) < 0.3
        assert sorted(ball.components(mask)) == sorted(ball.components(mask, fast=False))


def test_the_phone_has_the_same_net():
    assert ball.PHONE_NET.read_text(encoding="utf-8") == ball.phone_net()


def test_the_ball_is_found_and_told_from_other_things_that_moved():
    """A yellow ball and a white one (far away, its colour lost) are kept, where
    they are; a grey square moving as fast, a red ball and a big blob are not."""
    frames = []
    for i in range(12):
        img = scene()
        disc(img, 300 + 12 * i, 500 - 4 * i, 3, (215, 235, 90))
        disc(img, 900 - 10 * i, 300, 2.5, (245, 250, 245))
        img[600:618, 100 + 12 * i : 118 + 12 * i] = (200, 200, 200)
        disc(img, 600 + 12 * i, 650, 4, (230, 60, 60))
        disc(img, 700, 450 + 12 * i, 30, (230, 230, 120))
        frames.append(img)
    found = find(frames)
    assert [f.t for f in found] == pytest.approx([i / 30 for i in range(12)])
    looked = found[ball.GAP : -ball.GAP]
    assert all(not f.blobs for f in found[: ball.GAP] + found[-ball.GAP :])
    for k, f in enumerate(looked, start=ball.GAP):
        ok = [b for b in f.blobs if b.score > 0]
        want = sorted([(300 + 12 * k, 500 - 4 * k), (900 - 10 * k, 300)])
        assert sorted((round(b.x), round(b.y)) for b in ok) == want, k


def test_the_camera_moving_makes_no_ball():
    rng = np.random.default_rng(1)
    big = rng.integers(0, 256, (H // 8 + 8, W // 8 + 8, 3)).astype(np.uint8)
    big = np.kron(big, np.ones((8, 8, 1), np.uint8))  # blocks of 8 x 8 pixels
    frames = [big[2 * i : 2 * i + H, 3 * i : 3 * i + W] for i in range(10)]
    assert not any(f.blobs for f in find(frames))


def test_a_frame_too_big_is_looked_at_scaled_down():
    img = np.zeros((1080, 1920, 3), np.uint8)
    img[:] = COURT
    frames = []
    for i in range(8):
        f = img.copy()
        disc(f, 600 + 18 * i, 700, 4, (215, 235, 90))
        frames.append(f)
    found = find(frames)
    blobs = [b for f in found for b in f.blobs]
    assert blobs and all(b.score > 0 for b in blobs)
    k = ball.GAP
    assert found[k].blobs[0].x == pytest.approx(600 + 18 * k, abs=1.5)
    assert found[k].blobs[0].y == pytest.approx(700, abs=1.5)


def standing(dx: float = 0.0) -> PoseSequence:
    """A player standing still for 4 s, dx pixels to the side."""
    seq, _ = make_rally([SwingSpec("groundstroke", "forehand", "topspin")], seed=1)
    kp = seq.keypoints[0] + (dx, 0.0)
    return PoseSequence(np.repeat(kp[None], 120, axis=0), 30.0, W, H)


def blobs_on(path, frames: int = 120, fps: float = 30.0) -> list[ball.BallFrame]:
    """Ball frames with the ball at path(t) (None: not there)."""
    out = []
    for k in range(frames):
        p = path(k / fps)
        out.append(ball.BallFrame(k / fps, () if p is None else (ball.Blob(*p, 40.0, 3.0),)))
    return out


def wrist(seq: PoseSequence, name: str = "right_wrist") -> np.ndarray:
    return seq.keypoints[0][LANDMARKS[name]]


def torso(seq: PoseSequence) -> float:
    return ball._hip_and_torso(seq.keypoints[0])[2]


def sent_away(seq: PoseSequence, at: float, vx: float = 10.0, vy: float = -3.0):
    """The ball leaving the right hand at `at` (torso lengths a second)."""
    hand, L = wrist(seq), torso(seq)

    def path(t):
        if not 0 <= t - at <= 0.4:
            return None
        return hand[0] + vx * L * (t - at), hand[1] - 0.5 * L + vy * L * (t - at)

    return path


def test_a_hit_is_given_to_who_sent_the_ball_away():
    left, right = standing(-350.0), standing(250.0)
    frames = blobs_on(sent_away(right, 1.5))
    hits = ball.hits(frames, [left, right])
    # When it left: the track followed back to the hand.
    assert [h.person for h in hits] == [1] and 1.25 <= hits[0].t <= 1.5
    assert hits[0].reach < 1.0 and len(hits[0].track) >= ball.MIN_TRACK
    assert ball.hits(frames, [left]) == []  # nobody there to hit it
    assert ball.hits([], [left]) == [] and ball.hits(frames, []) == []


def test_a_hit_is_seen_when_frames_are_skipped():
    """A busy phone skips a frame now and then: the ball is followed by time."""
    seq = standing()
    frames = blobs_on(sent_away(seq, 1.5))
    for every in (3, 4):
        for skip in range(every):
            some = [f for k, f in enumerate(frames) if k % every != skip]
            assert len(ball.hits(some, [seq])) == 1, (every, skip)
    assert ball.hits(frames[::4], [seq]) == []  # too far apart to join


def test_tosses_bounces_and_balls_coming_in_are_not_hits():
    seq = standing()
    hand, L = wrist(seq, "left_wrist"), torso(seq)
    served = sent_away(seq, 2.0)

    def serve(t):  # bounced at 0.3 s, tossed at 1.2 s, hit at 2.0 s
        x = hand[0] - 0.4 * L  # in front of the body, not along the arm
        if 0.3 <= t <= 0.6:
            return x, hand[1] + 8 * L * (t - 0.3)
        if 1.2 <= t <= 1.5:
            return x, hand[1] - 8 * L * (t - 1.2)
        return served(t)

    assert [round(h.t) for h in ball.hits(blobs_on(serve), [seq])] == [2]
    # Without the serve the toss is the ball sent away; the ball sent straight
    # down (bounced) never is.
    toss = blobs_on(lambda t: serve(t) if t < 1.6 else None)
    assert [round(h.t, 1) for h in ball.hits(toss, [seq])] == [1.2]
    bounce = blobs_on(lambda t: serve(t) if t < 1.0 else None)
    assert ball.hits(bounce, [seq]) == []

    def caught(t):  # coming down into the hand
        return (hand[0], hand[1] - 3 * L + 6 * L * t) if t <= 0.5 else None

    assert ball.hits(blobs_on(caught), [seq]) == []
    feet = seq.keypoints[0][LANDMARKS["left_ankle"]]

    def rolling(t):  # along the ground at the feet
        return feet[0] + 4 * L * t - L, feet[1] + 0.1 * L

    assert ball.hits(blobs_on(rolling), [seq]) == []


def test_balls_lying_still_or_unlikely_are_not_hits():
    seq = standing()
    hand, L = wrist(seq), torso(seq)
    assert ball.hits(blobs_on(lambda t: (hand[0] + L, hand[1] - L)), [seq]) == []
    frames = blobs_on(sent_away(seq, 1.5))
    unlikely = [
        ball.BallFrame(f.t, tuple(ball.Blob(b.x, b.y, b.area, -3.0) for b in f.blobs))
        for f in frames
    ]
    assert ball.hits(unlikely, [seq]) == []  # no likely ball to start a track from


def test_only_one_hit_at_a_time():
    """Two people the ball passes near at once: the one nearest the ball."""
    a, b = standing(0.0), standing(40.0)
    hits = ball.hits(blobs_on(sent_away(a, 1.5)), [a, b])
    assert len(hits) == 1 and hits[0].person == 0


def sideways_toss(seq: PoseSequence):
    """A serve whose toss looks slanted (the camera turning): up from the left
    hand at 0.5 s, back down by the right hand at 1.3 s, sent away at 1.4 s."""
    hand, L = wrist(seq, "left_wrist"), torso(seq)

    def toss(s):
        return hand[0] + 3 * L * s, hand[1] - 8 * L * s + 9 * L * s * s

    top = toss(0.8)

    def path(t):
        if 0.5 <= t <= 1.3:
            return toss(t - 0.5)
        if 1.4 <= t <= 1.8:
            return top[0] + 8 * L * (t - 1.4), top[1] - 4 * L * (t - 1.4)
        return None

    return blobs_on(path)


def serving(raised: bool) -> PoseSequence:
    """Standing, the left hand held out to the side (to toss), the right one up
    above the head (raised) or down."""
    seq = standing()
    kp, L = seq.keypoints.copy(), torso(seq)
    shoulder = seq.keypoints[0][LANDMARKS["right_shoulder"]]
    kp[:, LANDMARKS["left_elbow"]] = kp[0][LANDMARKS["left_shoulder"]] + (2.15 * L, 1.05 * L)
    kp[:, LANDMARKS["left_wrist"]] = shoulder + (3.5 * L, 0.6 * L)
    if raised:
        kp[:, LANDMARKS["right_elbow"]] = shoulder + (0.25 * L, -0.85 * L)
        kp[:, LANDMARKS["right_wrist"]] = shoulder + (0.45 * L, -1.75 * L)
    return PoseSequence(kp, seq.fps, seq.width, seq.height)


def toss_in_pieces(seq: PoseSequence, rise: float = 4.0):
    """A toss from the left hand at 0.5 s (the higher the larger rise), lost
    from sight for a moment on the way, coming down by the right hand at 1.3 s,
    sent away from there at 1.4 s."""
    hand, L = wrist(seq, "left_wrist"), torso(seq)
    top = wrist(seq) + (0.45 * L, -0.35 * L)

    def toss(s):
        u = s / 0.8
        return hand[0] + (top[0] - hand[0]) * u, hand[1] + (top[1] - hand[1]) * u - rise * L * s * (
            0.8 - s
        )

    def path(t):
        if 0.5 <= t <= 0.75 or 0.85 <= t <= 1.3:
            return toss(t - 0.5)
        if 1.4 <= t <= 1.8:
            return top[0] + 8 * L * (t - 1.4), top[1] - 2 * L * (t - 1.4)
        return None

    return blobs_on(path)


def in_two_pieces(seq: PoseSequence):
    """A ball sent away at 1.5 s, slowly, its path lost for 0.15 s on the way."""
    hand, L = wrist(seq), torso(seq)

    def path(t):
        s = t - 1.5
        if 0 <= s <= 0.3 or 0.45 <= s <= 0.8:
            return hand[0] + 5 * L * s, hand[1] - 0.5 * L - 2 * L * s
        return None

    return blobs_on(path)


def test_a_toss_seen_slanted_and_a_path_seen_in_two_pieces_are_one_hit():
    seq = standing()
    rally = ball.Rally(sideways_toss(seq), [seq])
    events = [e for tr in rally.paths for e in [ball._leaving(tr, rally.poses)] if e]
    assert len(events) == 2 and not ball._upright(events[0], up=True)
    # The toss came back to the server: not a hit, the serve is.
    assert events[0].t < 0.6 and [h.t for h in rally.hits()] == [events[1].t]
    assert 1.1 <= events[1].t <= 1.4
    rally = ball.Rally(in_two_pieces(seq), [seq])
    events = [e for tr in rally.paths for e in [ball._leaving(tr, rally.poses)] if e]
    assert len(events) == 2 and events[1].t - events[0].t > ball.SAME_PERSON_S
    assert [h.t for h in rally.hits()] == [events[0].t]


def test_a_toss_seen_in_pieces_is_no_hit_before_a_serve():
    """Lost from sight on the way, a ball is taken to come back to the one who
    sent it only when they hit it next above their head (a serve): otherwise
    it may have gone over the net and back."""
    for raised, rise in ((True, 4.0), (False, 8.0)):
        seq = serving(raised)
        rally = ball.Rally(toss_in_pieces(seq, rise), [seq])
        events = [e for tr in rally.paths for e in [ball._leaving(tr, rally.poses)] if e]
        events.sort(key=lambda e: e.t)
        toss, serve = events[0], events[-1]
        assert len(rally.paths) >= 3 and not ball._upright(toss, up=True)
        assert not ball._caught(toss, serve, rally.poses)
        assert ball._above_head(serve, rally.poses) == raised
        assert [h.t for h in rally.hits()] == ([serve.t] if raised else [toss.t, serve.t])


def _rally(seed: int = 2):
    seq, _ = make_rally(DEMO_RALLY, seed=seed)
    shots = analyze(seq, AnalysisConfig()).shots
    return seq, [s.time_s for s in shots]


def test_shots_are_counted_from_the_ball():
    seq, contacts = _rally()
    hit = contacts[2:]  # the first two swings sent nothing away
    seq.balls = make_ball_frames(seq, hit, still=[(80, 60), (1200, 650)])
    result = analyze_people([seq])[0]
    assert [s.time_s for s in result.shots] == pytest.approx(hit, abs=0.25)
    assert all(s.ball_seen for s in result.shots)
    check = {"hits": len(hit), "swings": len(contacts), "with_swing": 1.0, "used": True}
    assert {k: result.ball[k] for k in check} == check
    # The same swings, said to be the same strokes (the rules: the learned
    # stroke type also sees when the ball came back, below).
    rules = AnalysisConfig(classifier="rules")
    want = [s.label() for s in analyze(seq, rules).shots[2:]]
    assert [s.label() for s in analyze_people([seq], rules)[0].shots] == want
    mine = [s.time_s for s in result.shots]
    since = [s.model_inputs[-1] for s in result.shots]
    want = [learned.since_opponent(t, mine, result.ball["back"]) for t in mine]
    assert since == pytest.approx(want, nan_ok=True) and any(math.isfinite(v) for v in since)
    # The ball comes down to the racket before each hit (from the toss, 0.3 s):
    # where it is seen long enough, between two hits at most RALLY_S apart,
    # someone sent it back.
    back = result.ball["back"]
    assert len(back) >= 3
    for t in back:
        b = min(h for h in hit if h > t)
        a = max(h for h in hit if h < t)
        assert 0.2 <= b - t <= 0.35 and b - a <= ball.RALLY_S


def test_a_swing_whose_ball_is_seen_leaving_is_a_shot():
    """The ball hit away from the camera leaves the hand too slowly to be a
    hit; seen going away from the player swinging then, it still counts."""
    seq = standing()
    frames = blobs_on(sent_away(seq, 1.5, 2.5, -1.0))
    assert ball.hits(frames, [seq]) == []
    rally = ball.Rally(frames, [seq])
    track = rally.sent(0, 1.5)
    assert track is not None and 1.5 <= track[0][0] <= 1.5 + ball.SENT_FROM_S[1]
    assert rally.going(track, 0) >= ball.AWAY_SPEED
    assert rally.sent(0, 2.5) is None  # it left long before
    assert ball.Rally(blobs_on(lambda t: None), [seq]).sent(0, 1.5) is None
    unlikely = [
        ball.BallFrame(f.t, tuple(ball.Blob(b.x, b.y, b.area, -1.5) for b in f.blobs))
        for f in frames
    ]
    assert ball.Rally(unlikely, [seq]).sent(0, 1.5) is None
    # In a rally: the second swing's ball, seen only leaving slowly.
    seq, contacts = _rally()
    hit = contacts[2:]
    seq.balls = make_ball_frames(seq, hit, away=contacts[1:2])
    result = analyze_people([seq])[0]
    assert result.ball["hits"] == len(hit)
    assert [s.time_s for s in result.shots] == pytest.approx(contacts[1:], abs=0.25)
    assert all(s.ball_seen for s in result.shots)


def test_the_ball_coming_back_is_the_opponents_shot():
    """Hit at 0.5 s and 3 s; at 2 s it comes back from far away."""
    seq = standing()
    hand, L = wrist(seq), torso(seq)
    first, then = sent_away(seq, 0.5), sent_away(seq, 3.0)

    def rally(seen_for: float = 0.4, speed: float = 12.0, start=(6.0, -2.0)):
        """The ball seen from 2 s for seen_for, from start (torso lengths from
        the hand) towards the hand at speed."""
        p0 = hand + np.array(start) * L
        toward = (hand - p0) / np.linalg.norm(hand - p0)

        def path(t):
            if 2.0 <= t <= 2.0 + seen_for:
                return tuple(p0 + speed * L * (t - 2.0) * toward)
            return first(t) or then(t)

        return ball.Rally(blobs_on(path), [seq])

    r = rally()
    side = [h.t for h in r.hits()]
    assert side == pytest.approx([0.5, 3.0], abs=0.1)
    assert r.came_back(0, side, []) == pytest.approx([2.0])
    assert r.came_back(0, side, [2.2]) == []  # someone followed sent it back
    assert r.came_back(0, [-1.5, 3.0], []) == []  # too long between: not one rally
    assert r.came_back(0, [1.8, 3.0], []) == []  # too soon after the hit
    assert r.came_back(0, [3.0], []) == [] and r.came_back(0, [], []) == []
    # Seen too briefly, coming too slowly, or going away: not coming back.
    for other in (rally(seen_for=0.2), rally(speed=2.0), rally(speed=-8.0, start=(-1.5, -0.5))):
        assert len(other.paths) == 3 and other.came_back(0, side, []) == []


def test_who_is_on_whose_side():
    """The one who hit the ball most, and who sent it away from them, are on one
    side; the others on the other (pipeline.came_back)."""
    from tennis_ai.pipeline import came_back

    class Rally:
        def going(self, track, p):
            return track  # how fast the ball went away from p

        def came_back(self, p, side, other):
            return p, side, other

    counted = [(1.0, 0, None), (2.0, 1, 3.0), (3.0, 0, None), (4.0, 1, -1.0), (5.0, 2, None)]
    assert came_back(Rally(), counted) == (0, [1.0, 2.0, 3.0], [4.0, 5.0])
    assert came_back(Rally(), [(1.0, 1, None), (2.0, 0, 5.0)]) == (0, [2.0], [1.0])
    assert came_back(Rally(), []) == []


def test_a_hit_without_a_swing_is_a_shot_too():
    seq, contacts = _rally()
    between = (contacts[3] + contacts[4]) / 2
    seq.balls = make_ball_frames(seq, [*contacts, between])
    times = [s.time_s for s in analyze_people([seq])[0].shots]
    assert len(times) == len(contacts) + 1
    assert min(abs(t - between) for t in times) < 0.25


def test_balls_passing_far_behind_are_not_hits():
    """Balls of another court passing the player between the swings: small
    ones are not hits; when most hits come without a swing, the motion counts."""
    seq, contacts = _rally()
    between = [(a + b) / 2 for a, b in zip(contacts, contacts[1:], strict=False)]
    real, passing = make_ball_frames(seq, contacts), make_ball_frames(seq, between)

    def both(frames, others, area):
        return [
            ball.BallFrame(f.t, f.blobs + tuple(replace(b, area=area) for b in g.blobs))
            for f, g in zip(frames, others, strict=True)
        ]

    seq.balls = both(real, passing, 1.0)  # far away: a few pixels
    result = analyze_people([seq])[0]
    assert [s.time_s for s in result.shots] == pytest.approx(contacts, abs=0.25)
    assert result.ball["hits"] == len(contacts) and result.ball["with_swing"] < 0.6
    seq.balls = both(make_ball_frames(seq, contacts[:1]), passing, 40.0)
    result = analyze_people([seq])[0]
    assert not result.ball["used"] and result.ball["with_swing"] < 0.15
    assert [s.time_s for s in result.shots] == contacts


def test_without_enough_of_the_ball_the_motion_counts():
    seq, contacts = _rally()
    seq.balls = make_ball_frames(seq, contacts[:2])
    result = analyze_people([seq])[0]
    assert [s.time_s for s in result.shots] == contacts
    assert result.ball == {"hits": 2, "swings": len(contacts), "with_swing": 1.0, "used": False}
    assert all(s.ball_seen is None for s in result.shots)
    seq.balls = make_ball_frames(seq, [])
    assert [s.time_s for s in analyze_people([seq])[0].shots] == contacts
    seq.balls = make_ball_frames(seq, contacts[2:])
    result = analyze_people([seq], AnalysisConfig(use_ball=False))[0]
    assert len(result.shots) == len(contacts) and result.ball is None
    seq.balls = None
    assert analyze_people([seq])[0].ball is None


def test_serve_practice_counts_the_serves_only():
    """Swings between the serves that hit nothing; before each serve the ball
    is bounced and tossed."""
    specs = [SwingSpec("groundstroke", "forehand", "topspin"), SwingSpec("overhead")] * 3
    seq, _ = make_rally(specs, interval_s=3.0, seed=4)
    contacts = [s.time_s for s in analyze(seq, AnalysisConfig()).shots]
    assert len(contacts) == 6
    serves = contacts[1::2]
    seq.balls = make_ball_frames(
        seq, serves, tossed=[t - 0.8 for t in serves], bounced=[t - 2.5 for t in serves]
    )
    result = analyze_people([seq])[0]
    assert [s.time_s for s in result.shots] == pytest.approx(serves, abs=0.25)
    assert [s.stroke for s in result.shots] == ["serve", "serve", "serve"]


def test_everyone_gets_their_own_hits():
    near, _ = make_rally(DEMO_RALLY, seed=2)
    far = PoseSequence(near.keypoints * 0.5 + (-50.0, 20.0), near.fps, near.width, near.height)
    a = [s.time_s for s in analyze(near, AnalysisConfig()).shots]
    b = [s.time_s for s in analyze(far, AnalysisConfig()).shots]
    hits_a, hits_b = a[::2], b[1::2]  # in turns
    frames = make_ball_frames(near, hits_a)
    other = make_ball_frames(far, hits_b, leave_torso_per_s=20.0)
    both = [ball.BallFrame(f.t, f.blobs + g.blobs) for f, g in zip(frames, other, strict=False)]
    near.balls = far.balls = both
    first, second = analyze_people([near, far])
    assert [s.time_s for s in first.shots] == pytest.approx(hits_a, abs=0.25)
    assert [s.time_s for s in second.shots] == pytest.approx(hits_b, abs=0.25)


def test_ball_frames_are_saved_with_the_pose(tmp_path):
    seq, contacts = _rally()
    seq.balls = make_ball_frames(seq, contacts[:4], still=[(80, 60)])
    seq.save(tmp_path / "p.npz")
    back = PoseSequence.load(tmp_path / "p.npz")
    assert back.balls == seq.balls
    seq.balls = None
    seq.save(tmp_path / "q.npz")
    assert PoseSequence.load(tmp_path / "q.npz").balls is None


def test_a_phone_analysis_file_is_read_back(tmp_path, capsys):
    """scripts/phone_data.py: the phone's poses and ball spots give the same shots."""
    import importlib.util
    import json
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "scripts" / "phone_data.py"
    spec = importlib.util.spec_from_file_location("phone_data", path)
    phone_data = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(phone_data)

    seq, contacts = _rally()
    balls = make_ball_frames(seq, contacts[2:])
    names = list(LANDMARKS)  # the phone's JOINT_NAMES
    index = [LANDMARKS[name] for name in names]
    frames = [
        [i / seq.fps, seq.keypoints[i, index].ravel().tolist(), None] for i in range(seq.num_frames)
    ]
    nobody = [[t, None, None] for t, _, _ in frames]
    data = {
        "kind": "tennis-phone-analysis",
        "version": 3,
        "name": "a.mp4",
        "fps": seq.fps,
        "width": seq.width,
        "height": seq.height,
        "duration": (seq.num_frames - 1) / seq.fps,
        "joints": names,
        "config": {"handedness": "auto"},
        "players": [{"p": 1, "frames": frames}, {"p": 2, "frames": nobody}],
        "balls": [[f.t, [[b.x, b.y, b.area, b.score] for b in f.blobs]] for f in balls],
        "shots": [{"t": 1.0, "p": 1, "key": "serve||"}, {"t": 2.0, "p": 2, "key": "serve||"}],
    }
    (tmp_path / "a.json").write_text(json.dumps(data), encoding="utf-8")
    assert phone_data.players(tmp_path / "a.json") == 2
    back, back_balls, mine = phone_data.load(tmp_path / "a.json", 1)
    assert back_balls == balls and [s["t"] for s in mine["shots"]] == [1.0]
    cfg = phone_data.config(data)
    back.balls = back_balls
    seq.balls = balls
    want = [s.time_s for s in analyze_people([seq], cfg)[0].shots]
    assert [s.time_s for s in analyze_people([back], cfg)[0].shots] == want
    assert want == pytest.approx(contacts[2:], abs=0.25)
    phone_data.report(tmp_path / "a.json", hits=True)
    assert "sent away" in capsys.readouterr().out
    # An older file: its ball spots are left out.
    old = {**data, "version": 2}
    (tmp_path / "b.json").write_text(json.dumps(old), encoding="utf-8")
    assert phone_data.load(tmp_path / "b.json", 1)[1] is None


def test_forehand_or_backhand_is_where_the_ball_was_when_hit():
    """The player's right is a right-handed player's forehand: seen from
    behind that is the picture's right, from the front (a far player) its left."""
    kp = np.full((30, 33, 2), np.nan)
    for name, (x, y) in {
        "left_hip": (480, 600),
        "right_hip": (520, 600),
        "left_shoulder": (470, 500),
        "right_shoulder": (530, 500),
    }.items():
        kp[:, LANDMARKS[name]] = (x, y)
    seq = PoseSequence(kp, 30.0, 1280, 720)  # hips at x 500, torso 100 px
    right, left = AnalysisConfig(handedness="right"), AnalysisConfig(handedness="left")
    assert ball_side(seq, 0.5, 560.0, False, right) == "forehand"
    assert ball_side(seq, 0.5, 440.0, False, right) == "backhand"
    assert ball_side(seq, 0.5, 560.0, True, right) == "backhand"  # facing the camera
    assert ball_side(seq, 0.5, 560.0, False, left) == "backhand"
    assert ball_side(seq, 0.5, 520.0, False, right) is None  # too near the middle
    assert ball_side(seq, 0.5, math.nan, False, right) is None
    # Where the ball was then: its track after, followed back.
    assert ball_x_at(((1.0, 110.0, 50.0), (1.1, 130.0, 40.0)), 0.95) == pytest.approx(100.0)
    assert ball_x_at(((1.0, 110.0, 50.0),), 0.95) == 110.0
    assert math.isnan(ball_x_at((), 0.95))
