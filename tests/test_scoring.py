import pytest

from tennis_ai.scoring import Match, MatchFormat


def play(match: Match, points: str) -> Match:
    for ch in points:
        match.point_won_by(0 if ch == "A" else 1)
    return match


def game(winner: str) -> str:
    return winner * 4


def test_point_names_and_deuce():
    m = Match()
    play(m, "AB")
    assert m.point_text() == "15-15"
    play(m, "ABAB")
    assert m.point_text() == "Deuce"
    play(m, "A")
    assert m.point_text() == "Ad A"
    play(m, "B")
    assert m.point_text() == "Deuce"
    play(m, "BB")
    assert m.games == (0, 1)


def test_no_ad_deciding_point():
    m = Match(MatchFormat(no_ad=True))
    play(m, "AAABBB")
    assert m.point_text().startswith("Deuce")
    play(m, "B")
    assert m.games == (0, 1)


def test_server_alternates_each_game():
    m = Match(first_server=0)
    assert m.server == 0
    play(m, game("A"))
    assert m.server == 1
    play(m, game("A"))
    assert m.server == 0


def test_set_needs_two_game_margin():
    m = Match()
    play(m, (game("A") + game("B")) * 5)  # 5-5
    play(m, game("A"))  # 6-5
    assert m.sets == []
    play(m, game("A"))  # 7-5
    assert m.sets == [(7, 5)]


def test_tiebreak_at_six_all_and_server_rotation():
    m = Match(first_server=0)
    play(m, (game("A") + game("B")) * 6)  # 6-6
    assert m.in_tiebreak
    first = m.server
    servers = []
    for _ in range(6):
        servers.append(m.server)
        play(m, "A")
    # First point by one player, then two each.
    assert servers == [first, 1 - first, 1 - first, first, first, 1 - first]
    play(m, "A")  # 7-0
    assert not m.in_tiebreak
    assert m.sets == [(7, 6)]
    assert m.server == 1 - first  # the tiebreak's first receiver serves the next set


def test_tiebreak_needs_two_point_margin():
    m = Match()
    play(m, (game("A") + game("B")) * 6)
    play(m, "AB" * 6)  # 6-6 in the tiebreak
    play(m, "A")
    assert m.in_tiebreak
    play(m, "A")
    assert m.sets == [(7, 6)]
    assert "7-6(6)" in m.score_text()


def test_best_of_three_match():
    m = Match()
    play(m, game("A") * 6)
    play(m, game("A") * 6)
    assert m.winner == 0
    assert m.sets == [(6, 0), (6, 0)]
    with pytest.raises(RuntimeError):
        m.point_won_by(1)


def test_match_tiebreak_in_final_set():
    m = Match(MatchFormat(final_set="match_tiebreak"))
    play(m, game("A") * 6 + game("B") * 6)  # one set each
    assert m.in_tiebreak
    play(m, "A" * 9)
    assert m.winner is None
    play(m, "A")
    assert m.winner == 0
    assert "[10-0]" in m.score_text()


def test_advantage_final_set():
    m = Match(MatchFormat(final_set="advantage"))
    play(m, game("A") * 6 + game("B") * 6)
    play(m, (game("A") + game("B")) * 6)  # 6-6 in the final set: no tiebreak
    assert not m.in_tiebreak
    play(m, game("A") * 2)
    assert m.winner == 0 and m.sets[-1] == (8, 6)


def test_undo():
    m = Match()
    play(m, game("A") + "AB")
    assert m.undo()
    assert m.points == (1, 0) and m.games == (1, 0)
    assert m.undo() and m.undo()
    assert m.games == (0, 0) and m.points == (3, 0)
