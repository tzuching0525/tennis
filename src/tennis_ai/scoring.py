"""Tennis match scoring: points, games, sets, tiebreaks, server rotation, undo."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Literal

FinalSet = Literal["tiebreak", "match_tiebreak", "advantage"]
_POINT_NAMES = ("0", "15", "30", "40")


@dataclass(frozen=True)
class MatchFormat:
    sets_to_win: int = 2  # 2 = best of three, 3 = best of five
    games_per_set: int = 6
    tiebreak_at: int | None = 6  # games all; None = advantage sets (no tiebreak)
    tiebreak_points: int = 7
    final_set: FinalSet = "tiebreak"
    match_tiebreak_points: int = 10
    no_ad: bool = False  # deciding point at deuce


@dataclass
class _State:
    sets: list[tuple[int, int]] = field(default_factory=list)
    tiebreak_scores: list[tuple[int, int] | None] = field(default_factory=list)
    games: list[int] = field(default_factory=lambda: [0, 0])
    points: list[int] = field(default_factory=lambda: [0, 0])
    server: int = 0
    tiebreak: Literal["none", "set", "match"] = "none"
    tiebreak_first_server: int | None = None
    winner: int | None = None


class Match:
    def __init__(
        self,
        fmt: MatchFormat | None = None,
        first_server: int = 0,
        names: tuple[str, str] = ("A", "B"),
    ) -> None:
        self.fmt = fmt or MatchFormat()
        self.names = names
        self._s = _State(server=first_server)
        self._history: list[_State] = []

    # ------------------------------------------------------------------ state
    @property
    def sets(self) -> list[tuple[int, int]]:
        return list(self._s.sets)

    @property
    def games(self) -> tuple[int, int]:
        return tuple(self._s.games)  # type: ignore[return-value]

    @property
    def points(self) -> tuple[int, int]:
        return tuple(self._s.points)  # type: ignore[return-value]

    @property
    def server(self) -> int:
        return self._s.server

    @property
    def in_tiebreak(self) -> bool:
        return self._s.tiebreak != "none"

    @property
    def winner(self) -> int | None:
        return self._s.winner

    def sets_won(self) -> tuple[int, int]:
        a = sum(1 for g in self._s.sets if g[0] > g[1])
        return a, len(self._s.sets) - a

    # ---------------------------------------------------------------- actions
    def point_won_by(self, player: int) -> None:
        if player not in (0, 1):
            raise ValueError("player must be 0 or 1")
        if self._s.winner is not None:
            raise RuntimeError("Match is already over")
        self._history.append(copy.deepcopy(self._s))
        s = self._s
        s.points[player] += 1
        if s.tiebreak != "none":
            self._tiebreak_point(player)
        else:
            self._game_point(player)

    def undo(self) -> bool:
        if not self._history:
            return False
        self._s = self._history.pop()
        return True

    # --------------------------------------------------------------- internals
    def _game_point(self, p: int) -> None:
        mine, theirs = self._s.points[p], self._s.points[1 - p]
        if self.fmt.no_ad:
            won = mine >= 4
        else:
            won = mine >= 4 and mine - theirs >= 2
        if won:
            self._game_won(p)

    def _game_won(self, p: int) -> None:
        s = self._s
        s.games[p] += 1
        s.points = [0, 0]
        s.server = 1 - s.server
        g, o = s.games[p], s.games[1 - p]
        tb_at = self._tiebreak_at()
        if tb_at is not None and s.games == [tb_at, tb_at]:
            self._start_tiebreak("set")
        elif g >= self.fmt.games_per_set and g - o >= 2:
            self._set_won(p, None)

    def _tiebreak_at(self) -> int | None:
        if self._is_final_set() and self.fmt.final_set == "advantage":
            return None
        return self.fmt.tiebreak_at

    def _is_final_set(self) -> bool:
        a, b = self.sets_won()
        return a == b == self.fmt.sets_to_win - 1

    def _start_tiebreak(self, kind: Literal["set", "match"]) -> None:
        self._s.tiebreak = kind
        self._s.tiebreak_first_server = self._s.server
        self._s.points = [0, 0]

    def _tiebreak_point(self, p: int) -> None:
        s = self._s
        target = (
            self.fmt.match_tiebreak_points if s.tiebreak == "match" else self.fmt.tiebreak_points
        )
        mine, theirs = s.points[p], s.points[1 - p]
        if mine >= target and mine - theirs >= 2:
            tb_score = (s.points[0], s.points[1])
            first = s.tiebreak_first_server
            kind = s.tiebreak
            s.tiebreak = "none"
            s.points = [0, 0]
            s.server = 1 - (first if first is not None else s.server)
            if kind == "match":
                s.games = [1, 0] if p == 0 else [0, 1]
            else:
                s.games[p] += 1
            self._set_won(p, tb_score)
            return
        # Server changes after the first point, then every two points.
        n = sum(s.points)
        first = s.tiebreak_first_server if s.tiebreak_first_server is not None else 0
        s.server = first if ((n + 1) // 2) % 2 == 0 else 1 - first

    def _set_won(self, p: int, tb_score: tuple[int, int] | None) -> None:
        s = self._s
        s.sets.append((s.games[0], s.games[1]))
        s.tiebreak_scores.append(tb_score)
        s.games = [0, 0]
        s.tiebreak_first_server = None
        if self.sets_won()[p] == self.fmt.sets_to_win:
            s.winner = p
        elif self._is_final_set() and self.fmt.final_set == "match_tiebreak":
            self._start_tiebreak("match")

    # ---------------------------------------------------------------- display
    def point_text(self) -> str:
        s = self._s
        if s.winner is not None:
            return ""
        a, b = s.points
        if s.tiebreak != "none":
            return f"{a}-{b}"
        if a >= 3 and b >= 3:
            if a == b:
                return "Deuce (決勝分)" if self.fmt.no_ad else "Deuce"
            leader = 0 if a > b else 1
            return f"Ad {self.names[leader]}"
        return f"{_POINT_NAMES[a]}-{_POINT_NAMES[b]}"

    def score_text(self) -> str:
        parts = []
        for (a, b), tb in zip(self._s.sets, self._s.tiebreak_scores, strict=True):
            parts.append(
                f"{a}-{b}"
                + (f"({min(tb)})" if tb and max(a, b) == self.fmt.games_per_set + 1 else "")
            )
            if tb and (a, b) in ((1, 0), (0, 1)):
                parts[-1] = f"[{tb[0]}-{tb[1]}]"
        s = self._s
        if s.winner is not None:
            return f"{' '.join(parts)}  勝者: {self.names[s.winner]}"
        if s.tiebreak != "match":
            parts.append(f"{s.games[0]}-{s.games[1]}")
        label = "搶十" if s.tiebreak == "match" else ("搶七" if s.tiebreak == "set" else "")
        return f"{' '.join(parts)} | {label}{self.point_text()} | 發球: {self.names[s.server]}"
