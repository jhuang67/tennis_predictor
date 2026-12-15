"""Markov model of a tennis match: win probability from any score.

Markov assumption: only the current score matters, not how we got there. Given
  pa = probability player A wins a point on A's serve
  pb = probability player B wins a point on B's serve
we compute forward through every possible remaining score using the rules:
point -> game -> set (tiebreak at 6-6) -> match.

All functions are memoised (lru_cache) because the same scores are reached many ways.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache


@cache
def game_prob(p: float, server_pts: int = 0, returner_pts: int = 0) -> float:
    """P(server wins the game) given they win each point with probability p."""
    s, r = server_pts, returner_pts
    if s >= 4 and s - r >= 2:
        return 1.0
    if r >= 4 and r - s >= 2:
        return 0.0
    if s >= 3 and r >= 3:
        # Deuce: need two points in a row. Closed form avoids infinite recursion.
        deuce = p * p / (p * p + (1 - p) * (1 - p))
        if s == r:
            return deuce
        return p + (1 - p) * deuce if s > r else p * deuce
    return p * game_prob(p, s + 1, r) + (1 - p) * game_prob(p, s, r + 1)


def tiebreak_server_is_first(points_played: int) -> bool:
    """In a tiebreak the first server serves 1 point, then players alternate every 2 points."""
    return ((points_played + 1) // 2) % 2 == 0


@cache
def tiebreak_prob(pa: float, pb: float, a_pts: int, b_pts: int, a_served_first: bool,
                  target: int = 7) -> float:
    """P(A wins the tiebreak) from tiebreak score a_pts-b_pts."""
    if a_pts >= target and a_pts - b_pts >= 2:
        return 1.0
    if b_pts >= target and b_pts - a_pts >= 2:
        return 0.0

    def a_wins_point(k: int) -> float:
        a_serves = tiebreak_server_is_first(k) == a_served_first
        return pa if a_serves else 1 - pb

    if a_pts == b_pts and a_pts >= target - 1:
        # Tied near the end: A must win two in a row. The serve pattern repeats every
        # 4 points, so solve the two alternating tie states together.
        k = a_pts + b_pts

        def two(k0: int) -> tuple[float, float]:
            q1, q2 = a_wins_point(k0), a_wins_point(k0 + 1)
            return q1 * q2, q1 * (1 - q2) + (1 - q1) * q2  # (win both, split)

        w0, s0 = two(k)
        w2, s2 = two(k + 2)
        return (w0 + s0 * w2) / (1 - s0 * s2)

    q = a_wins_point(a_pts + b_pts)
    return (q * tiebreak_prob(pa, pb, a_pts + 1, b_pts, a_served_first, target)
            + (1 - q) * tiebreak_prob(pa, pb, a_pts, b_pts + 1, a_served_first, target))


def _set_over(ga: int, gb: int) -> bool:
    return (ga >= 6 and ga - gb >= 2) or (gb >= 6 and gb - ga >= 2) or ga == 7 or gb == 7


# Set outcome as 4 probabilities: (A wins & A serves next set first, A wins & B serves next,
#                                  B wins & A serves next,          B wins & B serves next)
SetOutcome = tuple[float, float, float, float]


@cache
def set_outcome(pa: float, pb: float, ga: int, gb: int, a_serving: bool, pts_a: int = 0,
                pts_b: int = 0, tb_target: int = 7) -> SetOutcome:
    """Outcome of the current set from games ga-gb and point score pts_a-pts_b.

    a_serving: A is serving this game (in a tiebreak: A served its first point).
    """
    if ga == 6 and gb == 6:
        p = tiebreak_prob(pa, pb, pts_a, pts_b, a_serving, tb_target)
        # Whoever received first in the tiebreak serves first in the next set.
        next_a = not a_serving
        return (p, 0.0, 1 - p, 0.0) if next_a else (0.0, p, 0.0, 1 - p)

    g = game_prob(pa, pts_a, pts_b) if a_serving else 1 - game_prob(pb, pts_b, pts_a)
    total = [0.0, 0.0, 0.0, 0.0]
    for a_won, prob in ((True, g), (False, 1 - g)):
        nga, ngb = ga + a_won, gb + (not a_won)
        next_a = not a_serving  # serve alternates every game
        if _set_over(nga, ngb):
            idx = (0 if a_won else 2) + (0 if next_a else 1)
            total[idx] += prob
        else:
            sub = set_outcome(pa, pb, nga, ngb, next_a, 0, 0, tb_target)
            for j in range(4):
                total[j] += prob * sub[j]
    return tuple(total)


@cache
def _match_from_set_start(pa: float, pb: float, sa: int, sb: int, a_serving: bool,
                          best_of: int, final_tb: int) -> float:
    need = best_of // 2 + 1
    if sa == need:
        return 1.0
    if sb == need:
        return 0.0
    tb = final_tb if sa == sb == need - 1 else 7
    return _combine(pa, pb, sa, sb, set_outcome(pa, pb, 0, 0, a_serving, 0, 0, tb), best_of,
                    final_tb)


def _combine(pa, pb, sa, sb, outcome: SetOutcome, best_of, final_tb) -> float:
    a_next_set = (True, False, True, False)
    a_won_set = (True, True, False, False)
    return sum(
        prob * _match_from_set_start(pa, pb, sa + a_won_set[i], sb + (not a_won_set[i]),
                                     a_next_set[i], best_of, final_tb)
        for i, prob in enumerate(outcome) if prob > 0
    )


@dataclass(frozen=True)
class Score:
    """A live score. Points are counted 0,1,2,3,... (0,15,30,40 = 0,1,2,3).

    In a tiebreak (games 6-6) points are the tiebreak points.
    `a_serving` = A is serving the current point.
    """

    sets_a: int = 0
    sets_b: int = 0
    games_a: int = 0
    games_b: int = 0
    points_a: int = 0
    points_b: int = 0
    a_serving: bool = True
    best_of: int = 3
    final_set_tiebreak_to: int = 7  # Grand Slams use a 10-point tiebreak at 6-6 in the final set

    def validate(self) -> None:
        need = self.best_of // 2 + 1
        if self.best_of not in (3, 5):
            raise ValueError("best_of must be 3 or 5")
        if not (0 <= self.sets_a <= need and 0 <= self.sets_b <= need):
            raise ValueError("invalid set score")
        if self.sets_a == need and self.sets_b == need:
            raise ValueError("both players cannot have won the match")
        if min(self.games_a, self.games_b, self.points_a, self.points_b) < 0:
            raise ValueError("scores cannot be negative")
        if self.games_a > 7 or self.games_b > 7 or _set_over(self.games_a, self.games_b):
            raise ValueError("game score is a finished set; record it in sets instead")


def win_probability(score: Score, pa: float, pb: float) -> float:
    """P(player A wins the match) from `score`."""
    score.validate()
    pa, pb = round(pa, 6), round(pb, 6)  # stable cache keys
    need = score.best_of // 2 + 1
    if score.sets_a == need:
        return 1.0
    if score.sets_b == need:
        return 0.0
    final = score.sets_a == score.sets_b == need - 1
    tb = score.final_set_tiebreak_to if final else 7
    a_serving = score.a_serving
    if score.games_a == 6 and score.games_b == 6:
        # Convert "who serves now" into "who served the tiebreak's first point".
        played = score.points_a + score.points_b
        a_serving = score.a_serving == tiebreak_server_is_first(played)
    outcome = set_outcome(pa, pb, score.games_a, score.games_b, a_serving, score.points_a,
                          score.points_b, tb)
    return _combine(pa, pb, score.sets_a, score.sets_b, outcome, score.best_of,
                    score.final_set_tiebreak_to)


def fit_serve_probs(base_a: float, base_b: float, target: float, best_of: int = 3,
                    final_set_tiebreak_to: int = 7) -> tuple[float, float]:
    """Shift the serve probabilities so the match starts at the pre-match prediction.

    The pre-match model is our best estimate of who wins; the serve stats tell us how
    points flow. We find a shift d so that with pa = base_a + d and pb = base_b - d, the
    Markov model's probability at 0-0 equals `target`.
    """
    start = Score(best_of=best_of, final_set_tiebreak_to=final_set_tiebreak_to)

    def prob(d: float) -> float:
        return win_probability(start, _clamp(base_a + d), _clamp(base_b - d))

    lo, hi = -0.4, 0.4
    for _ in range(40):  # bisection: the win probability increases with d
        mid = (lo + hi) / 2
        if prob(mid) < target:
            lo = mid
        else:
            hi = mid
    d = (lo + hi) / 2
    return _clamp(base_a + d), _clamp(base_b - d)


def _clamp(p: float) -> float:
    return min(max(p, 0.05), 0.95)
