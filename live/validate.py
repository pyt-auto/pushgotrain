"""Check every self-play game against the engine before it enters the replay window.

A game arrives as the "light" tuple a self-play worker returns
(pushgo/az/parallel.py `_play`): `(game_index, examples, plies, hit_cap, info)`,
each example `(board_bytes, to_play, komi, pi, z, own, score)`, already
augmented with the 8 board symmetries. A game failing ANY check is dropped
whole and the reasons are logged.

What is checked, per example:
  * board: n*n points, each EMPTY/BLACK/WHITE; side to move BLACK or WHITE;
  * komi: one of the half-integers the recipe draws from, the same in the whole game;
  * policy: length = action count, non-negative, sums to 1, and every action
    with weight is LEGAL for that board according to the engine;
  * targets: z is +1/-1 with sign(z) == sign(score); ownership is n*n values in
    {-1, 0, +1}; the Black-relative score is the same at every position of the
    game (one game has one result), and |score| <= n*n + |komi|;
  * settled games: the Black-relative score equals the settled margin the
    settle epilogue reported.

The legality check is a SUPERSET test, never a false drop: a light board
carries no move history, so superko (the only history-dependent rule) cannot
forbid anything, and the legal set it sees contains the true one. A move that
is illegal on the board itself (an occupied point, suicide, a forbidden push)
is still caught.

Not checked (needs the move list, which the frozen self-play code does not
return): that consecutive positions follow from each other by one legal move.
That full replay is a post-freeze change to pushgo/az/selfplay.py.
"""
from __future__ import annotations

import dataclasses
import math

from pushgo.engine import BLACK, EMPTY, WHITE, Position

TOL = 1e-6


def light_from_examples(g, examples, plies, hit_cap, info):
    """The light tuple pushgo/az/parallel.py `_play` returns, from a game's
    examples (same expression as `_play`; used by tests and sequential callers)."""
    light = [(bytes(b.board), int(b.to_play), float(b.rules.komi), list(pi), z, list(own), score)
             for (b, pi, z, own, score) in examples]
    return g, light, plies, int(hit_cap), info


class GameValidator:
    def __init__(self, game, komis):
        self.game = game
        self.n2 = game.n * game.n
        self.A = game.getActionSize()
        self.komis = {float(k) for k in komis}
        self._legal_cache: dict[tuple, frozenset] = {}

    def _legal(self, board: bytes, to_play: int, komi: float) -> frozenset:
        key = (board, to_play)          # komi never changes legality
        hit = self._legal_cache.get(key)
        if hit is None:
            rules = dataclasses.replace(self.game.rules, komi=komi)
            pos = Position.from_minimal(rules, board, to_play)
            valids = self.game.getValidMoves(pos, 1)
            hit = frozenset(a for a, ok in enumerate(valids) if ok)
            if len(self._legal_cache) > 200_000:
                self._legal_cache.clear()
            self._legal_cache[key] = hit
        return hit

    def problems(self, result) -> list[str]:
        """Every problem found in one light game result; empty means valid."""
        try:
            return self._problems(result)
        except Exception as e:          # noqa: BLE001 - malformed input is a drop, not a crash
            return [f"malformed: {type(e).__name__}: {e}"]

    def _problems(self, result) -> list[str]:
        g, light, plies, hit_cap, info = result
        out: list[str] = []
        if not light:
            return ["no examples"]
        komi0 = light[0][2]
        black_score0 = None
        for i, (board, to_play, komi, pi, z, own, score) in enumerate(light):
            where = f"ex{i}"
            if len(board) != self.n2 or any(c not in (EMPTY, BLACK, WHITE) for c in board):
                out.append(f"{where}: bad board")
                continue
            if to_play not in (BLACK, WHITE):
                out.append(f"{where}: bad side to move {to_play}")
                continue
            if komi != komi0:
                out.append(f"{where}: komi {komi} differs from the game's {komi0}")
            if komi not in self.komis:
                out.append(f"{where}: komi {komi} outside the recipe's draw")
            if len(pi) != self.A or any((not math.isfinite(p)) or p < -TOL for p in pi):
                out.append(f"{where}: bad policy vector")
                continue
            if abs(sum(pi) - 1.0) > 1e-4:
                out.append(f"{where}: policy sums to {sum(pi):.6f}")
            support = {a for a, p in enumerate(pi) if p > TOL}
            illegal = support - self._legal(board, to_play, komi)
            if illegal:
                out.append(f"{where}: policy puts weight on illegal action(s) {sorted(illegal)[:5]}")
            if z not in (1.0, -1.0):
                out.append(f"{where}: z={z} is not +1/-1")
            if not math.isfinite(score) or (score > 0) != (z > 0):
                out.append(f"{where}: sign(score={score}) disagrees with z={z}")
            if abs(score) > self.n2 + abs(komi) + TOL:
                out.append(f"{where}: |score|={abs(score)} exceeds the board")
            if len(own) != self.n2 or any(o not in (-1, 0, 1) for o in own):
                out.append(f"{where}: bad ownership target")
            black_score = score if to_play == BLACK else -score
            if black_score0 is None:
                black_score0 = black_score
            elif abs(black_score - black_score0) > TOL:
                out.append(f"{where}: game result changes mid-game "
                           f"({black_score0} -> {black_score} for Black)")
        if info and "settled_margin" in info and black_score0 is not None:
            if abs(info["settled_margin"] - black_score0) > TOL:
                out.append(f"targets say Black {black_score0:+} but the settle epilogue "
                           f"reported {info['settled_margin']:+}")
        if info and "komi" in info and float(info["komi"]) != komi0:
            out.append(f"settle info komi {info['komi']} differs from the examples' {komi0}")
        return out

    def split(self, results):
        """(valid results, [(game_index, problems), ...] for the dropped ones)."""
        keep, dropped = [], []
        for r in results:
            p = self.problems(r)
            if p:
                dropped.append((r[0] if isinstance(r, tuple) and r else None, p))
            else:
                keep.append(r)
        return keep, dropped
