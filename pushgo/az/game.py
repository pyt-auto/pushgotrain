"""alpha-zero-general `Game` adapter for push-Go (milestone M1).

Pure engine glue. **No torch, no numpy** at import time — this duck-types the
suragnair/alpha-zero-general `Game` interface so the engine's own `Position`
*is* the MCTS board. That keeps superko exact (legality is read from the
Position's full history, never re-derived) and keeps the colour symmetry that
AZG normally gets from a board flip instead deferred to the encoder.

Design decisions verified against AZG master source and this engine:

* **Action encoding** `action = point*5 + mode`, `mode ∈ {0:plain, 1:N, 2:S,
  3:E, 4:W}`; `pass = n*n*5`. `mode → push_dir` is `None if mode==0 else
  mode-1` (engine `DIRS` index). Bijective over `range(n*n*5 + 1)`.

* **Non-flipping canonical form.** `getCanonicalForm` returns the `Position`
  unchanged. AZG's `MCTS.search` always calls the contract with `player=1` on
  the canonical board, so colour-agnosticism cannot come from the `player`
  argument. Two consequences, both load-bearing:
    - `getGameEnded` computes the result from `board.to_play` (the side to
      move), *ignoring* `player`; it returns +1 iff `to_play` is the winner.
    - the NN encoder (milestone M2) must build planes relative to
      `board.to_play` (my-stones / opp-stones), since `predict(canonicalBoard)`
      receives this raw Position.

* **No draws.** With a non-integer komi (default 0.5) and integer area margins,
  `score()` can never be 0, so terminals are always a clean ±1 and we never hit
  AZG's `1e-4` draw sentinel. The constructor enforces the komi precondition.

* **Superko in the MCTS key.** `stringRepresentation` folds the full history
  (plus `to_play` and `passes`) into the key. Two positions with identical
  stones but different histories have different legal-move sets under superko,
  so they MUST hash differently or MCTS would reuse one's move mask for the
  other.

* **8-fold symmetry with the push-direction remap.** Every dihedral image
  transforms the board *and* permutes the push-direction channel. Both the
  point map and the direction map are derived from one 2×2 integer matrix per
  transform, so they can never desync (see `_TRANSFORMS`). The commutation
  property `symmetry∘play == play∘symmetry` is the correctness oracle
  (`tests/test_az_game.py`).
"""

from __future__ import annotations

import hashlib
from typing import List, Tuple

from ..engine import BLACK, DIRS, Move, Position, Rules, opponent

# --------------------------------------------------------------------------
# Action encoding: action = point*5 + mode.  mode 0 = plain placement;
# modes 1..4 = push the neighbour in engine DIRS direction (mode-1).
# pass is the single trailing action index n*n*5.
# --------------------------------------------------------------------------
_MODES = 5  # plain + 4 push directions


def action_size(n: int) -> int:
    """Total actions for an n×n board (all placements×modes, plus pass)."""
    return n * n * _MODES + 1


def pass_action(n: int) -> int:
    return n * n * _MODES


def move_to_action(move: Move, n: int) -> int:
    if move.is_pass:
        return pass_action(n)
    mode = 0 if move.push_dir is None else move.push_dir + 1
    return move.point * _MODES + mode


def action_to_move(action: int, n: int) -> Move:
    if action == pass_action(n):
        return Move.pass_move()
    point, mode = divmod(action, _MODES)
    return Move(point, None if mode == 0 else mode - 1)


def is_push_action(action: int, n: int) -> bool:
    """True iff `action` is a push — one of the four push directions, as opposed
    to a pass or a plain placement.

    With `action = point*5 + mode`, plain placements are `mode == 0` (so
    `action % 5 == 0`) and `pass == n*n*5`; everything else is a push. This is
    the push-share classifier used by `run_az.measure_push_share`; it lives here
    (torch-free) so the convention is pinned by `tests/test_az_measure.py`
    without importing the torch stack (ROADMAP P1-7).
    """
    return action != pass_action(n) and action % _MODES != 0


def default_dirichlet_alpha(game) -> float:
    """Root Dirichlet α scaled to the opening branching factor: ``α ≈ 10 /
    (legal moves at the initial board)``.

    This is the KataGo/Leela heuristic — the noise must be neither starved nor
    swamped relative to the move count. On 5×5 push-Go the empty board has 26
    legal moves (25 placements + pass) ⇒ α ≈ 0.38, versus Go's ~0.03 on a
    361-point board (a Go-sized α would starve exploration on this small action
    space). Pinned by `tests/test_az_measure.py` (ROADMAP P1-15).
    """
    n_legal = sum(game.getValidMoves(game.getInitBoard(), 1))
    return 10.0 / max(1, n_legal)


# --------------------------------------------------------------------------
# D4 symmetry core.  Each transform is ONE 2×2 integer matrix M = ((a,b),(c,d))
# meaning x' = a·x + b·y, y' = c·x + d·y.  The point map is affine (a
# translation keeps the grid inside [0, n-1]²); the direction map applies only
# the linear part, because a push direction is a free displacement vector.
# Driving both maps from the same M makes a sign error corrupt points and
# directions *together*, where the commutation test catches it immediately.
# Names describe the visual effect on the printed board (y increases downward).
# --------------------------------------------------------------------------
Matrix = Tuple[Tuple[int, int], Tuple[int, int]]

_TRANSFORMS: dict[str, Matrix] = {
    "identity": ((1, 0), (0, 1)),
    "rot90cw": ((0, -1), (1, 0)),
    "rot180": ((-1, 0), (0, -1)),
    "rot270cw": ((0, 1), (-1, 0)),
    "flipH": ((-1, 0), (0, 1)),     # mirror left-right (x → n-1-x)
    "flipV": ((1, 0), (0, -1)),     # mirror top-bottom (y → n-1-y)
    "transpose": ((0, 1), (1, 0)),  # reflect across the main diagonal
    "antidiag": ((0, -1), (-1, 0)),
}

_DIR2IDX = {vec: i for i, vec in enumerate(DIRS)}


def make_pointmap(M: Matrix, n: int):
    """Return the affine point map (x, y) → (x', y') for transform M on n×n."""
    (a, b), (c, d) = M
    tx = (n - 1) if (a < 0 or b < 0) else 0
    ty = (n - 1) if (c < 0 or d < 0) else 0

    def pm(x: int, y: int) -> Tuple[int, int]:
        return a * x + b * y + tx, c * x + d * y + ty

    return pm


def make_dirperm(M: Matrix) -> List[int]:
    """Permutation of engine direction indices induced by M.

    `perm[d]` is the index the engine direction `d` maps to. Derived from the
    *linear* part of M only — the same matrix the point map uses.
    """
    (a, b), (c, d) = M
    perm = []
    for dx, dy in DIRS:
        ndx, ndy = a * dx + b * dy, c * dx + d * dy
        perm.append(_DIR2IDX[(ndx, ndy)])  # KeyError here ⇒ M is not in D4
    return perm


def remap_action(action: int, M: Matrix, n: int) -> int:
    """Map an action index through transform M (a permutation of all actions)."""
    if action == pass_action(n):
        return action  # pass is invariant
    point, mode = divmod(action, _MODES)
    pm = make_pointmap(M, n)
    xp, yp = pm(point % n, point // n)
    new_point = yp * n + xp
    new_mode = 0 if mode == 0 else make_dirperm(M)[mode - 1] + 1
    return new_point * _MODES + new_mode


def transform_move(move: Move, M: Matrix, n: int) -> Move:
    """Apply a dihedral transform to a move (the move-space analogue of remap_action).

    Test-only: the production symmetry path is getSymmetries -> remap_action; this
    exists as the independent move-space oracle the commutation test checks against.
    """
    if move.is_pass:
        return Move.pass_move()
    pm = make_pointmap(M, n)
    xp, yp = pm(move.point % n, move.point // n)
    new_point = yp * n + xp
    if move.push_dir is None:
        return Move(new_point, None)
    return Move(new_point, make_dirperm(M)[move.push_dir])


def transform_position(pos: Position, M: Matrix) -> Position:
    """A board image of `pos` under transform M.

    The stones and side-to-move are mapped through M; `history`, `passes` and
    `kills` are re-baselined (this is a statement about the *board*, used for
    training-data augmentation and the commutation test). Callers that need
    superko legality must not rely on the returned history.
    """
    n = pos.rules.size
    pm = make_pointmap(M, n)
    new = Position(pos.rules)
    nb = bytearray(n * n)
    for p in range(n * n):
        xp, yp = pm(p % n, p // n)
        nb[yp * n + xp] = pos.board[p]
    new.board = nb
    new.to_play = pos.to_play
    new.history = {new._situation_key()}
    return new


def remap_grid(grid: list, M: Matrix, n: int) -> list:
    """Apply transform M to a per-point grid (length n*n) — the SAME point
    permutation `transform_position` applies to the board (a value at point p moves
    to pm(p)). Used to carry the ownership target through 8-fold augmentation so it
    stays aligned with the transformed board."""
    pm = make_pointmap(M, n)
    out = [0.0] * (n * n)
    for p in range(n * n):
        xp, yp = pm(p % n, p // n)
        out[yp * n + xp] = grid[p]
    return out


def ownership_target(owner: list, player: int) -> list:
    """Relativize an absolute ownership map (BLACK/WHITE/EMPTY per point, from
    `Position.ownership()`) to `player`'s view: +1.0 my area, -1.0 opponent's, 0.0
    dame — matching the side-to-move-relative value/policy/encoder convention."""
    opp = opponent(player)
    return [1.0 if c == player else -1.0 if c == opp else 0.0 for c in owner]


# --------------------------------------------------------------------------
# The Game adapter.
# --------------------------------------------------------------------------
class PushGoGame:
    """alpha-zero-general `Game` for push-Go. Provisional rule: cliff.

    Args:
        size: board edge length (5 for the first AZ probe).
        komi: MUST be non-integer so area margins never tie (default 0.5).
        rules: optional explicit `Rules`; overrides size/komi. Use this to
            select the boundary arm, e.g. ``Rules(size=5, komi=0.5,
            edge_push=False)`` for the *wall* arm.
        ply_cap: hard move limit; at the cap the board is scored to a ±1
            terminal, bounding weak early self-play. Default ≈ 5·n² (≈3× the
            UCT-era mean game length on 5×5).
    """

    def __init__(self, size: int = 5, komi: float = 0.5,
                 rules: Rules | None = None, ply_cap: int | None = None):
        self.rules = rules if rules is not None else Rules(size=size, komi=komi)
        self.n = self.rules.size
        if float(self.rules.komi).is_integer():
            raise ValueError(
                "PushGoGame needs a non-integer komi so area margins never tie "
                f"(got komi={self.rules.komi}); use 0.5."
            )
        self.ply_cap = ply_cap if ply_cap is not None else 5 * self.n * self.n

    def with_komi(self, komi: float) -> "PushGoGame":
        """A copy of this game at a different komi (same size / rule / ply_cap).
        Used by komi-CONDITIONED self-play (P5-5b): each self-play game is played
        at a sampled komi so a komi-aware net learns to play *for* that komi. komi
        must stay non-integer (the __init__ precondition still applies)."""
        import dataclasses
        return PushGoGame(rules=dataclasses.replace(self.rules, komi=komi),
                          ply_cap=self.ply_cap)

    # -- AZG Game interface --------------------------------------------
    def getInitBoard(self) -> Position:
        return Position(self.rules)

    def getBoardSize(self) -> Tuple[int, int]:
        return self.n, self.n

    def getActionSize(self) -> int:
        return action_size(self.n)

    def getNextState(self, board: Position, player: int, action: int):
        return board.play(action_to_move(action, self.n)), -player

    def getValidMoves(self, board: Position, player: int) -> List[int]:
        # player is ignored: legality is read from board.to_play (AZG passes
        # player=1 on the canonical board). Built from the engine's own
        # legality, so the mask == engine legality by construction.
        # TODO(perf, M3+): a per-action probe to avoid full legal_moves().
        valids = [0] * self.getActionSize()
        for mv in board.legal_moves():
            valids[move_to_action(mv, self.n)] = 1
        return valids

    def getGameEnded(self, board: Position, player: int) -> float:
        # Returns the value for the SIDE TO MOVE (board.to_play), ignoring the
        # `player` arg — see module docstring. 0.0 while the game continues.
        if not board.is_over and board.move_count < self.ply_cap:
            return 0.0
        s = board.score()  # Black − White; never 0 at half-integer komi
        black_wins = s > 0
        return 1.0 if black_wins == (board.to_play == BLACK) else -1.0

    def getCanonicalForm(self, board: Position, player: int) -> Position:
        # Identity: colour-agnosticism lives in the encoder, not a board flip.
        return board

    def getSymmetries(self, board: Position, pi, own=None):
        """8 dihedral images of (board, policy) — and the ownership target too when
        `own` (a per-point list, length n*n) is given. Each image's ownership map is
        transformed by the SAME M as the board, so the augmented triple stays
        aligned; with `own` the output tuples are (board, pi, own) instead of
        (board, pi)."""
        n = self.n
        size = self.getActionSize()
        out = []
        for M in _TRANSFORMS.values():
            new_pi = [0.0] * size
            for a, prob in enumerate(pi):
                new_pi[remap_action(a, M, n)] = prob
            tb = transform_position(board, M)
            if own is None:
                out.append((tb, new_pi))
            else:
                out.append((tb, new_pi, remap_grid(own, M, n)))
        return out

    # -- P2-7 ownership/score self-play targets ------------------------
    def final_area(self, board: Position):
        """The absolute per-point area-owner map + the (komi-inclusive) Black−White
        margin of a terminal/capped `board` — computed ONCE per game, then
        relativized per stored position by `area_targets`. These are the ownership
        and score self-play targets (P2-7). Torch-free; reads only
        `board.ownership()` / `board.score()`. Presence of this method is the seam
        `selfplay.selfplay_game` feature-detects to decide whether to emit aux
        targets (the tic-tac-toe calibration game has none, so it keeps 3-tuples)."""
        return board.ownership(), board.score()

    def area_targets(self, area, player: int):
        """Relativize a `final_area` result `(owner_abs, margin)` to `player`: the
        per-point ownership target (length n*n, +1 mine / -1 opp / 0 dame, in absolute
        board coords so it transforms WITH the board under `getSymmetries(..., own=)`)
        and the side-relative final margin in points (komi-inclusive, so its SIGN
        equals the value target z)."""
        owner_abs, margin = area
        return ownership_target(owner_abs, player), (margin if player == BLACK else -margin)

    def stringRepresentation(self, board: Position) -> bytes:
        # Superko makes legality history-dependent, so the MCTS key must
        # distinguish identical boards reached with different histories.
        digest = hashlib.sha1()
        for key in sorted(board.history):
            digest.update(key)
        return (bytes(board.board)
                + bytes([board.to_play, min(board.passes, 255)])
                + digest.digest())
