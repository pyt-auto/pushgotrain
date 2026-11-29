"""Push-Go rules engine.

A move is: place a stone on an empty point, optionally pushing ONE stone
on an adjacent point. When a push happens, BOTH stones move one step:
the pushed stone advances from q = p+d to r = q+d, and the placed stone
(the pusher) follows it from p into q, leaving p empty.

Resolution order for a move (place at p, optional push of neighbor q = p+d
to destination r = q+d):
  1. Validate: p empty; if pushing, q has a stone and r is empty or
     off-board (off-board allowed only if rules.edge_push).
  2. Move the pushed stone q -> r (off-board => it is removed from the
     game).
  3. Place the new stone: at q after a push (the pusher moves with the
     stone it pushed), at p otherwise.
  4. Remove all OPPONENT groups with zero liberties (captures).
  5. If any of the mover's own groups now has zero liberties, the move
     is illegal (suicide). This covers both the placed stone and a
     pushed friendly stone.
  6. Positional superko: the resulting (board, player-to-move, pass-count)
     must not repeat any earlier position in the game. Otherwise illegal.
     (Pass-count is in the identity so a board reached via a pass is distinct
     from the same board reached by a placement.)

Most rule choices that were ambiguous in the playground version are
flags on `Rules`, so you can iterate on the design without touching
engine logic. (Exception: `chain_push=True` is NOT implemented — only the
default `chain_push=False` is supported; see its field comment below.)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterator, Optional

EMPTY, BLACK, WHITE = 0, 1, 2

# Push directions: index -> (dx, dy)
DIRS = ((0, -1), (0, 1), (1, 0), (-1, 0))
DIR_NAMES = ("n", "s", "e", "w")


def opponent(player: int) -> int:
    return BLACK + WHITE - player


# Per-board-size table: point -> tuple of neighbor points. Shared by all
# positions of the same size (neighbor geometry never changes).
_NEIGHBOR_CACHE: dict[int, tuple[tuple[int, ...], ...]] = {}


def _neighbor_table(size: int) -> tuple[tuple[int, ...], ...]:
    tbl = _NEIGHBOR_CACHE.get(size)
    if tbl is None:
        out = []
        for p in range(size * size):
            x, y = p % size, p // size
            nbrs = []
            if y > 0:
                nbrs.append(p - size)
            if y < size - 1:
                nbrs.append(p + size)
            if x < size - 1:
                nbrs.append(p + 1)
            if x > 0:
                nbrs.append(p - 1)
            out.append(tuple(nbrs))
        tbl = _NEIGHBOR_CACHE[size] = tuple(out)
    return tbl


@dataclass(frozen=True)
class Rules:
    size: int = 7
    komi: float = 7.0
    edge_push: bool = True        # pushing a stone off the board removes it
    edge_push_own: bool = True    # may push YOUR OWN stone off the board
    edge_wrap: bool = False       # toroidal push: a stone pushed off an edge
                                  # reenters on the OPPOSITE side instead of
                                  # leaving the game. The board still has real
                                  # edges for liberties/territory (push-only
                                  # wrap, not a full torus). Takes precedence
                                  # over edge_push / edge_push_own.
    push_own: bool = True         # may push your own stones
    push_enemy: bool = True       # may push enemy stones
    chain_push: bool = False      # destination must be empty/off-board. NOTE: only
                                  # False is implemented; True raises "not implemented yet".
    suicide_legal: bool = False   # standard Go: suicide is illegal
    superko: bool = True          # legacy on/off for positional superko; the
                                  # actual rule is ko_rule (see ko_mode below)
    # Repetition rule:
    #   "auto"    derive from the `superko` bool (superko if True else none)
    #   "superko" positional superko: forbid ANY repeated (board, to-move), so
    #             the game must terminate. This is the rule for play AND
    #             research. In a push game the board churns and can revisit an
    #             old state, so a legal-looking move is sometimes rejected for
    #             repeating a position from long ago — the UI surfaces which.
    #   "none"    no repetition restriction (used internally to find which past
    #             board a rejected move would duplicate; also a research knob).
    ko_rule: str = "auto"

    def __post_init__(self):
        if self.ko_rule not in ("auto", "superko", "none"):
            raise ValueError(f"unknown ko_rule {self.ko_rule!r}")

    def ko_mode(self) -> str:
        """The effective repetition rule, resolving "auto" via `superko`."""
        if self.ko_rule != "auto":
            return self.ko_rule
        return "superko" if self.superko else "none"


@dataclass(frozen=True)
class Move:
    """point is a flat index 0..size*size-1, or PASS (-1).

    push_dir: None for a plain placement, else an index into DIRS meaning
    "push the stone adjacent in that direction one step further that way,
    with the placed stone following it into the vacated point".
    """

    point: int
    push_dir: Optional[int] = None

    PASS_POINT = -1

    @classmethod
    def pass_move(cls) -> "Move":
        return cls(cls.PASS_POINT, None)

    @property
    def is_pass(self) -> bool:
        return self.point == self.PASS_POINT


class IllegalMove(ValueError):
    pass


class Position:
    """Immutable-ish game position. `play` returns a NEW Position."""

    def __init__(self, rules: Rules):
        self.rules = rules
        n = rules.size
        self._nbrs = _neighbor_table(n)
        self.board = bytearray(n * n)
        self.to_play = BLACK
        self.passes = 0
        self.history: set[bytes] = {self._situation_key()}
        self.move_count = 0
        # kills[c] = number of ENEMY stones color c has removed over the game
        # (captures + enemy edge-pushes). Bookkeeping for the research
        # capture/aggression metrics only; not part of the superko position
        # identity, and never affects score().
        self.kills = {BLACK: 0, WHITE: 0}

    @classmethod
    def from_minimal(cls, rules: "Rules", board, to_play: int) -> "Position":
        """Construct a Position carrying ONLY `board` + `to_play` (history, passes,
        move_count, kills keep their __init__ defaults).

        For the parallel self-play aggregator (P6-2, `pushgo/az/parallel.py`), which
        transports just those two fields because the net encoder reads ONLY them
        (`wrapper.encode`). This is NOT a full game position: do NOT call legality /
        `legal_moves` / superko / `score` / `getGameEnded` on it — they need the
        real history/passes. The seam is explicit here so that if a future encoder
        plane needs history/passes (the P5-7 'landmine'), the fix is one place: also
        transport + restore them, instead of silently feeding corrupted examples.
        """
        pos = cls(rules)
        pos.board = bytearray(board)
        pos.to_play = to_play
        return pos

    # -- coordinates --------------------------------------------------
    def xy(self, point: int) -> tuple[int, int]:
        return point % self.rules.size, point // self.rules.size

    def idx(self, x: int, y: int) -> int:
        return y * self.rules.size + x

    def on_board(self, x: int, y: int) -> bool:
        return 0 <= x < self.rules.size and 0 <= y < self.rules.size

    def neighbors(self, point: int) -> tuple[int, ...]:
        return self._nbrs[point]

    # -- groups and liberties -----------------------------------------
    def group_and_liberties(self, point: int) -> tuple[set[int], set[int]]:
        color = self.board[point]
        assert color != EMPTY
        group, libs, frontier = {point}, set(), [point]
        nbrs = self._nbrs
        while frontier:
            p = frontier.pop()
            for q in nbrs[p]:
                c = self.board[q]
                if c == EMPTY:
                    libs.add(q)
                elif c == color and q not in group:
                    group.add(q)
                    frontier.append(q)
        return group, libs

    # -- core move logic ----------------------------------------------
    def _situation_key(self) -> bytes:
        # Superko identity = (board, side-to-move, pass-count). `passes` MUST be in
        # the key: a PASS leaves the board unchanged and records (board, opp), so a
        # later genuine placement reaching the same (board, opp) is a DIFFERENT game
        # state (one ply from game-over vs not) and must not collide. passes is 0..2
        # (a 2nd consecutive pass ends the game), so it fits one byte.
        return bytes(self.board) + bytes([self.to_play, self.passes])

    def _copy(self) -> "Position":
        new = object.__new__(Position)
        new.rules = self.rules
        new._nbrs = self._nbrs
        new.board = bytearray(self.board)
        new.to_play = self.to_play
        new.passes = self.passes
        new.history = set(self.history)
        new.move_count = self.move_count
        new.kills = dict(self.kills)
        return new

    def play(self, move: Move) -> "Position":
        """Apply a move, returning the new position. Raises IllegalMove."""
        new = self._copy()
        player = new.to_play

        if move.is_pass:
            new.passes += 1
            new.to_play = opponent(player)
            new.move_count += 1
            new.history.add(new._situation_key())
            return new

        n2 = new.rules.size ** 2
        if not (0 <= move.point < n2):
            raise IllegalMove("point off board")
        if new.board[move.point] != EMPTY:
            raise IllegalMove("point occupied")

        # 1-2. resolve the push
        dest = move.point
        changed = [move.point]
        if move.push_dir is not None:
            dx, dy = DIRS[move.push_dir]
            px, py = new.xy(move.point)
            qx, qy = px + dx, py + dy
            if not new.on_board(qx, qy):
                raise IllegalMove("no neighbor to push there")
            q = new.idx(qx, qy)
            pushed_color = new.board[q]
            if pushed_color == EMPTY:
                raise IllegalMove("no stone to push")
            if pushed_color == player and not new.rules.push_own:
                raise IllegalMove("pushing own stones disabled")
            if pushed_color != player and not new.rules.push_enemy:
                raise IllegalMove("pushing enemy stones disabled")
            rx, ry = qx + dx, qy + dy
            if not new.on_board(rx, ry) and new.rules.edge_wrap:
                # Toroidal push: the pushed stone reenters on the OPPOSITE edge
                # rather than leaving the board. DIRS are axis-aligned, so only
                # one of rx/ry is off-board; mod-size wraps it and leaves the
                # in-range coordinate unchanged. From here it is an ordinary
                # push to the wrapped square (no removal, no kill) — edge_wrap
                # takes precedence over edge_push / edge_push_own.
                size = new.rules.size
                rx, ry = rx % size, ry % size
            if not new.on_board(rx, ry):
                if not new.rules.edge_push:
                    raise IllegalMove("cannot push off the board")
                if pushed_color == player and not new.rules.edge_push_own:
                    raise IllegalMove("cannot push own stone off the board")
                new.board[q] = EMPTY  # pushed off: removed from the game
                if pushed_color != player:
                    new.kills[player] += 1  # shoved an ENEMY stone off the cliff
                changed = [q]
            else:
                r = new.idx(rx, ry)
                if new.board[r] != EMPTY:
                    if not new.rules.chain_push:
                        raise IllegalMove("push destination occupied")
                    raise IllegalMove("chain_push not implemented yet")
                new.board[r] = pushed_color
                new.board[q] = EMPTY
                changed = [q, r]
            dest = q  # the pusher follows the pushed stone one step

        # 3. place the stone (at q after a push, at p otherwise)
        new.board[dest] = player

        # 4-5. captures and suicide are LOCAL: a group's liberties can
        # only have changed if it contains, or touches, a point whose
        # occupancy changed this move. Checking the changed points and
        # their neighbors covers every affected group (a pushed stone's
        # old group is reachable from a neighbor of the vacated point).
        check = set(changed)
        for cp in changed:
            check.update(new._nbrs[cp])

        # 4. opponent captures
        opp = opponent(player)
        seen: set[int] = set()
        for p in check:
            if new.board[p] == opp and p not in seen:
                group, libs = new.group_and_liberties(p)
                seen |= group
                if not libs:
                    new.kills[player] += len(group)  # captured enemy stones
                    for g in group:
                        new.board[g] = EMPTY

        # 5. suicide check on own groups (a push can strand a friendly
        #    stone, so the pushed stone's area is checked too)
        seen.clear()
        for p in check:
            if new.board[p] == player and p not in seen:
                group, libs = new.group_and_liberties(p)
                seen |= group
                if not libs:
                    if not new.rules.suicide_legal:
                        raise IllegalMove("suicide")
                    for g in group:
                        new.board[g] = EMPTY

        # 6. repetition rule (see Rules.ko_mode)
        new.to_play = opp
        new.passes = 0          # a placement/push breaks any pass run; reset BEFORE
                                # the key so the recorded identity has passes=0
        key = new._situation_key()
        if new.rules.ko_mode() == "superko" and key in new.history:
            raise IllegalMove("superko: position repeats")
        new.history.add(key)
        new.move_count += 1
        return new

    # -- move generation ----------------------------------------------
    def _is_legal(self, move: "Move") -> bool:
        """True iff ``play(move)`` would NOT raise ``IllegalMove`` — computed
        WITHOUT copying the Position (ROADMAP P6-1).

        Mirrors ``play``'s legality logic but mutates ``self.board`` IN PLACE with
        an undo log and restores it byte-for-byte before returning, touching
        neither ``history``/``kills`` nor the scalar fields. This avoids the
        per-candidate ``_copy`` (board + O(game-length) history set + kills) that
        dominated ``legal_moves``/``getValidMoves`` in self-play profiling.

        **This is a second copy of ``play``'s push/capture/suicide/superko branch
        logic; keep the two in LOCKSTEP.** Their equivalence is the single source
        of truth and is gated bit-for-bit by ``tests/test_legal_predicate.py``
        (predicate move-set ≡ trial-``play`` move-set; board unchanged after every
        probe, legal or not).
        """
        if move.is_pass:
            return True
        board = self.board
        R = self.rules
        n = R.size
        point = move.point
        if not (0 <= point < n * n) or board[point] != EMPTY:
            return False
        player = self.to_play
        opp = opponent(player)
        undo: list[tuple[int, int]] = []
        legal = True

        # 1-2. resolve the push. Every legality gate below the first board write
        # precedes that write, so an early ``return False`` needs no rollback.
        dest = point
        changed = (point,)
        if move.push_dir is not None:
            dx, dy = DIRS[move.push_dir]
            px, py = point % n, point // n
            qx, qy = px + dx, py + dy
            if not (0 <= qx < n and 0 <= qy < n):
                return False                       # no neighbour to push there
            q = qy * n + qx
            pushed_color = board[q]
            if pushed_color == EMPTY:
                return False                       # no stone to push
            if pushed_color == player and not R.push_own:
                return False
            if pushed_color != player and not R.push_enemy:
                return False
            rx, ry = qx + dx, qy + dy
            if not (0 <= rx < n and 0 <= ry < n) and R.edge_wrap:
                rx, ry = rx % n, ry % n            # toroidal redirect
            if not (0 <= rx < n and 0 <= ry < n):
                if not R.edge_push:
                    return False
                if pushed_color == player and not R.edge_push_own:
                    return False
                undo.append((q, board[q])); board[q] = EMPTY   # pushed off the board
                changed = (q,)
            else:
                r = ry * n + rx
                if board[r] != EMPTY:
                    return False                   # destination occupied (chain_push unimpl)
                undo.append((r, board[r])); board[r] = pushed_color
                undo.append((q, board[q])); board[q] = EMPTY
                changed = (q, r)
            dest = q                               # the pusher follows

        undo.append((dest, board[dest])); board[dest] = player

        # 4-5. captures + suicide are LOCAL to the changed cells and their
        # neighbours (same as ``play``).
        check = set(changed)
        nbrs = self._nbrs
        for cp in changed:
            check.update(nbrs[cp])

        seen: set[int] = set()
        for p in check:                            # opponent captures
            if board[p] == opp and p not in seen:
                group, libs = self.group_and_liberties(p)
                seen |= group
                if not libs:
                    for g in group:
                        undo.append((g, board[g])); board[g] = EMPTY

        seen.clear()
        for p in check:                            # own-group suicide
            if board[p] == player and p not in seen:
                group, libs = self.group_and_liberties(p)
                seen |= group
                if not libs:
                    if not R.suicide_legal:
                        legal = False
                        break
                    for g in group:
                        undo.append((g, board[g])); board[g] = EMPTY

        # 6. positional superko: legality depends on the post-move board + opp +
        #    pass-count. A placement/push always resets passes to 0, so the probed
        #    key uses passes=0 (lockstep with play()'s _situation_key after reset).
        if legal and R.ko_mode() == "superko" \
                and (bytes(board) + bytes((opp, 0))) in self.history:
            legal = False

        for i, v in reversed(undo):                # restore the board exactly
            board[i] = v
        return legal

    def legal_moves(self) -> list[Move]:
        """All legal moves — pass first, then by point ascending, then push
        N/S/E/W — via the copy-free ``_is_legal`` predicate (ROADMAP P6-1). The
        order matches the historical ``try: play`` enumeration exactly, so the
        downstream action mask (``getValidMoves``) is bit-identical."""
        moves = [Move.pass_move()]
        n2 = self.rules.size ** 2
        for p in range(n2):
            if self.board[p] != EMPTY:
                continue
            for push in (None, 0, 1, 2, 3):
                m = Move(p, push)
                if self._is_legal(m):
                    moves.append(m)
        return moves

    @property
    def is_over(self) -> bool:
        return self.passes >= 2

    # -- scoring (area / Chinese) ---------------------------------------
    def score(self) -> float:
        """Black minus White, komi included. Positive => Black wins."""
        n2 = self.rules.size ** 2
        counts = {BLACK: 0, WHITE: 0}
        visited: set[int] = set()
        for p in range(n2):
            c = self.board[p]
            if c != EMPTY:
                counts[c] += 1
            elif p not in visited:
                region, borders, frontier = {p}, set(), [p]
                while frontier:
                    a = frontier.pop()
                    for b in self.neighbors(a):
                        cb = self.board[b]
                        if cb == EMPTY and b not in region:
                            region.add(b)
                            frontier.append(b)
                        elif cb != EMPTY:
                            borders.add(cb)
                visited |= region
                if borders == {BLACK}:
                    counts[BLACK] += len(region)
                elif borders == {WHITE}:
                    counts[WHITE] += len(region)
        return counts[BLACK] - counts[WHITE] - self.rules.komi

    def ownership(self) -> list[int]:
        """Per-point area owner under the SAME area/Chinese scoring as score():
        each point is BLACK or WHITE if it holds a stone of that colour OR sits in
        an empty region bordered by exactly one colour; EMPTY for a dame region (an
        empty region bordered by both colours, or by neither on an empty board).

        Invariant: the signed sum (BLACK=+1, WHITE=-1) equals the pre-komi area
        margin, i.e. `sum(signs) == score() + komi`. This is the AlphaZero ownership
        target (the AZ layer makes it side-to-move-relative). Like score(), it reads
        only the board, so it is a snapshot of the CURRENT position (at a 2-pass or
        ply-cap terminal it is the final ownership).
        """
        n2 = self.rules.size ** 2
        owner = [EMPTY] * n2
        visited: set[int] = set()
        for p in range(n2):
            c = self.board[p]
            if c != EMPTY:
                owner[p] = c
            elif p not in visited:
                region, borders, frontier = {p}, set(), [p]
                while frontier:
                    a = frontier.pop()
                    for b in self.neighbors(a):
                        cb = self.board[b]
                        if cb == EMPTY and b not in region:
                            region.add(b)
                            frontier.append(b)
                        elif cb != EMPTY:
                            borders.add(cb)
                visited |= region
                who = (BLACK if borders == {BLACK}
                       else WHITE if borders == {WHITE} else EMPTY)
                for q in region:
                    owner[q] = who
        return owner

    # ASCII rendering lives in pushgo/render.py (the canonical, unit-tested path);
    # Position deliberately has no __str__ to avoid a second divergent renderer.
