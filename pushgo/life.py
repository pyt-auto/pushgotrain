"""Unconditional-life solver for push-Go (ROADMAP LD-1).

This module is the GROUND TRUTH for life-and-death (charter Q1) — life is
*certified* here, never inferred from self-play. It is torch-free and reads the
board/neighbour model + legality straight from `engine`, so it can never disagree
with the engine about what a legal move is.

LD-1(a), this file's current scope: **classical Benson** (Benson 1976) —
unconditional life (pass-alive) ignoring the push channel. This is the
**calibration foundation**: with the push channel disabled the push-Go life
predicate must reduce to exactly this, and this must match hand-verified standard-Go
positions (`tests/test_life.py`). LD-1(b) (the push-into-eye extension) builds on
top and is added next; see `docs/LD_SCOPE.md`.

A chain is **pass-alive** iff it cannot be captured even if the defender passes
forever. Benson's exact characterisation, on the engine's board:
  * chains   = connected components of `color` stones;
  * regions  = connected components of the complement (empty or opponent);
  * a chain `C` is *vital* to a region `R` iff every EMPTY point of `R` is a
    liberty of `C`;
  * iterate: drop any chain with < 2 vital regions (among regions still bounded
    only by surviving chains), drop any region bordering a dropped chain, until a
    fixpoint; the survivors are pass-alive.
"""

from __future__ import annotations

import dataclasses
from collections import deque

from .engine import DIRS, EMPTY, BLACK, WHITE, IllegalMove, Move, Position, opponent


def _chains(position: Position, color: int):
    """Return (chains, point_to_chain): chains is a list of (points, liberties)
    sets, point_to_chain maps each `color` point to its chain index."""
    n2 = position.rules.size ** 2
    board = position.board
    seen = bytearray(n2)
    chains, point_to_chain = [], {}
    for p in range(n2):
        if board[p] == color and not seen[p]:
            group, libs = position.group_and_liberties(p)
            idx = len(chains)
            chains.append((group, libs))
            for q in group:
                seen[q] = 1
                point_to_chain[q] = idx
    return chains, point_to_chain


def _regions(position: Position, color: int, point_to_chain: dict):
    """Connected components of the complement of `color`. Each region carries its
    EMPTY points and the set of `color`-chain indices bordering it."""
    n2 = position.rules.size ** 2
    board = position.board
    seen = bytearray(n2)
    regions = []
    for start in range(n2):
        if board[start] != color and not seen[start]:
            comp_empties, border, frontier = set(), set(), [start]
            seen[start] = 1
            while frontier:
                x = frontier.pop()
                if board[x] == EMPTY:
                    comp_empties.add(x)
                for q in position.neighbors(x):
                    if board[q] == color:
                        border.add(point_to_chain[q])
                    elif not seen[q]:
                        seen[q] = 1
                        frontier.append(q)
            regions.append({"empties": comp_empties, "border": border})
    return regions


def pass_alive_points(position: Position, color: int) -> set[int]:
    """Points belonging to unconditionally-alive (pass-alive) chains of `color`,
    by classical Benson (push channel ignored — LD-1(a))."""
    chains, point_to_chain = _chains(position, color)
    if not chains:
        return set()
    regions = _regions(position, color, point_to_chain)

    # Pre-compute, per region, the chains it is vital to: the region has at least
    # one EMPTY point and every empty point of it is a liberty of the chain.
    # The `empt` truthiness guard is load-bearing: a region with ZERO empty points
    # (fully occupied by dead enemy stones) is NOT a real eye — it provides no point
    # the defender can keep empty as a liberty, so the surrounding chain can be
    # captured (with the defender passing, it never recaptures the dead stones). The
    # bare subset test `empt <= libs` is vacuously True for `empt == set()`, which
    # over-credited such regions as eyes (an LD-1(a) soundness bug, exposed by the
    # LD-1(b) oracle: an empty-less "eye" group is engine-capturable while passing).
    # Restrict to bordering chains so a chain not touching the region is never
    # credited. A MIXED region (some empties + some dead enemy stones) where all its
    # empties are liberties is still a genuine eye and is kept (its `empt` is non-empty).
    for r in regions:
        empt = r["empties"]
        r["vital"] = {c for c in r["border"] if empt and empt <= chains[c][1]}

    alive = set(range(len(chains)))
    changed = True
    while changed:
        changed = False
        vital_count = {c: 0 for c in alive}
        for r in regions:
            if r["border"] <= alive:                 # bounded only by survivors
                for c in r["vital"]:
                    if c in alive:
                        vital_count[c] += 1
        for c in list(alive):
            if vital_count[c] < 2:
                alive.discard(c)
                changed = True

    return {p for c in alive for p in chains[c][0]}


def is_pass_alive(position: Position, color: int, point: int) -> bool:
    """True iff the `color` chain containing `point` is pass-alive (classical
    Benson). `point` must hold a `color` stone.

    LD-1(a) public point-query API; live LD scripts use the set form
    `pass_alive_points` (or the push-aware oracle), so this wrapper is test-only.
    """
    return point in pass_alive_points(position, color)


# ----------------------------------------------------------------------------
# LD-1(b): the push-aware OPERATIONAL ground-truth oracle.
#
# Design (adversarial 4-lens panel; docs/LD_SCOPE.md §(b)):
#   is_unconditionally_alive(pos, color, point) := there is no finite sequence of
#   ATTACKER (opponent) moves — the defender contributing only PASS, but the
#   attacker may RELOCATE/REMOVE the defender's own stones by pushing them
#   (friendly-fire is the new attack channel) — after which the color-chain that
#   originally contained `point` is captured (removed by the engine).
#
# Soundness pins:
#   * all legality from engine.play (no push/cliff/wall/wrap/suicide re-derived);
#     every rule flag is read from position.rules.
#   * run under ko_rule="none" so legality is a pure function of the board => the
#     verdict memoises soundly on the board and superko can never mask a kill. This
#     is a sound OVER-approximation of attacker power: ALIVE is certain; DEAD means
#     "capturable by a repetition-unrestricted attacker."
#   * defender pass = set to_play back to the attacker on the copy (never a real
#     PASS move, which would advance passes->game-over and pollute history).
#   * THE TWO APPROXIMATIONS RUN IN OPPOSITE DIRECTIONS — read this before tuning:
#       - ko-off OVER-approximates the attacker  => safe for ALIVE.
#       - any arena that does NOT span the whole board UNDER-approximates the
#         attacker (it forbids some placements the attacker could really make), so a
#         no-capture closure no longer proves ALIVE — a kill whose setup move lies
#         outside the arena would be missed (a FALSE ALIVE). This actually happens:
#         radius=2 missed engine-certified kills whose launch point was 3 steps out.
#     Therefore the arena DEFAULTS TO THE WHOLE BOARD (arena_radius=None), and a
#     bounded arena is a DEAD-only optimization: a found kill is always real, but a
#     closure that exhausts under a bounded (incomplete) arena returns UNKNOWN, never
#     ALIVE. ALIVE is certified only when the attacker ranged over every board point.
#   * three-valued ALIVE / DEAD / UNKNOWN (state budget hit, OR a bounded arena left
#     the ALIVE claim uncertified); UNKNOWN is NEVER coerced to ALIVE.
# No structural eye/"unpushable" reasoning lives here — that predicate is LD-2's
# conjecture, tested by enumeration against THIS oracle.

ALIVE, DEAD, UNKNOWN = "ALIVE", "DEAD", "UNKNOWN"


@dataclasses.dataclass
class LifeResult:
    """Verdict + diagnostics from the push-aware oracle search.

    `n_states` is the number of distinct `(board, target-set)` situations the
    reachability explored (the tractability budget meter). `witness`, present
    only for a DEAD verdict obtained with `want_witness=True`, is the list of
    ATTACKER `(point, push_dir)` moves — each followed by an implicit defender
    PASS — that the engine replays to capture the chain (a DEAD certificate;
    see `find_kill` / `verify_kill`)."""
    verdict: str
    n_states: int
    witness: "list[tuple[int, object]] | None" = None


def _arena(position: Position, group: set[int], radius) -> set[int]:
    """The board points the attacker may place on. If `radius is None` this is the
    WHOLE board (the sound default — see the soundness note above). Otherwise it is
    the points within `radius` lattice steps of `group` (BFS on the grid) — a
    DEAD-only optimization that must downgrade an exhausted no-capture closure to
    UNKNOWN, since a bounded arena under-approximates the attacker."""
    n2 = position.rules.size ** 2
    if radius is None:
        return set(range(n2))
    dist = {p: 0 for p in group}
    frontier = deque(group)
    while frontier:
        p = frontier.popleft()
        if dist[p] >= radius:
            continue
        for q in position.neighbors(p):
            if q not in dist:
                dist[q] = dist[p] + 1
                frontier.append(q)
    return set(dist)


def _target_after(old: Position, new: Position, target: frozenset, color: int,
                  pt: int, push_dir) -> set[int]:
    """The target stone-set after the attacker's move, following the ONE stone a
    push may relocate. `captured` is then `not target_after`."""
    survivors = {p for p in target if new.board[p] == color}
    if push_dir is not None:
        dx, dy = DIRS[push_dir]
        qx, qy = old.xy(pt)
        qx, qy = qx + dx, qy + dy
        if old.on_board(qx, qy):
            q = old.idx(qx, qy)
            if q in target and old.board[q] == color:   # a target stone was pushed
                rx, ry = qx + dx, qy + dy
                r = None
                if old.on_board(rx, ry):
                    r = old.idx(rx, ry)
                elif old.rules.edge_wrap:                # redirected to opposite edge
                    n = old.rules.size
                    r = old.idx(rx % n, ry % n)
                if r is not None and new.board[r] == color:
                    survivors.add(r)                     # relocated (not removed)
    return survivors


def _life_search(position: Position, color: int, point: int, *,
                 arena_radius, max_states: int,
                 want_witness: bool) -> LifeResult:
    """Core reachability search shared by `is_unconditionally_alive` (verdict
    only) and `find_kill` (verdict + DEAD certificate). The verdict logic and
    BFS exploration order are independent of `want_witness`, which only toggles
    parent-pointer bookkeeping for witness reconstruction (kept off the hot path
    used by LD-2 enumeration)."""
    if position.board[point] != color:
        raise ValueError("point does not hold a `color` stone")
    attacker = opponent(color)
    group0, _ = position.group_and_liberties(point)
    n2 = position.rules.size ** 2
    arena_pts = _arena(position, set(group0), arena_radius)
    arena = sorted(arena_pts)
    # ALIVE is only sound when the attacker could range over EVERY board point; a
    # bounded arena under-approximates attacker power (see soundness note).
    arena_complete = len(arena_pts) == n2
    rules = dataclasses.replace(position.rules, ko_rule="none")  # ko off: see note

    def fresh(board_bytes: bytes) -> Position:
        p = Position(rules)
        p.board = bytearray(board_bytes)
        p.to_play = attacker
        p.passes, p.move_count = 0, 0
        p.history = set()
        p.kills = {BLACK: 0, WHITE: 0}
        return p

    start_T = frozenset(group0)
    start = fresh(bytes(position.board))
    start_key = (bytes(start.board), start_T)
    visited = {start_key}
    parent: dict | None = {start_key: None} if want_witness else None
    frontier = deque([(start, start_T, start_key)])

    def witness_to(cur_key, last_move):
        seq = [last_move]
        k = cur_key
        while parent[k] is not None:
            prev_key, mv = parent[k]
            seq.append(mv)
            k = prev_key
        seq.reverse()
        return seq

    while frontier:
        if len(visited) > max_states:
            return LifeResult(UNKNOWN, len(visited))
        pos, T, cur_key = frontier.popleft()
        for pt in arena:
            if pos.board[pt] != EMPTY:
                continue
            for d in (None, 0, 1, 2, 3):               # plain + 4 push directions
                try:
                    nxt = pos.play(Move(pt, d))
                except IllegalMove:
                    continue
                Tn = _target_after(pos, nxt, T, color, pt, d)
                if not Tn:                             # attacker captured the group
                    w = witness_to(cur_key, (pt, d)) if want_witness else None
                    return LifeResult(DEAD, len(visited), w)
                nxt.to_play = attacker                  # defender passes
                key = (bytes(nxt.board), frozenset(Tn))
                if key not in visited:
                    visited.add(key)
                    if want_witness:
                        parent[key] = (cur_key, (pt, d))
                    frontier.append((nxt, frozenset(Tn), key))
    # Closure exhausted with no capture. Sound ALIVE only if the attacker ranged
    # over the whole board; a bounded arena leaves the claim uncertified => UNKNOWN.
    return LifeResult(ALIVE if arena_complete else UNKNOWN, len(visited))


def is_unconditionally_alive(position: Position, color: int, point: int, *,
                             arena_radius=None, max_states: int = 400_000) -> str:
    """Push-aware unconditional-life verdict for the `color` chain at `point`:
    ALIVE / DEAD / UNKNOWN. See the module note above for the exact definition.

    `arena_radius=None` (default) lets the attacker place anywhere on the board —
    the only setting under which ALIVE is SOUND. A finite `arena_radius` is a
    DEAD-search speedup: it can still certify DEAD (a found kill is real), but a
    no-capture closure then returns UNKNOWN, never ALIVE."""
    return _life_search(position, color, point, arena_radius=arena_radius,
                        max_states=max_states, want_witness=False).verdict


def find_kill(position: Position, color: int, point: int, *,
              arena_radius=None, max_states: int = 400_000):
    """If the chain at `point` is DEAD, return a witness: the list of ATTACKER
    `(point, push_dir)` moves (each followed by an implicit defender PASS) that
    the engine replays to capture it. Returns None if ALIVE or UNKNOWN. The
    witness is independently certifiable with `verify_kill`."""
    return _life_search(position, color, point, arena_radius=arena_radius,
                        max_states=max_states, want_witness=True).witness


def verify_kill(position: Position, color: int, point: int, witness) -> bool:
    """Independently certify a DEAD witness by REPLAYING it through `engine.play`
    (the same engine the oracle delegates to) and confirming the `color` chain
    originally at `point` is gone. The defender's modelled PASS between attacker
    moves is reproduced by resetting `to_play` to the attacker (mirroring the
    search; a real PASS would advance the game / pollute history). This closes
    the loop on the oracle's DEAD claim without trusting its target bookkeeping:
    it asserts an actual engine capture, tracking relocated target stones the
    same way the search does."""
    if position.board[point] != color:
        raise ValueError("point does not hold a `color` stone")
    attacker = opponent(color)
    rules = dataclasses.replace(position.rules, ko_rule="none")
    pos = Position(rules)
    pos.board = bytearray(position.board)
    pos.to_play = attacker
    pos.passes = pos.move_count = 0
    pos.history = set()
    pos.kills = {BLACK: 0, WHITE: 0}

    T = frozenset(position.group_and_liberties(point)[0])
    for (pt, d) in witness:
        nxt = pos.play(Move(pt, d))                      # raises if the move is illegal
        T = frozenset(_target_after(pos, nxt, T, color, pt, d))
        nxt.to_play = attacker                            # defender passes
        pos = nxt
        if not T:
            return True                                   # group captured
    return False                                          # witness did not capture
