"""Settle-before-scoring for TRAINING self-play (P5-5d slice 1).

Ports the validated veto machinery of the root-level `settle_playout.py`
instrument (P5-5c) into a torch-free package module the self-play loop can use:
when a finished game still carries an oracle-DEAD (capturable) group, the
endgame is PLAYED OUT — a selected pass is vetoed and replaced by that side's
best real move — and only the SETTLED board is scored, so the z / ownership /
score training targets are dead-stone-free (the "circular-target trap" fix).

Design pins (from the 2026-07-08 design panel; see docs/preregistrations/
p5-5d-pilot.md):

- **Entry, not restart.** A 2-pass terminal is `is_over`, so every search from
  it degenerates (the MCTS caches it as terminal and returns a uniform
  pseudo-policy). The epilogue therefore RESUMES from the last playable
  position: for a natural end, the position BEFORE the final pass (the caller
  passes it + the recorded final action + its search policy); for a ply-capped
  end, the capped board itself.
- **Cap-lifted clone.** The epilogue runs under its OWN game with
  `ply_cap = entry.move_count + settle_ply_cap`; the raw game's cap (5·n²)
  would otherwise re-terminate the play-out mid-settle. The main self-play
  MCTS is never searched further (its terminal cache was built under the raw
  cap); only the recorded `last_pi` is consulted, for the first vetoed ply.
- **Oracle is a GATE only** (never a remover, never an attack generator), the
  veto is SYMMETRIC (either colour's dead group blocks a pass), UNKNOWN never
  vetoes (a tighter `max_states` degrades safely toward less settling), and
  every move goes through the real engine so superko stays exact — all
  inherited verbatim from `settle_playout.py`.
- **No rng.** Epilogue selection is explicit argmax over a no-noise search
  (`temp=1.0, add_noise=False` consumes no rng draws; `temp=0` would); the
  fresh MCTS objects carry `random.Random(0)` they never draw from. The
  caller's game rng is untouched, so the parallel per-game-rng baseline and
  the sequential shared-rng stream both see settle as rng-silent.
- **One sweep per board.** A pass leaves the stones unchanged, so group
  reports are memoized per board bytes within one epilogue (entry gate, raw
  metrics, and the settled report share sweeps).
"""

from __future__ import annotations

import random
import time


def group_report(board, max_states: int, _memo: dict | None = None) -> dict:
    """Oracle-classify every group on `board` (whole-board arena => sound
    verdicts): counts of DEAD / ALIVE / UNKNOWN groups. Pure audit — removes
    nothing. `_memo` (bytes(board) -> report) recycles sweeps across the
    consecutive passes / re-checks of one epilogue."""
    key = bytes(board.board) if _memo is not None else None
    if _memo is not None and key in _memo:
        return _memo[key]
    from pushgo.engine import EMPTY
    from pushgo.life import ALIVE, DEAD, is_unconditionally_alive

    n2 = board.rules.size ** 2
    seen = bytearray(n2)
    rep = dict(n_groups=0, n_dead=0, n_alive=0, n_unknown=0)
    for p in range(n2):
        c = board.board[p]
        if c == EMPTY or seen[p]:
            continue
        group, _ = board.group_and_liberties(p)
        for q in group:
            seen[q] = 1
        v = is_unconditionally_alive(board, c, p, max_states=max_states)
        rep["n_groups"] += 1
        rep["n_dead" if v == DEAD else "n_alive" if v == ALIVE else "n_unknown"] += 1
    if _memo is not None:
        _memo[key] = rep
    return rep


def any_dead(board, max_states: int, _memo: dict | None = None) -> bool:
    """True iff ANY group (either colour) is oracle-DEAD — the symmetric veto
    trigger (an asymmetric gate would let the losing side pass while it is
    wiped out; see settle_playout.py). Derived from the memoized group report
    so the gate, the metrics, and the settled audit share one sweep."""
    return group_report(board, max_states, _memo)["n_dead"] > 0


class PassMaskedGame:
    """Proxy over a PushGoGame hiding PASS from the search whenever a real move
    exists, so a vetoed side's replacement search spends its whole budget on
    non-pass replies. Used only to pick veto continuations — the game
    trajectory always goes through the real, unmasked (lifted) game."""

    def __init__(self, game):
        from .game import pass_action
        self._g = game
        self.n = game.n
        self._pass = pass_action(game.n)

    def getActionSize(self):
        return self._g.getActionSize()

    def getNextState(self, b, p, a):
        return self._g.getNextState(b, p, a)

    def getGameEnded(self, b, p):
        return self._g.getGameEnded(b, p)

    def getCanonicalForm(self, b, p):
        return self._g.getCanonicalForm(b, p)

    def stringRepresentation(self, b):
        return self._g.stringRepresentation(b)

    def getValidMoves(self, b, p):
        v = list(self._g.getValidMoves(b, p))
        if any(v[a] for a in range(len(v)) if a != self._pass):
            v[self._pass] = 0
        return v


def _argmax_nonpass(vec, pass_idx, valid=None):
    """Best NON-pass action with positive mass (restricted to `valid` if
    given); None if none."""
    best_a, best_p = None, 0.0
    for a, p in enumerate(vec):
        if a == pass_idx or (valid is not None and not valid[a]):
            continue
        if p > best_p:
            best_p, best_a = p, a
    return best_a


def _veto_move(game, masked_mcts, predict, board, pi, pass_idx):
    """The move replacing a vetoed pass: (1) the given search policy's best
    visited non-pass move, else (2) a full pass-masked search, else (3) the raw
    prior. None ONLY on true deadlock (only PASS legal). The oracle never
    CHOOSES the move — it only triggered the veto."""
    valid = game.getValidMoves(board, 1)
    if not any(valid[a] for a in range(len(valid)) if a != pass_idx):
        return None
    if pi is not None:
        a = _argmax_nonpass(pi, pass_idx, valid)
        if a is not None:
            return a
    pm = masked_mcts.get_action_prob(board, temp=1.0, add_noise=False)
    a = _argmax_nonpass(pm, pass_idx, valid)
    if a is not None:
        return a
    prior = predict(board)[0]
    best_a, best_p = None, -1.0
    for a2, p in enumerate(prior):
        if a2 != pass_idx and valid[a2] and p > best_p:
            best_p, best_a = p, a2
    return best_a


def settle_epilogue(predict, entry_board, entry_action, last_pi, *,
                    veto_sims: int, settle_ply_cap: int, max_states: int,
                    c_puct: float = 1.5, dirichlet_alpha: float = 0.5,
                    dirichlet_eps: float = 0.25, moves_out: list | None = None):
    """Play a finished game out until no oracle-DEAD group remains (or the
    settle cap); return `(settled_board, info)`.

    entry_board: the last PLAYABLE position — for a natural 2-pass end the
        position before the final pass (`passes == 1`); for a ply-capped end
        the capped board itself. Must not be terminal under the lifted cap.
    entry_action: the recorded final action of the raw game (the second pass),
        or None for a capped entry — replayed unless vetoed, so a game with no
        dead groups settles to EXACTLY its raw terminal.
    last_pi: the raw game's final search policy (visit distribution) at
        entry_board, or None; consulted only for the first veto's replacement.
    moves_out: optional list — when given, every action the epilogue PLAYS
        (post-veto, including a replayed entry pass) is appended in order, so
        replaying them through an identically lifted game from `entry_board`
        reproduces the settled board bit-for-bit (the K6 discriminator gate
        tracks chain survival that way). Default None = byte-identical
        behavior, no bookkeeping.

    info keys (ints unless noted): raw_groups, raw_dead, settled_groups,
    settled_dead, settled_unknown, settle_plies, vetoes, epilogue_cap_hit,
    settled_margin (float, Black−White komi-inclusive), settle_secs (float).
    """
    from .game import PushGoGame, pass_action
    from .mcts import MCTS

    t0 = time.perf_counter()
    lifted = PushGoGame(rules=entry_board.rules,
                        ply_cap=entry_board.move_count + settle_ply_cap)
    pass_idx = pass_action(lifted.n)
    memo: dict = {}
    raw_rep = group_report(entry_board, max_states, memo)

    epi_mcts = MCTS(lifted, predict, c_puct=c_puct, num_sims=veto_sims,
                    dirichlet_alpha=dirichlet_alpha, dirichlet_eps=dirichlet_eps,
                    rng=random.Random(0))
    masked = MCTS(PassMaskedGame(lifted), predict, c_puct=c_puct,
                  num_sims=veto_sims, dirichlet_alpha=dirichlet_alpha,
                  dirichlet_eps=dirichlet_eps, rng=random.Random(0))

    board, plies, vetoes = entry_board, 0, 0
    first, pi = True, None
    while lifted.getGameEnded(board, 1) == 0.0:
        if first and entry_action is not None:
            a, pi = entry_action, last_pi        # replay the recorded final pass
        else:
            pi = epi_mcts.get_action_prob(board, temp=1.0, add_noise=False)
            a = max(range(len(pi)), key=pi.__getitem__)
        first = False
        if a == pass_idx and any_dead(board, max_states, memo):
            alt = _veto_move(lifted, masked, predict, board, pi, pass_idx)
            if alt is not None:                  # deadlock guard: else allow the pass
                a, vetoes = alt, vetoes + 1
        if moves_out is not None:
            moves_out.append(a)
        board, _ = lifted.getNextState(board, 1, a)
        plies += 1
        if plies > settle_ply_cap + 4:           # belt-and-braces; the lifted cap governs
            break

    settled_rep = group_report(board, max_states, memo)
    info = dict(raw_groups=raw_rep["n_groups"], raw_dead=raw_rep["n_dead"],
                settled_groups=settled_rep["n_groups"],
                settled_dead=settled_rep["n_dead"],
                settled_unknown=settled_rep["n_unknown"],
                settle_plies=plies, vetoes=vetoes,
                epilogue_cap_hit=int(not board.is_over),
                settled_margin=float(board.score()),
                settle_secs=time.perf_counter() - t0)
    return board, info
