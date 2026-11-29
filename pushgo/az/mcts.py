"""AlphaZero PUCT Monte-Carlo tree search over the `PushGoGame` adapter (M3).

**Torch-free by design.** The neural net enters only through a
`predict(board) -> (pi, v)` callable, where `pi` is a length-`A` policy (any
indexable sequence) and `v` is a scalar in [-1, 1] from the side-to-move's
perspective. So this module imports nothing heavier than the stdlib and is
testable with a trivial dummy evaluator; the torch `NNetWrapper.predict` plugs
in unchanged at training time.

It speaks only the alpha-zero-general `Game` interface (`getActionSize`,
`getValidMoves`, `getNextState`, `getGameEnded`, `getCanonicalForm`,
`stringRepresentation`), so the same search drives push-Go *and* the tic-tac-toe
calibration game (M3 §calibration).

Value convention (must match the non-flipping canonical form in `game.py`):
`getGameEnded(board, 1)` and `predict(board)` are both from the perspective of
the side to move at `board`; `_search` therefore returns the **negated** value to
its parent (negamax backup). A win-for-the-mover backs up as +1.
"""

from __future__ import annotations

import math
import random
from typing import Callable, Sequence

_EPS = 1e-8


class _ScoreUtilityPredict:
    """The stateful callable `score_utility_predict` returns (P5-5d K1). It is
    used exactly like the plain closure it replaced — `predict(board) -> (pi, v')`
    — plus a `recenter(board)` hook that sets the utility's center `x0` to the
    net's predicted score at `board` (ONE extra `predict_full` forward), so

        v' = v + coeff * tanh((score - c) / scale),   c = +x0 or -x0

    rewards margin RELATIVE to the game's starting expectation (KataGo's dynamic
    score center, shaped per-GAME here: one wrapper rides one game's MCTS, whose
    Q table is never reset mid-game, so the center must stay constant across the
    game's whole search history — a per-search recenter would mix centers inside
    the cached Q values). The mover-relative sign flip is load-bearing: the score
    output flips sign with the side to move while `x0` is one game-level belief
    (measured at the recenter board, whose side is recorded), so the center is
    `+x0` at nodes where the recenter side moves and `-x0` at the opponent's —
    an unflipped constant would systematically bias one colour under negamax
    (`tests/test_az_score_utility.py` pins both directions).

    `x0 == 0.0` (never recentered, the default) takes the exact original float
    path `tanh(score / scale)`, keeping every pre-K1 caller bit-identical."""

    def __init__(self, predict_full, coeff: float, scale: float):
        self.predict_full = predict_full
        self.coeff = coeff
        self.scale = scale
        self.x0 = 0.0
        self._x0_side = None          # `to_play` of the recenter board

    def __call__(self, board):
        pi, v, _own, score = self.predict_full(board)
        if self.coeff:
            if self.x0:
                c = (self.x0 if getattr(board, "to_play", None) == self._x0_side
                     else -self.x0)
                score = score - c
            v = v + self.coeff * math.tanh(score / self.scale)
        return pi, v

    def recenter(self, board):
        """Set x0 to the net's predicted (mover-relative) score at `board` —
        deterministic, rng-free, one forward. `board.to_play` is accessed
        directly (no getattr default): a board type without a mover would
        silently disable the sign flip in `__call__` (None == None matches
        every side), so a non-push-Go caller must fail loudly HERE instead."""
        self.x0 = float(self.predict_full(board)[3])
        self._x0_side = board.to_play


def score_utility_predict(predict_full, *, coeff: float, scale: float):
    """Wrap a `predict_full(board) -> (pi, v, ownership, score)` net into the plain
    `predict(board) -> (pi, v')` the MCTS leaf eval consumes, blending the win-rate
    value with a bounded score-margin utility (P2-7 slice 6):

        v' = v + coeff * tanh((score - c) / scale)

    with `c = 0` until `recenter(board)` is called (P5-5d K1 — see
    `_ScoreUtilityPredict`). `score` is the net's predicted side-to-move final
    margin in points; `tanh(·/scale)` bounds it to (-1, 1) so a small `coeff`
    nudges the move ordering WITHOUT overturning the win/loss signal. The effect:
    among (near-)equally winning moves PUCT prefers the higher-margin line — the
    anti-dithering lever for decided positions.

    `coeff == 0` returns exactly `(pi, v)` (the OFF default at every call site), so the
    whole feature is gated by the coefficient and injecting it with coeff 0 is identical
    to passing the net's own 2-tuple `predict`. The value is deliberately NOT clipped to
    [-1, 1]: clipping would collapse every won leaf to 1.0 and erase the margin
    discrimination this exists to add (a small coeff keeps the win/loss ordering intact
    regardless, since it can shift the value by at most `coeff`). Pure / torch-free, so
    the MCTS search code stays byte-identical and this is testable with a dummy net."""
    return _ScoreUtilityPredict(predict_full, coeff, scale)


class MCTS:
    """One reusable search tree. Tables are keyed by `stringRepresentation`.

    Args:
        game: the Game adapter (e.g. `PushGoGame`).
        predict: `board -> (pi, v)`; `pi` length `getActionSize()`, `v` scalar.
        c_puct: exploration constant in the PUCT formula.
        num_sims: simulations per `get_action_prob` call (per real move).
        dirichlet_alpha, dirichlet_eps: root exploration noise (AZ adds this; the
            stock AZG MCTS does not). Applied only at the root, only when
            `add_noise=True`.
        rng: a `random.Random` for reproducibility (noise + temp=0 tie-breaks).
    """

    def __init__(self, game, predict: Callable[[object], tuple[Sequence[float], float]],
                 c_puct: float = 1.5, num_sims: int = 50,
                 dirichlet_alpha: float = 0.5, dirichlet_eps: float = 0.25,
                 rng: random.Random | None = None):
        self.game = game
        self.predict = predict
        self.c_puct = c_puct
        self.num_sims = num_sims
        self.dirichlet_alpha = dirichlet_alpha
        self.dirichlet_eps = dirichlet_eps
        self.rng = rng or random.Random()

        self.Qsa: dict[tuple[bytes, int], float] = {}   # Q values
        self.Nsa: dict[tuple[bytes, int], int] = {}     # edge visit counts
        self.Ns: dict[bytes, int] = {}                  # node visit counts
        self.Ps: dict[bytes, list[float]] = {}          # masked prior policy
        self.Es: dict[bytes, float] = {}                # cached terminal value
        self.Vs: dict[bytes, list[int]] = {}            # cached valid-move mask

    def reset(self) -> None:
        """Drop the whole tree (e.g. between games)."""
        for d in (self.Qsa, self.Nsa, self.Ns, self.Ps, self.Es, self.Vs):
            d.clear()

    # -- public API ----------------------------------------------------
    def get_action_prob(self, board, temp: float = 1.0,
                        add_noise: bool = False) -> list[float]:
        """Run `num_sims` simulations from `board`; return a length-`A` policy.

        `temp=0` returns a (near) one-hot on the most-visited action; `temp>0`
        returns visit counts raised to `1/temp` and normalised. `add_noise`
        mixes root Dirichlet noise into the prior for self-play exploration.
        """
        s = self.game.stringRepresentation(board)
        if s not in self.Ps:
            self._search(board)          # expand the root so its prior exists
        if add_noise:
            self._add_root_noise(s)
        for _ in range(self.num_sims):
            self._search(board)

        A = self.game.getActionSize()
        counts = [self.Nsa.get((s, a), 0) for a in range(A)]
        return self._counts_to_probs(counts, temp)

    def root_value(self, board) -> float:
        """The MCTS-**searched** value of `board` for its side to move: the
        visit-weighted mean of the root children's Q. Call after a
        `get_action_prob` / `get_action_gumbel` search has populated the tree.

        Unlike the raw net value (which, after exploratory self-play, carries the
        first-mover margin — e.g. ~+0.38 on the empty TTT board), the searched
        value folds in the terminal outcomes the search actually reaches, so on a
        drawn position it is pulled toward 0. This is the refined value-calibration
        criterion (ROADMAP P3-4)."""
        s = self.game.stringRepresentation(board)
        num = den = 0.0
        for a in range(self.game.getActionSize()):
            n = self.Nsa.get((s, a), 0)
            if n:
                num += n * self.Qsa[(s, a)]
                den += n
        return num / den if den else 0.0

    def get_action_gumbel(self, board, num_actions: int = 16, add_gumbel: bool = True,
                          c_visit: float = 50.0, c_scale: float = 1.0):
        """Gumbel AlphaZero root selection (Danihelka et al., ICLR 2022).

        Returns `(action, policy)`: `action` is the move to play and `policy` is
        the length-`A` **improved** policy target (a distribution over legal
        moves), `softmax(logits + σ(completed_Q))`.

        How it differs from PUCT `get_action_prob`: candidate root actions are
        drawn by **Gumbel-Top-k** sampling of the prior; the `num_sims` budget is
        split among them by **Sequential Halving**; the move is the halving
        winner. This gives a guaranteed policy improvement even at low sim counts
        (where PUCT + Dirichlet is unreliable). Non-root selection stays PUCT.

        `add_gumbel=True` injects Gumbel noise for self-play exploration (it
        replaces the temperature schedule AND the Dirichlet noise); `False` makes
        a deterministic strong player for evaluation. `num_actions` is the number
        of candidates considered (m); raise it above the legal-move count to
        consider all moves.
        """
        s = self.game.stringRepresentation(board)
        if s not in self.Ps:
            self._search(board)              # expand the root
        A = self.game.getActionSize()
        if s not in self.Vs:                 # terminal root: nothing to choose
            return 0, [1.0 / A] * A
        valids = self.Vs[s]
        legal = [a for a in range(A) if valids[a]]
        if len(legal) == 1:
            policy = [0.0] * A
            policy[legal[0]] = 1.0
            return legal[0], policy

        ps = self.Ps[s]
        logits = {a: math.log(max(ps[a], 1e-9)) for a in legal}
        g = {a: (self._gumbel() if add_gumbel else 0.0) for a in legal}
        v_root = float(self.predict(board)[1])     # completed-Q value for unvisited actions

        def sigma(q: float) -> float:
            max_n = max((self.Nsa.get((s, a), 0) for a in legal), default=0)
            return (c_visit + max_n) * c_scale * q

        def score(a: int) -> float:                # Gumbel selection score
            return g[a] + logits[a] + sigma(self.Qsa.get((s, a), v_root))

        m = min(num_actions, len(legal))
        cur = sorted(legal, key=lambda a: logits[a] + g[a], reverse=True)[:m]

        # Sequential Halving of the simulation budget across the candidates.
        num_phases = max(1, math.ceil(math.log2(m)))
        budget, used = self.num_sims, 0
        while len(cur) > 1:
            per = max(1, (budget // num_phases) // len(cur))
            for a in cur:
                for _ in range(per):
                    if used >= budget:
                        break
                    self._simulate_root_action(board, s, a)
                    used += 1
                if used >= budget:
                    break
            cur.sort(key=score, reverse=True)
            cur = cur[:max(1, len(cur) // 2)]
            if used >= budget:
                break
        while used < budget:                        # spend any remainder on the finalist
            self._simulate_root_action(board, s, cur[0])
            used += 1
        action = max(cur, key=score)

        # improved policy target: softmax over legal of (logit + σ(completed_Q)).
        comp = {a: logits[a] + sigma(self.Qsa.get((s, a), v_root)) for a in legal}
        mx = max(comp.values())
        exps = {a: math.exp(comp[a] - mx) for a in legal}
        z = sum(exps.values()) or 1.0
        policy = [0.0] * A
        for a in legal:
            policy[a] = exps[a] / z
        return action, policy

    # -- internals -----------------------------------------------------
    def _gumbel(self) -> float:
        """A Gumbel(0,1) draw: -log(-log U), U ~ Uniform(0,1)."""
        u = self.rng.random()
        while u <= 0.0:
            u = self.rng.random()
        return -math.log(-math.log(u))

    def _simulate_root_action(self, board, s: bytes, a: int) -> None:
        """One simulation forced through root edge `a` (PUCT below the root),
        backing the value up to that root edge — the building block of Sequential
        Halving, mirroring `_search`'s own root backup."""
        next_board, next_player = self.game.getNextState(board, 1, a)
        next_board = self.game.getCanonicalForm(next_board, next_player)
        v = self._search(next_board)
        if (s, a) in self.Qsa:
            self.Qsa[(s, a)] = (self.Nsa[(s, a)] * self.Qsa[(s, a)] + v) / (self.Nsa[(s, a)] + 1)
            self.Nsa[(s, a)] += 1
        else:
            self.Qsa[(s, a)] = v
            self.Nsa[(s, a)] = 1
        self.Ns[s] += 1

    def _counts_to_probs(self, counts: list[int], temp: float) -> list[float]:
        A = len(counts)
        if temp == 0:
            best = max(counts)
            top = [a for a in range(A) if counts[a] == best]
            probs = [0.0] * A
            probs[self.rng.choice(top)] = 1.0
            return probs
        powered = [c ** (1.0 / temp) for c in counts]
        total = sum(powered)
        if total <= 0:
            return [1.0 / A] * A          # no visits (only on a terminal root)
        return [p / total for p in powered]

    def _add_root_noise(self, s: bytes) -> None:
        # A terminal root is never expanded (`_search` returns early on `Es[s]`),
        # so it has no valid-move mask or prior to perturb. Bail before touching
        # `self.Vs[s]` (ROADMAP P1-2: this read used to KeyError on such a root).
        if s not in self.Vs:
            return
        valids = self.Vs[s]
        legal = [a for a in range(len(valids)) if valids[a]]
        if len(legal) < 2:
            return
        # Dirichlet(alpha) over the legal moves = normalised independent Gammas.
        noise = [self.rng.gammavariate(self.dirichlet_alpha, 1.0) for _ in legal]
        z = sum(noise) or 1.0
        eps, ps = self.dirichlet_eps, self.Ps[s]
        for a, g in zip(legal, noise):
            ps[a] = (1.0 - eps) * ps[a] + eps * (g / z)

    def _search(self, board) -> float:
        s = self.game.stringRepresentation(board)

        if s not in self.Es:
            self.Es[s] = self.game.getGameEnded(board, 1)
        if self.Es[s] != 0:
            return -self.Es[s]            # terminal: value for the PARENT

        if s not in self.Ps:              # leaf → expand and evaluate
            pi, v = self.predict(board)
            valids = self.game.getValidMoves(board, 1)
            ps = [float(pi[a]) * valids[a] for a in range(len(valids))]
            total = sum(ps)
            if total > 0:
                ps = [p / total for p in ps]
            else:                         # net gave every legal move 0 → uniform
                n_legal = sum(valids)
                ps = [valids[a] / n_legal for a in range(len(valids))]
            self.Ps[s] = ps
            self.Vs[s] = valids
            self.Ns[s] = 0
            return -float(v)

        valids, ps = self.Vs[s], self.Ps[s]
        sqrt_ns = math.sqrt(self.Ns[s] + _EPS)
        best_u, best_a = -float("inf"), -1
        for a in range(len(valids)):
            if not valids[a]:
                continue
            if (s, a) in self.Qsa:
                u = self.Qsa[(s, a)] + self.c_puct * ps[a] * sqrt_ns / (1 + self.Nsa[(s, a)])
            else:
                u = self.c_puct * ps[a] * sqrt_ns   # Q=0 for an unvisited edge
            if u > best_u:
                best_u, best_a = u, a
        a = best_a

        next_board, next_player = self.game.getNextState(board, 1, a)
        next_board = self.game.getCanonicalForm(next_board, next_player)
        v = self._search(next_board)

        if (s, a) in self.Qsa:
            self.Qsa[(s, a)] = (self.Nsa[(s, a)] * self.Qsa[(s, a)] + v) / (self.Nsa[(s, a)] + 1)
            self.Nsa[(s, a)] += 1
        else:
            self.Qsa[(s, a)] = v
            self.Nsa[(s, a)] = 1
        self.Ns[s] += 1
        return -v
