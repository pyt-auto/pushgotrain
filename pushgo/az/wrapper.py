"""Torch wrapper around `PushGoNNet`: encoding, predict, train, checkpoints (M2).

This is the only torch-coupled glue besides `model.py`. `predict(Position)` does
the side-to-move-relative encoding itself, so the rest of the AZ stack (the M3
MCTS/Coach) can stay in `Position` space and never touch tensors.

The encoder is the load-bearing correctness seam of the non-flipping canonical
form (see `game.py`): planes are built relative to `position.to_play`, so both
the policy and the value are always from the perspective of the side about to
move — matching `getGameEnded`, which returns +1 iff `to_play` is the winner.
"""

from __future__ import annotations

import os

import numpy as np
import torch
import torch.nn.functional as F

from ..engine import BLACK, EMPTY, Position, opponent
from .model import PushGoNNet


def encode(position: Position) -> np.ndarray:
    """Side-to-move-relative planes `[my, opp, empty, ones]`, shape (4, n, n).

    `my` = stones of `position.to_play`; `opp` = the other colour. dtype float32.
    """
    n = position.rules.size
    me = position.to_play
    opp = opponent(me)
    board = np.array(position.board, dtype=np.uint8).reshape(n, n)
    planes = np.zeros((4, n, n), dtype=np.float32)
    planes[0] = board == me
    planes[1] = board == opp
    planes[2] = board == EMPTY
    planes[3] = 1.0
    return planes


def encode_komi(position: Position) -> np.ndarray:
    """Komi-CONDITIONED encoder (P5-5b): the 4 base planes PLUS a 5th constant komi
    plane, shape (5, n, n). Makes the net *see* the komi so it can play komi-aware
    (KataGo-style), which is what turns the fair-komi measurement into the true
    game-theoretic fixed point instead of a komi-0.5 margin quantile.

    The komi plane is **mover-relative and signed**, matching the rest of the
    encoding (which is from `position.to_play`'s view) and the side-to-move value
    head. The mover wins iff `my_area - opp_area > (komi if mover is Black else
    -komi)`: for Black-to-move the threshold to beat is `+komi`; for White-to-move
    it is `-komi` (White is *helped* by komi). So the plane carries `sign*komi`
    with `sign = +1` for Black to move, `-1` for White. Normalized by the board
    area `n²` (the max possible |margin|) so a komi swept over ±n² maps to ±1.

    Wide-komi TAIL note (P5-5d K2): tail komis are CHOSEN just beyond ±n²
    (that is the tail's point — a wipeout must lose at them; the run_az guards
    deliberately don't enforce the magnitude, the K5/K6 pre-regs pin it), so
    the plane carries values slightly outside ±1 — e.g. ±1.06…±1.22 for
    ±26.5…±30.5 at 5x5. That is intentional and safe: nothing clips the
    encoding and a conv stem has no range precondition. Do NOT re-normalize to
    absorb them — changing the divisor rescales the komi feature under every
    trained 5-plane checkpoint and silently invalidates them all.

    Reuses `encode` for the base planes so the 4-plane path stays byte-identical
    (existing 4-plane nets are unaffected; only a net built with `in_planes=5` +
    this encoder is komi-conditioned)."""
    base = encode(position)                                  # (4, n, n)
    n = position.rules.size
    sign = 1.0 if position.to_play == BLACK else -1.0
    komi_plane = np.full((1, n, n), sign * position.rules.komi / (n * n),
                         dtype=np.float32)
    return np.concatenate([base, komi_plane], axis=0)        # (5, n, n)


def area_margin_bin(score: float, komi: float, to_play: int, n2: int) -> int:
    """The K4 score-distribution TARGET bin for one training example.

    The stored per-example `score` is MOVER-relative and komi-INCLUSIVE
    (`game.area_targets`), while the head predicts the mover-relative PRE-komi
    area margin. Undo the komi the same way `encode_komi` applies it — the
    mover's threshold is `+komi` for Black, `-komi` for White:

        area = score + (komi if to_play == BLACK else -komi)

    A naive `score + komi` would mis-bin every White-to-move example
    (P5_5D_SCOPE.md K4 sign warning). `area` is an exact integer in
    [-n², +n²] by construction (integer stone counts; the half-integer komi
    cancels); bin index = area + n². Anything outside that range is a broken
    target and raises rather than clamping silently."""
    area = score + (komi if to_play == BLACK else -komi)
    b = int(round(area))
    if abs(b - area) > 1e-6 or not -n2 <= b <= n2:
        raise ValueError(f"score {score} at komi {komi} (to_play={to_play}) gives "
                         f"a non-integer or out-of-range area margin {area}")
    return b + n2


class NNetWrapper:
    """Holds a `PushGoNNet` and the train/predict/checkpoint plumbing.

    Args:
        game: a `PushGoGame` (supplies board size and action size).
        channels, blocks: net width/depth.
        lr, weight_decay: Adam hyper-parameters.
        device: torch device string (default CPU).
        lr_anneal_iters: if set (>0), cosine-anneal the LR from `lr` down to a
            floor of `lr/10` over this many `train()` calls (ROADMAP P1-4).
            None ⇒ constant LR. Should equal the planned number of iterations.
        ownership_weight, score_weight: P2-7 auxiliary-head loss weights (slice 5),
            applied only when the training examples carry ownership/score targets
            (5-tuples). Default 1.0 each (see the field comment for the rationale).
        score_dist: P5-5d K4 — add the komi-free margin-DISTRIBUTION head
            (log-softmax over the 2n²+1 integer pre-komi area margins). FRESH
            nets only; checkpoints are strictly incompatible across the flag.
        score_dist_weight: CE loss weight for that head (default 1.0, same
            scale rationale as the P2-7 aux weights).
    """

    def __init__(self, game, channels: int = 64, blocks: int = 5,
                 lr: float = 1e-3, weight_decay: float = 1e-4, device=None,
                 encoder=None, in_planes: int = 4, seed=None,
                 lr_anneal_iters: int | None = None,
                 ownership_weight: float = 1.0, score_weight: float = 1.0,
                 score_dist: bool = False, score_dist_weight: float = 1.0):
        self.game = game
        n, _ = game.getBoardSize()
        self.action_size = game.getActionSize()
        self.device = torch.device(device or "cpu")
        # encoder defaults to the push-Go board encoder; calibration games (e.g.
        # tic-tac-toe) pass their own board->planes function to reuse this stack.
        self._encode = encoder if encoder is not None else encode
        # P5-5d K4: `score_dist=True` adds the komi-free margin-DISTRIBUTION
        # head (FRESH nets only — a checkpoint without the head cannot load
        # into a head-on net, and vice versa; both fail loudly, strict).
        # `score_dist_weight` follows the P2-7 aux-weight rationale below.
        self.net = PushGoNNet(n, self.action_size, in_planes=in_planes,
                              channels=channels, blocks=blocks,
                              score_dist=score_dist).to(self.device)
        self.score_dist_weight = score_dist_weight
        self.lr = lr
        self.weight_decay = weight_decay
        # P2-7 auxiliary-head loss weights (slice 5). Both aux terms are mean-reduced
        # (ownership MSE; score Huber on margin/n²), so weight 1.0 puts each on the
        # same scale as the value MSE — a standard co-equal multi-task setup (cf.
        # KataGo, Wu 2019), where the dense ownership target tends to regularize
        # rather than destabilize the trunk (the overfit gate confirms policy+value
        # still memorize at 1.0). Do NOT shrink these toward ~0: a tiny weight drives
        # the dedicated heads' gradients into Adam's eps-dominated regime, where the
        # per-parameter update stops being scale-invariant and the heads fail to learn
        # (the overfit gate fails at 0.01, passes at 1.0). Tunable per run.
        self.ownership_weight = ownership_weight
        self.score_weight = score_weight
        # Reproducibility (ROADMAP P0-1): the per-epoch shuffle uses its OWN
        # seeded generator rather than torch's global RNG, so the training
        # shuffle is deterministic AND does not perturb the global stream that
        # drives weight initialization. None ⇒ fall back to global RNG (the
        # old, non-reproducible behavior) so exploratory callers are unaffected.
        if seed is None:
            self._perm_gen = None
        else:
            self._perm_gen = torch.Generator(device=self.device)
            self._perm_gen.manual_seed(int(seed))

        # Persist the optimizer across train() calls (ROADMAP P1-4) so Adam's
        # momentum carries over iterations instead of resetting each call.
        # Created after the net so it binds to the net's Parameters; checkpoint
        # load updates those in place, keeping this optimizer valid.
        self.opt = torch.optim.Adam(self.net.parameters(), lr=self.lr,
                                    weight_decay=self.weight_decay)
        # Optional cosine LR schedule: the LR glides from `lr` down to a floor of
        # `lr/10` across `lr_anneal_iters` train() calls (big steps early to
        # explore, small late to settle). Stepped once per train() call and held
        # at the floor past the horizon, so a longer-than-planned run can't make
        # the cosine curve rise again. The non-zero floor matters: annealing all
        # the way to ~0 left the late iterations undertrained and degraded the
        # tic-tac-toe calibration anchor (1 -> 10 minimax losses); the lr/10
        # floor keeps late iterations productive.
        self._lr_anneal_iters = lr_anneal_iters or 0
        self._sched_steps = 0
        if self._lr_anneal_iters > 0:
            self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                self.opt, T_max=self._lr_anneal_iters, eta_min=self.lr * 0.1)
        else:
            self.scheduler = None

    def predict(self, position: Position):
        """Return `(pi, v)`: `pi` a length-A probability np.ndarray, `v` a float.

        Raw network policy over ALL actions (illegal-move masking is the MCTS's
        job, matching alpha-zero-general). `v` is in [-1, 1] from the side-to-
        move's perspective.
        """
        self.net.eval()
        x = torch.from_numpy(self._encode(position)).unsqueeze(0).to(self.device)
        with torch.no_grad():
            log_pi, v = self.net(x)[:2]        # arity-safe (K4 adds a 5th output)
        return np.exp(log_pi[0].cpu().numpy()), float(v.item())

    def predict_full(self, position: Position):
        """Like `predict`, but also returns the ownership map (np.ndarray length
        n*n, per-point in [-1,1] from the side-to-move's view) and the score-head
        scalar (predicted side-to-move final margin, normalized units). For the
        MCTS score-utility (P2-7) and the serving readout; `predict` stays a 2-tuple
        so the MCTS leaf eval and other callers are unaffected until they opt in."""
        self.net.eval()
        x = torch.from_numpy(self._encode(position)).unsqueeze(0).to(self.device)
        with torch.no_grad():
            log_pi, v, own, score = self.net(x)[:4]   # STAYS a 4-tuple (K4 pin)
        return (np.exp(log_pi[0].cpu().numpy()), float(v.item()),
                own[0].cpu().numpy(), float(score.item()))

    def predict_dist(self, position: Position):
        """The K4 score-distribution belief for `position`: a probability
        np.ndarray over the 2n²+1 mover-relative PRE-komi integer area margins
        (bin i ⇔ margin i − n²). Head-on nets only — errors loudly otherwise
        (a silent None would let a consumer mistake 'no head' for a belief)."""
        if not getattr(self.net, "score_dist", False):
            raise ValueError("this net has no score_dist head (built without "
                             "score_dist=True / config 'score_dist')")
        self.net.eval()
        x = torch.from_numpy(self._encode(position)).unsqueeze(0).to(self.device)
        with torch.no_grad():
            dist = self.net(x)[4]
        return np.exp(dist[0].cpu().numpy())

    def train(self, examples, epochs: int = 10, batch_size: int = 64):
        """Train on `examples = [(Position, pi_target (len A), v_target[, own, score]), ...]`.

        Loss = policy cross-entropy `-Σ pi·log p` + value MSE, PLUS the P2-7
        auxiliary-head terms when the examples carry ownership/score targets
        (5-tuples): an ownership per-point MSE (tanh head vs the ±1/0 area target)
        and a score Huber loss on the final margin normalized by the board area n²
        (raw points / n² ⇒ ~[-1,1], so it is conditioned like the value target;
        Huber over MSE keeps a rare blowout margin from dominating). The aux terms
        are weighted by `self.ownership_weight` / `self.score_weight` (default 1.0).

        3-tuple examples (the tic-tac-toe calibration anchor + hand-built test
        datasets) take the policy+value-only path byte-for-byte unchanged — the aux
        branch is gated on `has_aux`, detected once. Returns the list of mean
        per-epoch (total) losses — a convergence trace for the sanity gate.
        """
        n = len(examples)
        if n < 2:
            # BatchNorm needs >1 sample per channel in train mode; refuse a
            # degenerate dataset loudly rather than silently doing nothing.
            raise ValueError(f"train() needs >= 2 examples for BatchNorm; got {n}")
        bs = max(2, batch_size)  # a size-1 batch would break BatchNorm

        # Examples are homogeneous (one game type per call); the ownership/score
        # targets (P2-7) are present iff the first example is a 5-tuple with a non-None
        # ownership field. A 4-tuple-with-None falls back to the 3-tuple path safely.
        has_aux = len(examples[0]) > 3 and examples[0][3] is not None
        # K4: the distribution head trains iff the net HAS it and the examples
        # carry score targets (the bin is derived from score+komi+mover here —
        # no selfplay.py change; see area_margin_bin for the sign pin).
        has_dist = getattr(self.net, "score_dist", False) and has_aux

        opt = self.opt  # persisted on the wrapper (ROADMAP P1-4), not rebuilt here
        boards = np.stack([self._encode(ex[0]) for ex in examples])
        pis = np.asarray([ex[1] for ex in examples], dtype=np.float32)
        vs = np.asarray([ex[2] for ex in examples], dtype=np.float32)
        X = torch.from_numpy(boards).to(self.device)
        P = torch.from_numpy(pis).to(self.device)
        V = torch.from_numpy(vs).to(self.device)
        if has_aux:
            # Built once, in example order (no RNG); the per-epoch seeded permutation
            # indexes into these the same way it does X/P/V, so this stays deterministic.
            owns = np.asarray([ex[3] for ex in examples], dtype=np.float32)   # (n, n*n)
            scores = np.asarray([ex[4] for ex in examples], dtype=np.float32)  # (n,)
            O = torch.from_numpy(owns).to(self.device)
            S = torch.from_numpy(scores).to(self.device)
            score_scale = float(owns.shape[1])  # n² = number of board points
        if has_dist:
            n2 = int(owns.shape[1])
            D = torch.tensor([area_margin_bin(ex[4], ex[0].rules.komi,
                                              ex[0].to_play, n2)
                              for ex in examples],
                             dtype=torch.long, device=self.device)

        self.net.train()
        trace = []
        for _ in range(epochs):
            perm = (torch.randperm(n, generator=self._perm_gen)
                    if self._perm_gen is not None else torch.randperm(n))
            running = 0.0
            i = 0
            while i < n:
                j = min(i + bs, n)
                if n - j == 1:
                    j = n  # absorb a trailing singleton so no batch has size 1
                idx = perm[i:j]
                out = self.net(X[idx])
                log_pi, v, own, score = out[:4]
                loss_pi = -(P[idx] * log_pi).sum(dim=1).mean()
                loss_v = F.mse_loss(v, V[idx])
                loss = loss_pi + loss_v
                if has_aux:
                    # ownership: per-point MSE (mean over points AND batch — same
                    # grand-mean reduction as value MSE, so the scales are comparable).
                    loss_own = F.mse_loss(own, O[idx])
                    # score: Huber on the margin in board-area units (raw points / n²);
                    # minimised at score == target, so the head still learns raw points.
                    loss_score = F.smooth_l1_loss(score / score_scale, S[idx] / score_scale)
                    loss = loss + self.ownership_weight * loss_own + self.score_weight * loss_score
                if has_dist:
                    # K4: cross-entropy of the log-softmax bins at the target
                    # bin (NLL on log-probs == CE). Mean-reduced like the other
                    # heads. (KataGo's optional CDF-smoothing term is NOT added
                    # in this slice — revisit at K5 if the belief is too spiky.)
                    loss = loss + self.score_dist_weight * F.nll_loss(out[4], D[idx])
                opt.zero_grad()
                loss.backward()
                opt.step()
                running += loss.item() * idx.numel()
                i = j
            trace.append(running / n)  # every example trains ⇒ /n is exact

        # Advance the cosine schedule one step per train() call, clamped so we
        # never step past the horizon (which would make the cosine rise again).
        if self.scheduler is not None and self._sched_steps < self._lr_anneal_iters:
            self.scheduler.step()
            self._sched_steps += 1
        return trace

    def save_checkpoint(self, folder: str = "checkpoints", filename: str = "model.pt"):
        os.makedirs(folder, exist_ok=True)
        # Also persist the optimizer + cosine-scheduler position so a --init-from
        # warm-start can resume the LR schedule where it left off instead of
        # re-annealing from the full LR each resume (bug-aztrain-5).
        ckpt = {"state_dict": self.net.state_dict(),
                "opt": self.opt.state_dict(),
                "sched_steps": self._sched_steps}
        if self.scheduler is not None:
            ckpt["scheduler"] = self.scheduler.state_dict()
        torch.save(ckpt, os.path.join(folder, filename))

    def load_checkpoint(self, folder: str = "checkpoints", filename: str = "model.pt",
                        restore_optimizer: bool = False):
        """Load net weights. With ``restore_optimizer=True`` ALSO restore the Adam
        state + cosine-scheduler position (for the ``--init-from`` warm-start, so the
        LR resumes near where it left off rather than re-annealing from full LR).
        Default False ⇒ weights only, so the eval-gate revert / inference / arena
        opponents are unaffected. Old checkpoints carry only weights; then the
        optimizer/schedule start fresh (a note is printed)."""
        ckpt = torch.load(os.path.join(folder, filename), map_location=self.device)
        self.net.load_state_dict(ckpt["state_dict"])
        if restore_optimizer:
            if "opt" in ckpt:
                self.opt.load_state_dict(ckpt["opt"])
                self._sched_steps = ckpt.get("sched_steps", 0)
                if self.scheduler is not None and "scheduler" in ckpt:
                    self.scheduler.load_state_dict(ckpt["scheduler"])
            else:
                print("  note: checkpoint has no optimizer state (old format) - "
                      "optimizer + LR schedule start fresh.", flush=True)
