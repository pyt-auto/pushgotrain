"""One self-play game, extracted from `Coach.self_play_game` so the sequential
Coach AND the parallel workers (ROADMAP P6-2) share a SINGLE source of truth.

Torch-free (imports only the torch-free MCTS); the `predict` callable carries the
net. The `rng` is explicit so a parallel worker can key it PER GAME — making the
multiprocess result independent of worker count and of completion order (see
`pushgo/az/parallel.py`). With the same `rng` object the logic is byte-for-byte the
original Coach loop, so the single-process path stays bit-identical (gated by
`tests/test_az_determinism.py`).
"""
from __future__ import annotations

import math

from .mcts import MCTS


def half_integer_komis(lo: float, hi: float) -> list[float]:
    """The half-integer komis in [lo, hi] (the engine forbids an integer komi, so
    komi-conditioned training samples from this grid — matching the eval sweep)."""
    return [v + 0.5 for v in range(math.floor(lo), math.ceil(hi))
            if lo <= v + 0.5 <= hi]


def selfplay_params(*, sims, search, temp_threshold, c_puct, dirichlet_alpha,
                    dirichlet_eps, gumbel_actions, gumbel_c_visit, augment_symmetries,
                    komi_range=None, komi_tail=None, settle=None, score_utility=0.0,
                    score_scale=None, score_center=None):
    """Bundle the self-play knobs into one picklable dict (for worker transport).

    `komi_range` (None or (lo, hi)): when set, each self-play game draws its komi
    uniformly from the half-integers in [lo, hi] (P5-5b komi-conditioned training);
    None keeps the fixed-komi path byte-identical.

    `komi_tail` (None or (prob, lo, hi), P5-5d K2): with probability `prob` a
    komi-conditioned game draws its komi from the SYMMETRIC wide tail instead —
    uniformly over the half-integers in ±[lo, hi] (lo/hi POSITIVE magnitudes
    beyond the base range, e.g. ±26.5…±30.5 at 5x5, where even a wipeout's ±25
    cannot beat the komi) — so wipeout-heavy self-play keeps seeing komi-decided
    outcomes. Requires `komi_range` (a 4-plane net cannot see komi); None
    (default) draws nothing extra and leaves the base rng stream untouched.

    `settle` (None or dict(veto_sims, settle_ply_cap, max_states)): when set,
    every finished game is PLAYED OUT past oracle-DEAD groups before its z /
    ownership / score targets are computed (P5-5d settle-before-scoring); None
    keeps the raw-terminal path byte-identical. `score_utility` / `score_scale`
    ride along for the WORKER to build the margin-blended predict
    (`mcts.score_utility_predict`); 0.0 keeps the plain `net.predict`.

    `score_center` (None or "game", P5-5d K1): "game" recenters the score
    utility once per game on the initial board (after the komi draw), via the
    wrapper's `recenter` hook — rng-free, one extra forward; None (default)
    keeps the uncentered path byte-identical."""
    return dict(sims=sims, search=search, temp_threshold=temp_threshold,
                c_puct=c_puct, dirichlet_alpha=dirichlet_alpha,
                dirichlet_eps=dirichlet_eps, gumbel_actions=gumbel_actions,
                gumbel_c_visit=gumbel_c_visit, augment_symmetries=augment_symmetries,
                komi_range=komi_range, komi_tail=komi_tail, settle=settle,
                score_utility=score_utility, score_scale=score_scale,
                score_center=score_center)


def selfplay_game(game, predict, params, rng):
    """One self-play game -> (examples, plies, hit_cap, info).

    examples = [(canonicalBoard, pi, z, own, score), ...], z in {+1,-1} from the
    perspective of the side to move at that board. `own` is the per-point ownership
    target (length n*n, +1 mine / -1 opp / 0 dame, transformed WITH the board under
    augmentation) and `score` the side-relative final margin in points (komi-inclusive,
    so its sign equals z) — the P2-7 ownership/score targets read from the FINAL board.
    A game whose adapter has no `final_area` (e.g. the tic-tac-toe calibration game)
    keeps the original 3-tuples `(board, pi, z)`. Move/target logic is otherwise
    identical to the original `Coach.self_play_game`.

    `info` is `{}` unless `params["settle"]` is set (P5-5d): then the finished game
    is played out past oracle-DEAD groups (`settle.settle_epilogue`) and the targets
    are computed from the SETTLED board — z becomes the sign of the side-relative
    settled margin (preserving sign(score) == z by construction) — with the
    settledness metrics returned in `info`. The settle branch consumes NO rng from
    `rng` (epilogue selection is explicit-argmax over no-noise searches), so the
    per-game-rng parallel baseline and the sequential shared-rng stream are
    unchanged by it; `hit_cap` keeps its RAW-game meaning either way.
    """
    # Komi-conditioned self-play (P5-5b): draw this game's komi from the range and
    # play the whole game at it, so the net sees varied komi (encode_komi) and its
    # value/score targets are AT that komi -> it learns komi-aware play. Gated on
    # komi_range so the fixed-komi path consumes no extra rng and stays byte-identical.
    komi_range = params.get("komi_range")
    if komi_range is not None:
        # Wide-komi TAIL (P5-5d K2): with prob tail[0] this game's komi comes from
        # the symmetric half-integer tail ±[lo, hi] beyond the base range — komis
        # even a wipeout cannot beat, so annihilation games stay komi-informative.
        # A SEPARATE param, not a wider komi_range: the eval sweep grid derives
        # from config komi_range (komi_sweep.sweep_grid) and must not widen with
        # it. Gated on komi_tail so the tail-off path consumes the IDENTICAL rng
        # stream as pre-K2 (the komi is still the stream's first draw).
        tail = params.get("komi_tail")
        if tail is not None and rng.random() < tail[0]:
            mags = half_integer_komis(tail[1], tail[2])
            game = game.with_komi(rng.choice([-m for m in reversed(mags)] + mags))
        else:
            game = game.with_komi(rng.choice(half_integer_komis(komi_range[0], komi_range[1])))
    mcts = MCTS(game, predict, c_puct=params["c_puct"], num_sims=params["sims"],
                dirichlet_alpha=params["dirichlet_alpha"],
                dirichlet_eps=params["dirichlet_eps"], rng=rng)
    board = game.getInitBoard()
    if params.get("score_center") == "game":
        # P5-5d K1: center the score utility on THIS game's expected margin —
        # one predict_full forward on the initial board, AFTER the komi draw so
        # a komi-conditioned net centers at the game's komi, BEFORE any search
        # so the never-reset Q table sees one center. Consumes no rng; gated on
        # the flag (and a plain predict has no `recenter`) so the default path
        # is byte-identical.
        recenter = getattr(predict, "recenter", None)
        if recenter is not None:
            recenter(board)
    cur, ply, pending = 1, 0, []
    while True:
        canonical = game.getCanonicalForm(board, cur)
        if params["search"] == "gumbel":
            a, pi = mcts.get_action_gumbel(canonical, num_actions=params["gumbel_actions"],
                                           add_gumbel=True, c_visit=params["gumbel_c_visit"])
        else:
            temp = 1.0 if ply < params["temp_threshold"] else 0.0
            pi = mcts.get_action_prob(canonical, temp=temp, add_noise=True)
            a = rng.choices(range(len(pi)), weights=pi)[0]
        pending.append((canonical, cur, pi))
        board, cur = game.getNextState(board, cur, a)
        ply += 1
        r = game.getGameEnded(board, cur)            # ±1 at natural end OR ply cap
        if r != 0:
            hit_cap = not getattr(board, "is_over", True)   # capped, not 2-pass
            settle = params.get("settle")
            if settle is not None:
                # P5-5d settle-before-scoring: play the endgame out past
                # oracle-DEAD groups, then target the SETTLED board. Entry per
                # the design pins: a natural end resumes from the position
                # BEFORE the final pass (replaying that pass unless vetoed); a
                # capped end resumes from the capped board under the lifted cap.
                if getattr(game, "final_area", None) is None:
                    raise ValueError("settle-before-scoring needs a game with final_area")
                from .settle import settle_epilogue
                if hit_cap:
                    entry_board, entry_action, last_pi = board, None, None
                else:
                    # last_pi feeds the FIRST veto's step-(1) fallback (best
                    # non-pass move the search VISITED). A gumbel policy is a
                    # full-support softmax — step (1) would always fire on a
                    # possibly-unvisited prior-ranked move, silently skipping
                    # the pass-masked search that actually defends (review
                    # finding) — so gumbel passes None and goes straight to it.
                    last_pi = pending[-1][2] if params["search"] != "gumbel" else None
                    entry_board, entry_action = pending[-1][0], a
                settled, info = settle_epilogue(
                    predict, entry_board, entry_action, last_pi,
                    veto_sims=settle["veto_sims"],
                    settle_ply_cap=settle["settle_ply_cap"],
                    max_states=settle["max_states"], c_puct=params["c_puct"],
                    dirichlet_alpha=params["dirichlet_alpha"],
                    dirichlet_eps=params["dirichlet_eps"])
                raw_margin = float(board.score())
                info.update(raw_margin=raw_margin, from_cap=int(hit_cap),
                            winner_flip=int((raw_margin > 0)
                                            != (info["settled_margin"] > 0)),
                            komi=float(board.rules.komi), raw_len=ply)
                area = game.final_area(settled)
                examples = []
                for (b, p, p_pi) in pending:
                    # Same relativization as the legacy path, from the SETTLED
                    # area; z = sign of the side-relative settled margin keeps
                    # the documented sign(score) == z invariant (and diverges
                    # from the raw r exactly when settlement flips the winner —
                    # logged as winner_flip).
                    own, score = game.area_targets(area, b.to_play)
                    z = 1.0 if score > 0 else -1.0
                    if params["augment_symmetries"]:
                        examples.extend(
                            (sb, spi, z, sown, score)
                            for sb, spi, sown in game.getSymmetries(b, p_pi, own=own))
                    else:
                        examples.append((b, p_pi, z, own, score))
                return examples, ply, hit_cap, info
            # P2-7 ownership/score targets, read from the FINAL board ONCE (the
            # flood-fill is O(n^2); per-position relativization is cheap). None for
            # games without the seam (tic-tac-toe) -> back-compat 3-tuples.
            get_area = getattr(game, "final_area", None)
            area = get_area(board) if get_area is not None else None
            examples = []
            for (b, p, p_pi) in pending:
                z = r if p == cur else -r
                if area is None:
                    if params["augment_symmetries"]:
                        examples.extend((sb, spi, z) for sb, spi in game.getSymmetries(b, p_pi))
                    else:
                        examples.append((b, p_pi, z))
                else:
                    # Relativize to the side-to-move's ENGINE colour (b.to_play),
                    # NOT the AZG ±1 player `p`: area_targets/ownership_target compare
                    # against BLACK/WHITE. This matches the encoder/value convention,
                    # so sign(score) == z by construction.
                    own, score = game.area_targets(area, b.to_play)
                    if params["augment_symmetries"]:
                        examples.extend(
                            (sb, spi, z, sown, score)
                            for sb, spi, sown in game.getSymmetries(b, p_pi, own=own))
                    else:
                        examples.append((b, p_pi, z, own, score))
            return examples, ply, hit_cap, {}
        if ply > 10_000:
            raise RuntimeError("self-play exceeded the hard ply guard")
