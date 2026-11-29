"""Launch a single-process AlphaZero training run (M3).

The CLI for the loop built in pushgo/az/ (MCTS + Coach + net). Defaults target
the 5x5 cliff smoke; `--game tictactoe` runs the calibration game through the
same stack. Prints per-iteration summaries (including the **cap-hit rate**, the
input to the M3 ply-cap decision, charter §5/gate b) and a final net-vs-random
win rate, then optionally saves a JSON summary.

Examples:
    python run_az.py --size 5 --rule cliff --iters 6 --games 20 --sims 25
    python run_az.py --game tictactoe --iters 8 --games 40
"""

from __future__ import annotations

import argparse
import csv
import faulthandler
import hashlib
import json
import os
import random
import shutil
import sys
import tempfile
import traceback

from pushgo.engine import Rules
from pushgo.az.coach import Coach
from pushgo.az.game import PushGoGame, default_dirichlet_alpha
from pushgo.az.mcts import MCTS
from pushgo.az.wrapper import NNetWrapper
from pushgo.provenance import provenance, provenance_line, warn_or_abort_if_dirty

RULES = {"cliff": dict(edge_push=True),
         "wall": dict(edge_push=False),
         "wrap": dict(edge_wrap=True),
         # "go" disables BOTH push directions -> ordinary place-only Go on the same
         # engine. Used to train the P5-5 5x5-Go *anchor* agent (pre-reg §8c): random-
         # rollout UCT was too weak to approach perfect play's +25, so a small trained
         # Go net plays the anchor instead. The adapter forbids every push action under
         # these flags (verified), so self-play is valid Go.
         "go": dict(push_own=False, push_enemy=False)}


def set_determinism(seed: int, *, deterministic: bool = True, threads: int = 1) -> None:
    """Seed torch + numpy and, for confirmatory runs, force deterministic CPU
    kernels + single-threaded execution so two launches at the same seed are
    bit-identical (ROADMAP P0-1, P0-2).

    This seeds torch's GLOBAL RNG (which drives network weight initialization)
    and numpy's. The per-stage `random.Random` streams come from `derive_rngs`,
    and the per-epoch training shuffle uses its own generator inside
    `NNetWrapper` — so each randomness source is seeded and decoupled.
    """
    import numpy as np
    import torch

    torch.manual_seed(seed)
    np.random.seed(seed % (2 ** 32))
    if threads:
        torch.set_num_threads(threads)
    if deterministic:
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.deterministic = True   # no-op on CPU; set anyway
        torch.backends.cudnn.benchmark = False


def derive_rngs(seed: int) -> dict:
    """Independent, named `random.Random` streams from one master seed (P0-3).

    Self-play, evaluation, and the push-share MEASUREMENT each get their own
    stream. String seeds make each stream deterministic AND independent of how
    much RNG any other stage consumed — so e.g. changing `--iters` cannot shift
    the measurement-phase draws for a fixed final net.
    """
    return {
        "selfplay": random.Random(f"{seed}:selfplay"),
        "eval": random.Random(f"{seed}:eval"),
        "measure": random.Random(f"{seed}:measure"),
        "probe": random.Random(f"{seed}:probe"),   # per-iteration strength curve
    }


def build_game_and_net(args):
    if args.game == "tictactoe":
        from pushgo.az.calibration.tictactoe import TicTacToeGame, encode_tictactoe
        game = TicTacToeGame()
        make_net = lambda: NNetWrapper(game, channels=args.channels, blocks=args.blocks,
                                       lr=args.lr, encoder=encode_tictactoe, seed=args.seed,
                                       lr_anneal_iters=args.iters)
    else:
        rules = Rules(size=args.size, komi=args.komi, **RULES[args.rule])
        game = PushGoGame(rules=rules, ply_cap=args.ply_cap)
        # K4: the score-DISTRIBUTION head rides net construction (push-Go only;
        # the tic-tac-toe calibration branch above never carries it).
        sd = dict(score_dist=args.score_dist)
        if args.komi_range:
            # Komi-CONDITIONED net (P5-5b): a 5th komi input plane so the net plays
            # komi-aware. Its balance point is then the true game-theoretic fixed
            # point, not a fixed-komi margin quantile.
            from pushgo.az.wrapper import encode_komi
            make_net = lambda: NNetWrapper(game, channels=args.channels, blocks=args.blocks,
                                           lr=args.lr, seed=args.seed, lr_anneal_iters=args.iters,
                                           encoder=encode_komi, in_planes=5, **sd)
        else:
            make_net = lambda: NNetWrapper(game, channels=args.channels, blocks=args.blocks,
                                           lr=args.lr, seed=args.seed,
                                           lr_anneal_iters=args.iters, **sd)
    return game, make_net


def measure_push_share(game, predict, n_games, sims, temp_threshold, rng, c_puct=1.5):
    """Play n_games net-vs-net (temp schedule, NO Dirichlet noise) and report the
    push share = pushes / (pushes+plain+pass), ratio of means + bootstrap CI.

    Classification uses the action encoding: pass = n*n*5; otherwise mode = a%5,
    where mode 0 is a plain placement and 1..4 are pushes. Push share is measured
    on the trained policy's *played* moves, matching the UCT-era definition.
    """
    from pushgo.stats import boot_ratio
    from pushgo.az.game import is_push_action

    A = game.getActionSize()
    pushes_per, moves_per, lengths = [], [], []
    for _ in range(n_games):
        mcts = MCTS(game, predict, num_sims=sims, c_puct=c_puct, rng=rng)
        board, cur, ply = game.getInitBoard(), 1, 0
        pushes = moves = 0
        while True:
            temp = 1.0 if ply < temp_threshold else 0.0
            pi = mcts.get_action_prob(game.getCanonicalForm(board, cur),
                                      temp=temp, add_noise=False)
            a = (max(range(A), key=pi.__getitem__) if temp == 0
                 else rng.choices(range(A), weights=pi)[0])
            if is_push_action(a, game.n):
                pushes += 1
            moves += 1
            board, cur = game.getNextState(board, cur, a)
            ply += 1
            if game.getGameEnded(board, cur) != 0 or ply > 10_000:
                break
        pushes_per.append(pushes)
        moves_per.append(moves)
        lengths.append(ply)
    est, lo, hi = boot_ratio(pushes_per, moves_per, 10_000, rng)
    return {"push_share_pct": est, "ci": [lo, hi], "n_games": n_games,
            "mean_length": sum(lengths) / len(lengths),
            "per_game": {"pushes": pushes_per, "moves": moves_per, "lengths": lengths}}


def write_bundle(bundle_dir, args, prov, summaries, checkpoint_dir, measurement=None):
    """Emit the confirmatory-run artifact bundle (ROADMAP P0-5).

    Writes into `bundle_dir`: `config.json` (the run args), `provenance.json`
    (P0-6), `summaries.json` (per-iteration), the final `best.pt` + a
    `best.pt.sha256`, and — when a push-share measurement ran — a per-game CSV
    (`push_share_per_game.csv`) plus `measurement.json`. `analyze.py --push-share`
    recomputes the headline CI from that CSV with NO model load. Returns the
    best.pt SHA256 (or None if no checkpoint was accepted).
    """
    os.makedirs(bundle_dir, exist_ok=True)
    with open(os.path.join(bundle_dir, "config.json"), "w") as f:
        json.dump(vars(args), f, indent=2)
    with open(os.path.join(bundle_dir, "provenance.json"), "w") as f:
        json.dump(prov, f, indent=2)
    with open(os.path.join(bundle_dir, "summaries.json"), "w") as f:
        json.dump(summaries, f, indent=2)

    digest = None
    best_src = os.path.join(checkpoint_dir, "best.pt")
    if os.path.exists(best_src):
        best_dst = os.path.join(bundle_dir, "best.pt")
        shutil.copyfile(best_src, best_dst)
        with open(best_dst, "rb") as f:
            digest = hashlib.sha256(f.read()).hexdigest()
        with open(best_dst + ".sha256", "w") as f:
            f.write(f"{digest}  best.pt\n")

    if measurement and measurement.get("per_game"):
        pg = measurement["per_game"]
        with open(os.path.join(bundle_dir, "push_share_per_game.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["game", "pushes", "moves", "length"])
            for i, (pu, mv, ln) in enumerate(zip(pg["pushes"], pg["moves"], pg["lengths"])):
                w.writerow([i, pu, mv, ln])
        with open(os.path.join(bundle_dir, "measurement.json"), "w") as f:
            json.dump({"push_share_pct": measurement["push_share_pct"],
                       "ci": measurement["ci"], "n_games": measurement["n_games"],
                       "mean_length": measurement["mean_length"],
                       "per_game_csv": "push_share_per_game.csv"}, f, indent=2)
    return digest


def iter_line(s, arena_games) -> str:
    """One iteration's live log line from its summary dict.

    Module-level (not a closure) because it runs inside the Coach's `on_iter`
    callback: an exception here ABORTS a detached multi-hour run, so every
    formatting branch (incl. the retention None-paths) is pinned by tests
    (`test_komi_conditioning.py` K3 section). The ACCEPT/reject, 'vs UCT@',
    and 'settle:' tokens are grepped by the box docs — keep them stable;
    new tokens append AFTER existing ones."""
    arena_str = f"arena {s['arena_new_wins']}/{arena_games}"
    ci = s.get("arena_ci")
    if ci:
        arena_str += f" [{ci[0]:.0%},{ci[1]:.0%}]"
    line = (f"iter {s['iter']:2d}  ex={s['examples']:4d}  cap_hit={s['cap_hit_rate']:6.1%}  "
            f"loss {s['loss_start']:.3f}->{s['loss_end']:.3f}  "
            f"{arena_str}  {'ACCEPT' if s['accepted'] else 'reject'}")
    st = s.get("strength")
    if st:
        line += f"  vs {st['anchor']} {st['winrate']:.0%}"
    se = s.get("settle")
    if se:
        # P5-5d live settle metrics (appended; see the token note above).
        line += (f"  settle: dead {se['raw_dead_frac']:.0%}->"
                 f"{se['settled_dead_frac']:.0%} flip {se['flip_rate']:.0%} "
                 f"+plies {se['settle_plies'] / max(1, se['games']):.0f} "
                 f"veto {se['vetoes'] / max(1, se['games']):.1f} "
                 f"sp {s.get('selfplay_secs', 0):.0f}s")
    ret = s.get("retention")
    if ret:
        # P5-5d K3 live komi-retention read. The n/a branch must never
        # format a None winrate (an empty bucket that iteration).
        if ret["gap"] is not None:
            line += (f"  komi-ret lo {ret['lo_winrate']:.0%}({ret['lo_n']}) "
                     f"hi {ret['hi_winrate']:.0%}({ret['hi_n']}) "
                     f"gap {ret['gap']:+.2f}")
        else:
            line += (f"  komi-ret n/a "
                     f"(lo n={ret['lo_n']} hi n={ret['hi_n']})")
        if ret.get("eroded"):
            line += "  RETENTION-ERODED"
    return line


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--game", default="pushgo", choices=["pushgo", "tictactoe"])
    ap.add_argument("--size", type=int, default=5)
    ap.add_argument("--rule", default="cliff", choices=list(RULES))
    ap.add_argument("--komi", type=float, default=0.5)
    ap.add_argument("--komi-range", type=float, nargs=2, default=None, metavar=("LO", "HI"),
                    help="komi-CONDITIONED training (P5-5b): draw each self-play game's "
                         "komi uniformly from the half-integers in [LO, HI] and feed it to "
                         "the net (5th input plane) so it learns komi-aware play. Enables the "
                         "komi-aware fixed-point fair-komi measurement. Default None = fixed "
                         "--komi. (--komi is still the eval/arena komi.)")
    ap.add_argument("--komi-tail", type=float, nargs=3, default=None,
                    metavar=("P", "LO", "HI"),
                    help="wide-komi TAIL for komi-conditioned self-play (P5-5d K2): "
                         "with probability P a game's komi is drawn uniformly from "
                         "the half-integers of the SYMMETRIC tail ±[LO, HI] (LO/HI "
                         "positive magnitudes beyond the training range, e.g. "
                         "26.5 30.5 at 5x5) instead of from --komi-range — so "
                         "wipeout games, which beat every in-range komi, still "
                         "produce komi-DECIDED outcomes. Requires --komi-range. "
                         "The eval sweep grid still derives from --komi-range "
                         "alone (the tail never widens it). Default None = no tail.")
    ap.add_argument("--arena-komi-range", type=float, nargs=2, default=None,
                    metavar=("LO", "HI"),
                    help="komi-RANDOMIZED eval-gate arena (P5-5b): each colour-swapped "
                         "arena pair plays at a komi drawn uniformly from the "
                         "half-integers in [LO, HI], so checkpoint acceptance gates "
                         "ALL-komi strength (pair it with --komi-range). Default None "
                         "= the fixed --komi arena.")
    ap.add_argument("--ply-cap", type=int, default=None, help="default 5*n*n")
    ap.add_argument("--score-utility", type=float, default=0.0,
                    help="P5-5d: blend the net's predicted margin into the self-play "
                         "search value, v' = v + COEFF*tanh(score/scale) "
                         "(mcts.score_utility_predict), so search can prefer cleanup "
                         "lines over the cached raw-terminal ±1; the eval-gate arena "
                         "uses the same blended predict. Default 0 = plain predict, "
                         "byte-identical. push-Go only.")
    ap.add_argument("--score-scale", type=float, default=None,
                    help="tanh scale for --score-utility, in points; default n*n")
    ap.add_argument("--score-center", choices=["game"], default=None,
                    help="P5-5d K1: recenter the score utility once per GAME on "
                         "the initial board (after the komi draw) — v' = v + "
                         "COEFF*tanh((score-x0)/scale) with x0 = the net's "
                         "predicted margin for that game, mover-sign-consistent "
                         "— so the utility rewards margin RELATIVE to the game's "
                         "starting expectation instead of pulling every won game "
                         "toward the wipeout. Requires --score-utility > 0. "
                         "Default None = uncentered, byte-identical.")
    ap.add_argument("--score-dist", action="store_true",
                    help="P5-5d K4: add the score-DISTRIBUTION head — a "
                         "log-softmax belief over the 2n^2+1 integer PRE-komi "
                         "area margins, mover-relative — so EVERY game "
                         "(wipeouts included) supervises a komi-FREE margin "
                         "belief; komi re-enters as a threshold via the input "
                         "plane. FRESH nets only: a checkpoint without the head "
                         "cannot warm-start a head-on net (and vice versa) — "
                         "both fail loudly at load; resuming a --score-dist run "
                         "requires passing --score-dist again. Default off = "
                         "the pre-K4 architecture, byte-identical.")
    ap.add_argument("--retention-buckets", type=float, nargs=2, default=None,
                    metavar=("LO", "HI"),
                    help="P5-5d K3: komi-bucket edges for the live per-iteration "
                         "retention read — Black settled-win rate at komi <= LO "
                         "vs >= HI (both inside --komi-range; K2 tail games are "
                         "always excluded). Default None derives terciles of "
                         "--komi-range. Requires --komi-range + --settle-selfplay.")
    ap.add_argument("--retention-alarm", type=float, nargs=2, default=None,
                    metavar=("GAP", "N"),
                    help="P5-5d K3: pre-registered erosion alarm — flag the run "
                         "RETENTION-ERODED once the retention gap reads below GAP "
                         "for N consecutive iterations (any window; a missing "
                         "reading breaks the window). Marks the summary + live "
                         "line; does NOT abort the run (the pre-reg decides what "
                         "invalidity means). Requires --komi-range + "
                         "--settle-selfplay. CAVEAT for resumable queues: the "
                         "window is evaluated over THIS process's iterations only "
                         "— an --init-from resume restarts it, and a re-run into "
                         "the same --bundle/--out OVERWRITES summaries.json with "
                         "only the new segment — so a K5/K6 pre-reg must either "
                         "forbid resumes for the gated run or pin a post-hoc "
                         "recompute over ALL segments' records (per-segment out "
                         "files, or the appended run.log komi-ret lines).")
    ap.add_argument("--settle-selfplay", action="store_true",
                    help="P5-5d settle-before-scoring: play each finished self-play "
                         "game out past oracle-DEAD groups (pass-veto, symmetric, "
                         "oracle = gate only, superko-exact) and compute the "
                         "z/ownership/score targets from the SETTLED board. Default "
                         "off = raw-terminal targets, byte-identical. push-Go only.")
    ap.add_argument("--settle-veto-sims", type=int, default=None,
                    help="search budget for the settle epilogue's per-ply and "
                         "pass-masked searches; default = --sims")
    ap.add_argument("--settle-ply-cap", type=int, default=None,
                    help="ADDITIONAL epilogue plies allowed past the raw terminal "
                         "(the epilogue runs under its own lifted-cap game clone, "
                         "distinct from --ply-cap); default 8*n*n")
    ap.add_argument("--settle-max-states", type=int, default=100_000,
                    help="L&D-oracle state budget per group query during settling; "
                         "UNKNOWN never vetoes, so a tighter budget degrades safely "
                         "toward less settling (never a wrong veto)")
    ap.add_argument("--accept-threshold", type=float, default=0.55,
                    help="eval-gate arena win-rate needed to accept a new net")
    ap.add_argument("--channels", type=int, default=32)
    ap.add_argument("--blocks", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--iters", type=int, default=15)
    ap.add_argument("--games", type=int, default=40)
    ap.add_argument("--sims", type=int, default=50)
    ap.add_argument("--eval-sims", type=int, default=100)
    ap.add_argument("--arena-games", type=int, default=20)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--replay-window", type=int, default=5)
    ap.add_argument("--temp-threshold", type=int, default=10)
    ap.add_argument("--dirichlet-alpha", type=float, default=None,
                    help="root Dirichlet alpha; default derives ~10/legal-moves "
                         "from the initial board (ROADMAP P1-15: ~0.38 on 5x5)")
    ap.add_argument("--search", default="puct", choices=["puct", "gumbel"],
                    help="root search: 'puct' (visit-count + Dirichlet) or 'gumbel' "
                         "(Gumbel-Top-k + Sequential Halving, ROADMAP P2-6)")
    ap.add_argument("--gumbel-actions", type=int, default=16,
                    help="Gumbel candidate count m (only used with --search gumbel)")
    ap.add_argument("--vs-random", type=int, default=20, help="final eval games vs random")
    ap.add_argument("--vs-uct", type=int, default=0,
                    help="final eval games vs a vanilla UCT@--uct-sims opponent, "
                         "reported with a Wilson CI (ROADMAP P2-1; push-Go only)")
    ap.add_argument("--uct-sims", type=int, default=50, help="UCT opponent sims/move")
    ap.add_argument("--strength-probe", type=int, default=0,
                    help="games to measure net vs UCT@--uct-sims EACH iteration, "
                         "building a per-iteration strength curve (ROADMAP P2-3; "
                         "push-Go only). 0 = off")
    ap.add_argument("--vs-checkpoint", default=None,
                    help="path to a prior best.pt; adds a 'prev-best' ladder rung "
                         "(net vs that checkpoint) with a Wilson CI (ROADMAP P2-2)")
    ap.add_argument("--measure-push-share", type=int, default=0,
                    help="games to measure trained-policy push share (M3 gate c)")
    ap.add_argument("--measure-sims", type=int, default=25)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=0,
                    help="torch CPU threads; 0 = single-thread (reproducible)")
    ap.add_argument("--workers", type=int, default=0,
                    help="parallel self-play worker processes (ROADMAP P6-2; push-Go "
                         "only). 0 = sequential shared-rng path (default, bit-identical "
                         "to existing runs). >0 = reproducible per-game-seeded workers "
                         "(result is worker-count-independent); use for 7x7 scaling.")
    ap.add_argument("--nondeterministic", action="store_true",
                    help="disable torch deterministic kernels (faster, NOT reproducible)")
    ap.add_argument("--checkpoint-dir", default=None)
    ap.add_argument("--init-from", default=None,
                    help="warm-start: load initial net weights from this checkpoint "
                         "(e.g. a prior run's checkpoints/best.pt) instead of a fresh "
                         "random net, so a stopped/crashed run continues improving from "
                         "where it left off. Optimizer + replay buffer still start fresh; "
                         "eval-gating protects best.pt through the brief warm-up.")
    ap.add_argument("--init-weights-only", action="store_true",
                    help="with --init-from: load WEIGHTS only — fresh optimizer + "
                         "full-LR cosine schedule over THIS run's --iters — instead of "
                         "resuming the donor's optimizer/schedule (which sits at its "
                         "annealed floor LR and would freeze a RE-TARGETING run, e.g. "
                         "P5-5d settled targets). Plain --init-from keeps the resume "
                         "semantics unchanged (bug-aztrain-5).")
    ap.add_argument("--out", default=None, help="optional JSON summary path")
    ap.add_argument("--bundle", default=None,
                    help="emit the confirmatory artifact bundle to this dir (ROADMAP "
                         "P0-5): config + best.pt+sha256 + per-iter summaries + "
                         "per-game measurement CSV + provenance. Use results/az/<run>/")
    ap.add_argument("--allow-dirty", action="store_true",
                    help="allow writing a --bundle from a DIRTY working tree (the "
                         "result is NOT reproducible-from-commit; for non-confirmatory "
                         "/ product runs). Without it, a dirty tree + --bundle aborts.")
    args = ap.parse_args()

    # Resolve derived settle/score defaults BEFORE vars(args) is dumped into
    # the bundle config.json, so the recorded config carries the EFFECTIVE
    # values — and stays null when the feature is OFF (a bundle reader can
    # trust: non-null settle knobs <=> settling actually ran).
    if args.settle_selfplay:
        if args.settle_veto_sims is None:
            args.settle_veto_sims = args.sims
        if args.settle_ply_cap is None:
            args.settle_ply_cap = 8 * args.size * args.size
    if args.score_utility and args.score_scale is None:
        args.score_scale = float(args.size * args.size)
    if args.score_center and not args.score_utility:
        ap.error("--score-center requires --score-utility > 0 (there is no "
                 "utility to center)")
    if args.komi_tail:
        # Config mistakes, not no-ops (the --score-center guard pattern): a
        # 4-plane net cannot SEE a randomized komi, and a malformed tail would
        # only surface as an IndexError mid-self-play on a detached run.
        from pushgo.az.selfplay import half_integer_komis
        p, lo, hi = args.komi_tail
        if not args.komi_range:
            ap.error("--komi-tail requires --komi-range (the tail is a mixture "
                     "component over the komi-conditioned draw; a fixed-komi "
                     "net cannot see the tail komi)")
        if not 0.0 < p <= 1.0:
            ap.error("--komi-tail P must be in (0, 1]")
        if not 0.0 < lo <= hi:
            ap.error("--komi-tail magnitudes must satisfy 0 < LO <= HI "
                     "(the tail is symmetric: ±[LO, HI])")
        if not half_integer_komis(lo, hi):
            ap.error(f"--komi-tail [{lo}, {hi}] contains no half-integer komi")
    if args.retention_buckets or args.retention_alarm:
        # Retention reads the settle margins of komi-VARIED games — either flag
        # without those inputs would be a silent no-op alarm on a detached run.
        flag = "--retention-buckets" if args.retention_buckets else "--retention-alarm"
        if not args.komi_range:
            ap.error(f"{flag} requires --komi-range (retention buckets "
                     "komi-varied games)")
        if not args.settle_selfplay:
            ap.error(f"{flag} requires --settle-selfplay (the retention read "
                     "consumes the settle margins triples)")
    if args.retention_buckets:
        blo, bhi = args.retention_buckets
        if not (args.komi_range[0] <= blo < bhi <= args.komi_range[1]):
            ap.error("--retention-buckets must satisfy komi_range LO <= "
                     "bucket LO < bucket HI <= komi_range HI")
    if args.retention_alarm:
        gap, n = args.retention_alarm
        if n < 1 or n != int(n):
            ap.error("--retention-alarm N must be a positive integer")
        if not -1.0 < gap <= 1.0:
            ap.error("--retention-alarm GAP is a win-rate difference in (-1, 1]")
        args.retention_alarm = [gap, int(n)]   # recorded in config as given
    if args.retention_buckets or args.retention_alarm:
        # The EFFECTIVE buckets (explicit or derived terciles) must each hold a
        # drawable half-integer komi, or the gap is None every iteration and the
        # None-breaks-window rule means the alarm can NEVER fire — a permanently
        # dead pre-registered gate on a detached run (review finding).
        from pushgo.az.retention import retention_buckets_default
        from pushgo.az.selfplay import half_integer_komis
        blo, bhi = (args.retention_buckets if args.retention_buckets
                    else retention_buckets_default(args.komi_range))
        if not half_integer_komis(args.komi_range[0], blo) \
                or not half_integer_komis(bhi, args.komi_range[1]):
            ap.error(f"retention buckets are EMPTY - no drawable half-integer "
                     f"komi in [{args.komi_range[0]}, {blo}] or "
                     f"[{bhi}, {args.komi_range[1]}]; the retention read would "
                     "be n/a every iteration and the alarm could never fire")

    # Crash diagnosability (audit): on a detached multi-hour run, make a failure
    # leave evidence. faulthandler dumps a traceback to stderr on a fatal signal
    # (e.g. a worker segfault); the excepthook records any uncaught exception into
    # the bundle so a crash isn't a black box. (An OS OOM-kill / SIGKILL is
    # uncatchable and leaves nothing here - lower --workers if that recurs.)
    faulthandler.enable()
    if args.bundle:
        def _crash_hook(et, ev, tb):
            try:
                os.makedirs(args.bundle, exist_ok=True)
                with open(os.path.join(args.bundle, "FAILED.txt"), "w") as f:
                    f.write("".join(traceback.format_exception(et, ev, tb)))
            except Exception:        # noqa: BLE001 - never mask the original crash
                pass
            sys.__excepthook__(et, ev, tb)
        sys.excepthook = _crash_hook

    set_determinism(args.seed, deterministic=not args.nondeterministic,
                    threads=args.threads or 1)
    prov = provenance(extra={"seed": args.seed,
                             "deterministic": not args.nondeterministic,
                             "game": args.game, "rule": args.rule, "size": args.size})
    print(provenance_line(prov), flush=True)
    warn_or_abort_if_dirty(prov, writing_bundle=bool(args.bundle),
                           allow_dirty=args.allow_dirty)

    rngs = derive_rngs(args.seed)
    game, make_net = build_game_and_net(args)
    # Root Dirichlet alpha: derive ~10/legal-moves from the board unless the user
    # pinned it (ROADMAP P1-15 — a Go-sized alpha would starve a ~26-action board).
    alpha = (args.dirichlet_alpha if args.dirichlet_alpha is not None
             else default_dirichlet_alpha(game))
    net = make_net()
    if args.init_from:
        # Warm-start (resume): reload weights AND the optimizer + cosine-LR-schedule
        # position so a stopped/crashed run continues improving — and the LR resumes
        # near where it left off instead of re-annealing from full LR each resume
        # (bug-aztrain-5). The replay buffer still starts fresh; the eval-gate keeps
        # best.pt from regressing during warm-up. (Old checkpoints carry only
        # weights; then the optimizer/schedule start fresh.)
        if os.path.isfile(args.init_from):
            folder, fname = os.path.split(args.init_from)
            # --init-weights-only (P5-5d): a RE-TARGETING warm start gets a fresh
            # optimizer + full-LR schedule; a plain resume keeps the donor's.
            net.load_checkpoint(folder or ".", fname,
                                restore_optimizer=not args.init_weights_only)
            print(f"warm-start: loaded initial weights from {args.init_from}"
                  f"{' (weights only; fresh optimizer/schedule)' if args.init_weights_only else ''}",
                  flush=True)
        else:
            print(f"WARNING: --init-from {args.init_from} not found - starting fresh",
                  flush=True)
    checkpoint_dir = args.checkpoint_dir or tempfile.mkdtemp()

    # Persist config + provenance EARLY so a crash still leaves a self-describing,
    # diagnosable bundle (write_bundle re-writes them on success). (audit)
    if args.bundle:
        os.makedirs(args.bundle, exist_ok=True)
        with open(os.path.join(args.bundle, "config.json"), "w") as f:
            json.dump(vars(args), f, indent=2)
        with open(os.path.join(args.bundle, "provenance.json"), "w") as f:
            json.dump(prov, f, indent=2)

    # Per-iteration strength curve (ROADMAP P2-3): probe the net vs a FIXED UCT
    # anchor each iteration. Its own RNG stream keeps it decoupled (P0-3).
    strength_probe = None
    if args.strength_probe and args.game == "pushgo":
        from pushgo.az.eval import arena_ci, net_chooser, uct_chooser
        rprobe = rngs["probe"]
        probe_n, anchor_sims, esims = args.strength_probe, args.uct_sims, args.eval_sims
        srch, gact = args.search, args.gumbel_actions

        def strength_probe(predict):
            res = arena_ci(
                game,
                make_a=lambda: net_chooser(game, predict, esims, rprobe,
                                           search=srch, gumbel_actions=gact),
                make_b=lambda: uct_chooser(game, anchor_sims, rprobe),
                n=probe_n, rng=rprobe)
            return {"anchor": f"UCT@{anchor_sims}", "wins": res["wins"],
                    "n": res["n"], "winrate": res["winrate"], "ci": res["ci"]}

    # Payload to rebuild (game, net) inside parallel self-play workers (P6-2).
    selfplay_build = None
    if args.game == "pushgo":
        selfplay_build = dict(size=args.size, komi=args.komi, ply_cap=game.ply_cap,
                              rule_flags=RULES[args.rule], channels=args.channels,
                              blocks=args.blocks,
                              komi_conditioned=bool(args.komi_range),
                              score_dist=args.score_dist)

    # P5-5d settle-before-scoring knobs (push-Go only; None keeps the raw path
    # byte-identical). Bundled here so Coach._selfplay_params transports them to
    # the parallel workers via the one params dict.
    settle = None
    if args.settle_selfplay and args.game == "pushgo":
        settle = dict(veto_sims=args.settle_veto_sims,
                      settle_ply_cap=args.settle_ply_cap,
                      max_states=args.settle_max_states)

    coach = Coach(game, net, make_net, num_iters=args.iters, games_per_iter=args.games,
                  mcts_sims=args.sims, eval_sims=args.eval_sims,
                  temp_threshold=args.temp_threshold, train_epochs=args.epochs,
                  batch_size=64, replay_window=args.replay_window,
                  dirichlet_alpha=alpha,
                  arena_games=args.arena_games, accept_threshold=args.accept_threshold,
                  augment_symmetries=(args.game == "pushgo"),
                  strength_probe=strength_probe,
                  search=args.search, gumbel_actions=args.gumbel_actions,
                  parallel_workers=(args.workers if args.game == "pushgo" else 0),
                  master_seed=args.seed, selfplay_build=selfplay_build,
                  komi_range=(args.komi_range if args.game == "pushgo" else None),
                  komi_tail=(args.komi_tail if args.game == "pushgo" else None),
                  arena_komi_range=(args.arena_komi_range if args.game == "pushgo"
                                    else None),
                  settle=settle,
                  score_utility=(args.score_utility if args.game == "pushgo" else 0.0),
                  score_scale=args.score_scale,
                  score_center=(args.score_center if args.game == "pushgo" else None),
                  retention_buckets=(args.retention_buckets
                                     if args.game == "pushgo" else None),
                  retention_alarm=(args.retention_alarm
                                   if args.game == "pushgo" else None),
                  checkpoint_dir=checkpoint_dir,
                  rng=rngs["selfplay"])

    print(f"== AZ run: {args.game} size={args.size} rule={args.rule} "
          f"ply_cap={game.ply_cap if args.game == 'pushgo' else 'n/a'} "
          f"net={args.channels}x{args.blocks} sims={args.sims} "
          f"dir_alpha={alpha:.3f} search={args.search} ==", flush=True)
    def _emit_iter(s):   # print each iteration's summary LIVE so the log streams (flush per line)
        print(iter_line(s, args.arena_games), flush=True)

    summaries = coach.learn(on_iter=_emit_iter)

    caps = [s["cap_hit_rate"] for s in summaries]
    tail = caps[-3:] if len(caps) >= 3 else caps
    print(f"\ncap-hit: first={caps[0]:.1%}  last={caps[-1]:.1%}  "
          f"mean={sum(caps) / len(caps):.1%}  mean(last {len(tail)})={sum(tail) / len(tail):.1%}",
          flush=True)

    # final strength ladder (ROADMAP P2-2): net vs {random, UCT@N, prev-best},
    # each a colour-swapped match with a Wilson CI — so "beats UCT@N by a clear
    # margin" is answerable and strength vs a prior checkpoint is checkable.
    from pushgo.az.eval import arena_ci, net_chooser, random_chooser, uct_chooser
    ru = rngs["eval"]
    rungs = []
    if args.vs_random:
        rungs.append(("random", lambda: random_chooser(game, ru), args.vs_random))
    if args.vs_uct and args.game == "pushgo":
        rungs.append((f"UCT@{args.uct_sims}",
                      lambda: uct_chooser(game, args.uct_sims, ru), args.vs_uct))
    if args.vs_checkpoint:
        prev = make_net()
        pf, pn = os.path.split(args.vs_checkpoint)
        prev.load_checkpoint(pf or ".", pn)
        ng = args.vs_uct or args.vs_random or 20
        rungs.append(("prev-best",
                      lambda: net_chooser(game, prev.predict, args.eval_sims, ru), ng))
    if rungs:
        print("final strength ladder (net vs each, colour-swapped):", flush=True)
        for name, make_opp, ng in rungs:
            res = arena_ci(
                game,
                make_a=lambda: net_chooser(game, net.predict, args.eval_sims, ru,
                                           search=args.search,
                                           gumbel_actions=args.gumbel_actions),
                make_b=make_opp, n=ng, rng=ru)
            print(f"  vs {name:<12} {res['wins']:>3}/{res['n']:<3} "
                  f"({res['winrate']:5.0%}) [95% Wilson {res['ci'][0]:.0%}, "
                  f"{res['ci'][1]:.0%}]", flush=True)

    measurement = None
    if args.measure_push_share and args.game == "pushgo":
        measurement = measure_push_share(game, net.predict, args.measure_push_share,
                                         args.measure_sims, args.temp_threshold, rngs["measure"])
        print(f"push share (trained policy, n={measurement['n_games']}): "
              f"{measurement['push_share_pct']:.1f}% "
              f"[95% {measurement['ci'][0]:.1f}, {measurement['ci'][1]:.1f}]  "
              f"mean_len={measurement['mean_length']:.1f}  (UCT-era cliff = 35.3%)", flush=True)

    if args.out:
        with open(args.out, "w") as f:
            json.dump({"args": vars(args), "provenance": prov,
                       "summaries": summaries}, f, indent=2)
        print(f"wrote {args.out}", flush=True)

    if args.bundle:
        digest = write_bundle(args.bundle, args, prov, summaries, checkpoint_dir, measurement)
        tag = (f"  (best.pt sha256 {digest[:12]}...)" if digest
               else "  (no best.pt saved - no iteration was accepted)")
        print(f"wrote artifact bundle to {args.bundle}{tag}", flush=True)


if __name__ == "__main__":
    main()
