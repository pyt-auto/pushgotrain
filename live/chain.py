"""One chain job: resume from the last published state, iterate under a time
guard, publish.

State of a chain (store state file `<chain>.json`):
    chain, rule, recipe_hash, seed, iter (iterations completed), job (jobs run),
    latest_tag (release holding the current net + replay window), net_sha256,
    retention_gaps, done, updated, job_finished (when the last job ended),
    halted (set when an iteration falls outside the health bands, live/health.py;
    a halted chain runs nothing until a person removes the key).

A release `<chain>-i<iter>` holds everything needed to continue:
    net.pt         weights + Adam + LR-schedule position (NNetWrapper checkpoint)
    perm_gen.pt    the training-shuffle generator's state
    replay.npz     the replay window, lossless (live/replay.py)
    games.jsonl    one line per game played since the previous release
    summaries.json per-iteration summaries since the previous release

Time guard: an iteration starts only if the time left exceeds the longest
iteration seen so far times `guard_factor`. If the job is killed anyway, the
unfinished work was never published, so the next job resumes from the last
release: an iteration is either published whole or lost whole.

Publishing every `publish_every` iterations (not only at the end) bounds what a
killed job can lose.

Hang guard (live/phasewatch.py): the steps after self-play run under a watch
that logs a heartbeat and fails the job when the process is blocked, and a
deadline `budget_secs + DEADLINE_GRACE_SECS` after the loop starts dumps every
thread's stack and exits, before GitHub's job timeout would cancel it in silence.

Subnormal guard (live/denormal.py): the whole job runs with flush-to-zero on in
the main thread, the starting net and optimizer state are cleaned of subnormal
values, and the runner's CPU is logged and recorded in each iteration's summary.
Subnormal weights made training 17x slower on Intel runners (the wrap7 timeouts).
"""
from __future__ import annotations

import gzip
import json
import os
import shutil
import tempfile
import time
from datetime import datetime, timezone

from . import recipe as recipe_mod
from . import replay as replay_io
from .build import capture
from .denormal import cpu_line, cpu_model, flush_denormals, zero_subnormals
from .health import check_iteration
from .iteration import ChainTrainer
from .phasewatch import PhaseWatch, arm_deadline, disarm_deadline
from .validate import GameValidator


# Past the budget, still inside chain.yml's timeout-minutes: 18900 s budget + 1500 s
# + about 2 minutes of job setup = about 342 of the 350 minutes. Generous on purpose: a
# slow last iteration that would have finished before the timeout is not cut short.
DEADLINE_GRACE_SECS = 1500


class ChainError(RuntimeError):
    pass


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _komis(kwargs, game) -> list[float]:
    from pushgo.az.selfplay import half_integer_komis
    ks = set()
    if kwargs.get("komi_range"):
        ks.update(half_integer_komis(*kwargs["komi_range"]))
    else:
        ks.add(float(game.rules.komi))
    if kwargs.get("komi_tail"):
        _p, lo, hi = kwargs["komi_tail"]
        mags = half_integer_komis(lo, hi)
        ks.update(mags + [-m for m in mags])
    return sorted(ks)


def run_job(store, chain: str, rule: str, **kwargs) -> dict:
    """Run one job of `chain` with flush-to-zero on; returns the new chain state.

    Keywords: see _run_job."""
    with flush_denormals() as ftz:
        return _run_job(store, chain, rule, ftz=ftz, **kwargs)


def _run_job(store, chain: str, rule: str, *, workdir, seed: int = 0, workers: int = 1,
             threads: int = 1, overrides: dict | None = None, budget_secs: float = 5.25 * 3600,
             guard_factor: float = 1.25, max_iters: int | None = None,
             publish_every: int = 4, init_from: str | None = None, log=print,
             clock=time.monotonic, ftz: bool = False) -> dict:
    t_start = clock()
    fl = recipe_mod.recipe_flags(rule, overrides)
    rhash = recipe_mod.recipe_hash(fl)
    target = int(fl["--iters"][0])
    state = store.read_state(chain)
    if state is None:
        state = {"chain": chain, "rule": rule, "recipe_hash": rhash, "seed": seed,
                 "iter": 0, "job": 0, "latest_tag": None, "net_sha256": None,
                 "retention_gaps": [], "done": False, "created": _now()}
        log(f"[{chain}] new chain: rule={rule} recipe={rhash} seed={seed} target={target} iters")
    else:
        for k, want in (("rule", rule), ("recipe_hash", rhash), ("seed", seed)):
            if state[k] != want:
                raise ChainError(f"chain {chain}: state has {k}={state[k]!r} but this job "
                                 f"was started with {want!r}; refusing to mix recipes")
    if state["done"] or state["iter"] >= target:
        log(f"[{chain}] already done ({state['iter']}/{target} iterations)")
        return state
    if state.get("halted"):
        log(f"[{chain}] halted at iter {state['halted']['iter']}: "
            f"{'; '.join(state['halted']['problems'])}; remove 'halted' from the state to resume")
        return state

    workdir = os.path.abspath(workdir)
    os.makedirs(workdir, exist_ok=True)
    ckpt = tempfile.mkdtemp(prefix="ckpt-", dir=workdir)
    resume_dir = None
    if state["latest_tag"]:
        resume_dir = tempfile.mkdtemp(prefix="resume-", dir=workdir)
        manifest = store.fetch(state["latest_tag"], resume_dir)
        if manifest["files"]["net.pt"]["sha256"] != state["net_sha256"]:
            raise ChainError(f"release {state['latest_tag']} net hash does not match the chain state")
        init_from = None          # the release, not a donor, is the starting point

    argv = recipe_mod.chain_argv(fl, seed=seed, workers=workers, threads=threads,
                                 checkpoint_dir=ckpt, init_from=init_from)
    built = capture(argv)
    coach = built.coach()
    net = built.net
    if resume_dir:
        net.load_checkpoint(resume_dir, "net.pt", restore_optimizer=True)
        _load_perm_gen(net, os.path.join(resume_dir, "perm_gen.pt"))
    zeroed = zero_subnormals(net)        # a release or donor saved before flush-to-zero
    cpu = cpu_model()
    coach._retention_gaps = list(state.get("retention_gaps", []))

    payload = {**coach.selfplay_build, "params": coach._selfplay_params()}
    from pushgo.az.parallel import SelfPlayPool
    from pushgo.engine import Rules
    base_rules = Rules(size=payload["size"], komi=payload["komi"], **payload["rule_flags"])
    validator = GameValidator(built.game, _komis(built.kwargs, built.game))
    pool = SelfPlayPool(payload, workers)
    watch = PhaseWatch(log=lambda m: log(f"[{chain}] {m}"))
    trainer = ChainTrainer(coach, pool, validator, base_rules, seed,
                           log=lambda m: log(f"[{chain}] {m}"), watch=watch)
    if resume_dir:
        trainer.load_window(replay_io.load(os.path.join(resume_dir, "replay.npz")))
    log(f"[{chain}] job {state['job']}: start at iter {state['iter']}/{target} "
        f"({'resumed from ' + state['latest_tag'] if resume_dir else 'fresh' + (' from donor' if init_from else '')}); "
        f"window={len(trainer.light_window)} workers={workers} budget={budget_secs:.0f}s")
    log(f"[{chain}] {cpu_line(ftz)}; zeroed {zeroed} subnormal values in the starting "
        f"net + optimizer state")

    pending_s, pending_g, longest = [], [], 0.0
    stop_after = state["iter"] + max_iters if max_iters is not None else target
    arm_deadline(budget_secs + DEADLINE_GRACE_SECS)
    try:
        while state["iter"] < min(target, stop_after):
            left = budget_secs - (clock() - t_start)
            if longest and left < longest * guard_factor:
                log(f"[{chain}] time guard: {left:.0f}s left < {guard_factor} x longest "
                    f"iteration ({longest:.0f}s); stopping before iter {state['iter']}")
                break
            it = state["iter"]
            t_it = clock()
            summary, games = trainer.run(it)
            summary["cpu"] = cpu
            longest = max(longest, clock() - t_it)
            pending_s.append(summary)
            pending_g.extend(games)
            state["iter"] = it + 1
            state["retention_gaps"] = list(coach._retention_gaps)
            log(f"[{chain}] iter {it}: {summary['games']} games ({summary['dropped_games']} dropped) "
                f"loss {summary['loss_start']:.3f}->{summary['loss_end']:.3f} "
                f"gate {summary['arena_new_wins']}/{coach.arena_games} "
                f"{'ACCEPT' if summary['accepted'] else 'reject'} {summary['iteration_secs']:.0f}s")
            problems = check_iteration(summary, int(fl["--games"][0]))
            if problems:
                state["halted"] = {"iter": it, "problems": problems, "at": _now()}
                log(f"[{chain}] HALT after iter {it}: {'; '.join(problems)}")
                break
            if len(pending_s) >= publish_every or state["iter"] >= min(target, stop_after):
                _publish(store, chain, state, trainer, rhash, built, pending_s, pending_g, workdir, log)
                pending_s, pending_g = [], []
        if pending_s:
            _publish(store, chain, state, trainer, rhash, built, pending_s, pending_g, workdir, log)
    finally:
        disarm_deadline()
        watch.close()
        pool.close()
        shutil.rmtree(ckpt, ignore_errors=True)
        if resume_dir:
            shutil.rmtree(resume_dir, ignore_errors=True)

    state["job"] += 1
    state["done"] = state["iter"] >= target
    state["updated"] = state["job_finished"] = _now()
    store.write_state(chain, state)
    return state


def _save_perm_gen(net, path) -> None:
    import torch
    gen = getattr(net, "_perm_gen", None)
    torch.save({"state": gen.get_state() if gen is not None else None}, path)


def _load_perm_gen(net, path) -> None:
    import torch
    saved = torch.load(path, weights_only=True)["state"]
    gen = getattr(net, "_perm_gen", None)
    if (saved is None) != (gen is None):
        raise ChainError("training-shuffle generator presence differs from the release")
    if gen is not None:
        gen.set_state(saved)


def _publish(store, chain, state, trainer, rhash, built, summaries, games, workdir, log) -> None:
    tag = f"{chain}-i{state['iter']:05d}"
    out = tempfile.mkdtemp(prefix="pub-", dir=workdir)
    try:
        net = trainer.coach.net
        net.save_checkpoint(out, "net.pt")
        _save_perm_gen(net, os.path.join(out, "perm_gen.pt"))
        replay_io.save(os.path.join(out, "replay.npz"), trainer.light_window)
        with gzip.open(os.path.join(out, "games.jsonl.gz"), "wt", encoding="utf-8") as f:
            for g in games:
                f.write(json.dumps(g) + "\n")
        with open(os.path.join(out, "summaries.json"), "w") as f:
            json.dump(summaries, f, indent=2)
        files = {n: os.path.join(out, n) for n in
                 ("net.pt", "perm_gen.pt", "replay.npz", "games.jsonl.gz", "summaries.json")}
        meta = {"chain": chain, "rule": state["rule"], "recipe_hash": rhash, "seed": state["seed"],
                "iter": state["iter"], "job": state["job"], "provenance": built.provenance,
                "previous": state["latest_tag"], "published": _now()}
        manifest = store.publish(tag, files, meta)
        state["latest_tag"] = tag
        state["net_sha256"] = manifest["files"]["net.pt"]["sha256"]
        state["updated"] = _now()
        store.write_state(chain, state)
        mb = sum(r["bytes"] for r in manifest["files"].values()) / 1e6
        log(f"[{chain}] published {tag} ({mb:.1f} MB, net {state['net_sha256'][:12]})")
    finally:
        shutil.rmtree(out, ignore_errors=True)
