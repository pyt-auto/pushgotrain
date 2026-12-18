"""Always-on training chain for GitHub Actions.

A *chain* trains one rule's product net as a sequence of short jobs. Each job
resumes from the chain's last published state, runs whole iterations of the
sanctioned recipe until a time guard, and publishes a new state. The next job
resumes from it, so a chain survives any job being killed.

Modules (small and single-purpose):

    recipe.py           the sanctioned recipe per rule
    build.py            builds game/net/Coach exactly as run_az.py would
    validate.py         checks each game against the engine before it is trained on
    replay.py           saves/loads the replay window losslessly (npz, no pickle)
    state.py            the chain's store: releases with SHA-256 manifests + state
    iteration.py        one training iteration (self-play, validate, train, gate)
    chain.py            one chain job: resume, iterate under the guard, publish
    run_chain_local.py  CLI: run chain jobs on this machine against a local store
    gh_store.py         the same store on GitHub (Releases + committed state)
    run_chain_gh.py     CLI: one chain job on GitHub Actions (chain.yml)
    chains.py           which chains run, and their pace (job cap, gap between jobs)
    health.py           per-iteration health bands; outside them the chain halts
    watchdog.py         starts due jobs, recovers lost ones, raises alarms (watchdog.yml)
    poolwatch.py        fails a job whose self-play stalls
    phasewatch.py       heartbeat + hang guard for the steps after self-play
    denormal.py         flush-to-zero, subnormal cleaning at resume, CPU record

It trains product (play) nets only: runs spread across machines are not
bit-for-bit reproducible, so nothing here produces research results. Nothing
here edits pushgo/ or run_az.py; it imports them as a library.
"""
