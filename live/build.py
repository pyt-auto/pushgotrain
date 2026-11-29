"""Build the game, net and Coach EXACTLY as run_az.py would, without copying it.

run_az.main() turns argv into a Coach through ~100 lines of validation and
wiring (settle defaults, score scale, komi conditioning, Dirichlet alpha,
retention guards). Re-typing that here would let the chain drift from the
sanctioned recipe. Instead, `capture` runs run_az.main() with run_az.Coach
swapped for a recorder that stores the constructor arguments and stops the run
before any training. Every check and default run_az applies is applied here,
from the same code.

Side effects of run_az.main() before the Coach is built: it seeds torch/numpy
(set_determinism), prints one provenance line, and, with --init-from, loads the
donor weights. No bundle is written (the chain never passes --bundle).
"""
from __future__ import annotations

import contextlib
import io
import sys
from dataclasses import dataclass


class _Captured(Exception):
    pass


@dataclass
class Built:
    game: object
    net: object
    make_net: object
    kwargs: dict          # every keyword run_az passed to Coach
    provenance: str       # the provenance line run_az printed

    def coach(self):
        from pushgo.az.coach import Coach
        return Coach(self.game, self.net, self.make_net, **self.kwargs)


def capture(argv: list[str]) -> Built:
    import run_az

    seen = {}

    class Recorder:
        def __init__(self, game, net, make_net, **kwargs):
            seen.update(game=game, net=net, make_net=make_net, kwargs=kwargs)
            raise _Captured

    real_coach, real_argv, real_hook = run_az.Coach, sys.argv, sys.excepthook
    out = io.StringIO()
    run_az.Coach = Recorder
    sys.argv = ["run_az.py", *argv]
    try:
        with contextlib.redirect_stdout(out):
            run_az.main()
    except _Captured:
        pass
    finally:
        run_az.Coach, sys.argv, sys.excepthook = real_coach, real_argv, real_hook
    if not seen:
        raise RuntimeError("run_az.main() returned without building a Coach:\n" + out.getvalue())
    prov = next((ln for ln in out.getvalue().splitlines() if ln.strip()), "")
    return Built(seen["game"], seen["net"], seen["make_net"], seen["kwargs"], prov)
