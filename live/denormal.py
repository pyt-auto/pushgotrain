"""Keep subnormal floats out of a chain's training: flush to zero, clean at resume, log the CPU.

Why (root cause of the 18 wrap7 jobs that hit the 350-minute timeout, verified
2026-12-17, issue #11): channels whose batch-norm scale collapsed get no data
gradient, so Adam's coupled L2 decay shrinks their weights and Adam moments
toward zero until they are subnormal (below ~1.2e-38), where rounding keeps them
stuck. By iteration ~50, 7.7% of the wrap7 weights were subnormal. Intel runners
(about a fifth of GitHub's pool) run oneDNN's conv kernels ~40x slower on such
values, which made one training step 17x slower there; AMD runners do not care.

Three parts:

  * flush_denormals: turns on the CPU's flush-to-zero mode in the calling thread
    for the length of a job, so no subnormal result is ever produced. It is a
    per-thread CPU setting, so it covers the main thread only: the chain trains
    and gates there with --threads 1. Self-play workers are separate processes
    and do not get it; they load weights this module keeps clean.
  * zero_subnormals: sets the subnormal values of the net's weights, buffers and
    optimizer state to zero, for a net loaded from a release (or a donor) saved
    before flush-to-zero was on. Self-play loads the net from that state before
    any training step, so it must be clean before the first iteration.
  * cpu_model: the runner's CPU, logged at job start and recorded per iteration,
    so a slow job can be traced to its hardware.

Effect on what is trained: a subnormal value is below 1.2e-38, and checked on
the real wrap7 iteration-91 state, flushing it changed no loss over 60 training
steps, bit for bit (the weights moved by at most 3e-30). It is not a recipe
change. A chain that never makes subnormals (every short test chain) is
untouched.
"""
from __future__ import annotations

import os
import platform
from contextlib import contextmanager


@contextmanager
def flush_denormals():
    """Flush subnormals to zero in this thread inside the block; yields whether the CPU supports it.

    On exit flush-to-zero is turned off again (torch's default), so a test or a
    second job in the same process starts from the normal state.
    """
    import torch
    supported = torch.set_flush_denormal(True)
    try:
        yield supported
    finally:
        torch.set_flush_denormal(False)


def _float_tensors(wrapper):
    yield from wrapper.net.parameters()
    yield from wrapper.net.buffers()
    for per_param in wrapper.opt.state.values():
        for value in per_param.values():
            if hasattr(value, "is_floating_point"):
                yield value


def subnormal_mask(t):
    """The subnormal entries of float tensor `t`, read from the bit pattern.

    Not `(t != 0) & (t.abs() < tiny)`: with flush-to-zero on, the CPU also reads
    subnormal INPUTS as zero (denormals-are-zero), so a float comparison inside
    a job never sees them. Returns None for a dtype it does not know.
    """
    import torch
    itype = {torch.float32: torch.int32, torch.float64: torch.int64,
             torch.float16: torch.int16, torch.bfloat16: torch.int16}.get(t.dtype)
    if itype is None:
        return None
    magnitude = t.detach().view(itype) & torch.iinfo(itype).max       # clear the sign bit
    smallest_normal = torch.tensor(torch.finfo(t.dtype).tiny, dtype=t.dtype).view(itype).item()
    return (magnitude > 0) & (magnitude < smallest_normal)


def zero_subnormals(wrapper) -> int:
    """Zero every subnormal value of `wrapper`'s net (weights and buffers) and its
    optimizer state, in place; returns how many were zeroed. Works with
    flush-to-zero on or off."""
    import torch
    count = 0
    with torch.no_grad():
        for t in _float_tensors(wrapper):
            if not t.is_floating_point() or t.numel() == 0:
                continue
            sub = subnormal_mask(t)
            n = 0 if sub is None else int(sub.sum())
            if n:
                t.masked_fill_(sub, 0)
                count += n
    return count


def cpu_model() -> str:
    """The CPU's model name, e.g. 'AMD EPYC 7763 64-Core Processor'."""
    try:
        with open("/proc/cpuinfo", encoding="utf-8", errors="replace") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine() or "unknown"


def cpu_line(ftz: bool) -> str:
    """One log line: CPU model, logical CPUs, torch threads, flush-to-zero state."""
    import torch
    return (f"cpu {cpu_model()}; {os.cpu_count()} logical CPUs; torch threads "
            f"{torch.get_num_threads()}; flush-to-zero "
            f"{'on (main thread)' if ftz else 'NOT SUPPORTED on this CPU'}")
