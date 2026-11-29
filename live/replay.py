"""Save and load the replay window losslessly, without pickle.

A plain run_az.py resume starts the replay window empty; a chain job restores
the exact window the previous job trained on, so resuming changes nothing.

The window is a list of buckets (one per iteration, oldest first), each a list
of light examples `(board_bytes, to_play, komi, pi, z, own, score)` as the
self-play workers return them. It is stored as one compressed .npz of plain
arrays (np.load with allow_pickle=False), so a downloaded file can never run
code. Every value round-trips bit-for-bit: pi, komi, z and score as float64,
ownership as int8 (its values are exactly -1/0/+1) restored to Python floats.
"""
from __future__ import annotations

import dataclasses

import numpy as np

FORMAT = 1


def save(path, buckets) -> None:
    arrays = {"format": np.array([FORMAT]), "n_buckets": np.array([len(buckets)])}
    for i, bucket in enumerate(buckets):
        n = len(bucket)
        arrays[f"b{i}_board"] = np.array([np.frombuffer(e[0], dtype=np.uint8) for e in bucket],
                                         dtype=np.uint8).reshape(n, -1)
        arrays[f"b{i}_to_play"] = np.array([e[1] for e in bucket], dtype=np.int8)
        arrays[f"b{i}_komi"] = np.array([e[2] for e in bucket], dtype=np.float64)
        arrays[f"b{i}_pi"] = np.array([e[3] for e in bucket], dtype=np.float64).reshape(n, -1)
        arrays[f"b{i}_z"] = np.array([e[4] for e in bucket], dtype=np.float64)
        own = np.array([e[5] for e in bucket], dtype=np.float64).reshape(n, -1)
        if not np.all(np.isin(own, (-1.0, 0.0, 1.0))):
            raise ValueError(f"bucket {i}: ownership values outside -1/0/+1")
        arrays[f"b{i}_own"] = own.astype(np.int8)
        arrays[f"b{i}_score"] = np.array([e[6] for e in bucket], dtype=np.float64)
    with open(path, "wb") as f:
        np.savez_compressed(f, **arrays)


def load(path) -> list[list[tuple]]:
    with np.load(path, allow_pickle=False) as z:
        if int(z["format"][0]) != FORMAT:
            raise ValueError(f"replay format {int(z['format'][0])} != {FORMAT}")
        buckets = []
        for i in range(int(z["n_buckets"][0])):
            board, tp, komi = z[f"b{i}_board"], z[f"b{i}_to_play"], z[f"b{i}_komi"]
            pi, zz, own, score = z[f"b{i}_pi"], z[f"b{i}_z"], z[f"b{i}_own"], z[f"b{i}_score"]
            buckets.append([
                (board[j].tobytes(), int(tp[j]), float(komi[j]), pi[j].tolist(), float(zz[j]),
                 own[j].astype(np.float64).tolist(), float(score[j]))
                for j in range(len(tp))])
        return buckets


def to_training(bucket, base_rules, komi_conditioned: bool):
    """Light examples -> the (Position, pi, z, own, score) tuples NNetWrapper.train
    takes; the same rebuild as pushgo/az/parallel.py `_aggregate`."""
    from pushgo.engine import Position
    out = []
    for board, to_play, komi, pi, z, own, score in bucket:
        rules = dataclasses.replace(base_rules, komi=komi) if komi_conditioned else base_rules
        out.append((Position.from_minimal(rules, board, to_play), pi, z, own, score))
    return out
