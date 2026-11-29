"""Small two-headed ResNet for push-Go AlphaZero (milestone M2).

Policy + value residual network over side-to-move-relative planes. This module
imports torch; it is deliberately kept OUT of `pushgo.az.game` and the engine so
the adapter and the rules core stay zero-dependency and importable without
torch. Only `model.py`, `wrapper.py` and `tests/test_az_model.py` need it.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class _ResidualBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x):
        y = F.relu(self.bn1(self.conv1(x)))
        y = self.bn2(self.conv2(y))
        return F.relu(x + y)


class PushGoNNet(nn.Module):
    """planes → conv stem → residual tower → (policy, value, ownership, score).

    Args:
        board_size: n (the board is n×n).
        action_size: A = n*n*5 + 1.
        in_planes: input planes (4: my / opp / empty / ones-bias).
        channels: conv width of the tower.
        blocks: number of residual blocks.

    forward(x: (B, in_planes, n, n)) → (log_pi (B,A), value (B,), ownership
    (B, n*n) in [-1,1], score (B,)), all from the side-to-move's view.
    The policy head returns LOG-softmax probabilities over all A actions
    (masking of illegal moves is the caller's / MCTS's job); the value head is
    a tanh scalar in [-1, 1]; the ownership head is per-point area in [-1, 1];
    the score head predicts the final margin (normalized units, P2-7).

    `score_dist=True` (P5-5d K4, FRESH nets only) appends a 5th output: a
    LOG-softmax belief over the 2n²+1 exact-integer PRE-komi area margins
    [-n², +n²], mover-relative — the komi-FREE margin distribution that even a
    wipeout game supervises (komi re-enters as a threshold via the input
    plane). Default False keeps the forward arity AND the state_dict keys
    byte-identical, so every existing checkpoint still loads strictly.
    """

    def __init__(self, board_size: int, action_size: int, in_planes: int = 4,
                 channels: int = 64, blocks: int = 5, score_dist: bool = False):
        super().__init__()
        n = board_size
        self.board_size = n
        self.action_size = action_size
        self.in_planes = in_planes

        self.stem = nn.Sequential(
            nn.Conv2d(in_planes, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )
        self.tower = nn.Sequential(*[_ResidualBlock(channels) for _ in range(blocks)])

        # policy head: 1×1 conv to 2 planes → flatten → linear to A logits
        self.policy_head = nn.Sequential(
            nn.Conv2d(channels, 2, 1, bias=False),
            nn.BatchNorm2d(2),
            nn.ReLU(inplace=True),
        )
        self.policy_fc = nn.Linear(2 * n * n, action_size)

        # value head: 1×1 conv to 1 plane → flatten → MLP → tanh scalar
        self.value_head = nn.Sequential(
            nn.Conv2d(channels, 1, 1, bias=False),
            nn.BatchNorm2d(1),
            nn.ReLU(inplace=True),
        )
        self.value_fc1 = nn.Linear(n * n, channels)
        self.value_fc2 = nn.Linear(channels, 1)

        # ownership head (P2-7): 1×1 conv → 1 plane → tanh, per-point area in [-1,1]
        # from the side-to-move's view (+1 my area, -1 opp's, ~0 dame).
        self.ownership_head = nn.Sequential(
            nn.Conv2d(channels, 1, 1, bias=False),
            nn.BatchNorm2d(1),
        )
        # score head (P2-7): 1×1 conv → 1 plane → MLP → a scalar predicting the
        # side-to-move's final margin (in normalized units; the MCTS utility uses it).
        self.score_head = nn.Sequential(
            nn.Conv2d(channels, 1, 1, bias=False),
            nn.BatchNorm2d(1),
            nn.ReLU(inplace=True),
        )
        self.score_fc1 = nn.Linear(n * n, channels)
        self.score_fc2 = nn.Linear(channels, 1)

        # score-DISTRIBUTION head (P5-5d K4): 1×1 conv → 1 plane → MLP →
        # log-softmax over the 2n²+1 integer pre-komi area margins. Gated on
        # `score_dist` so a default net registers NO new modules — its
        # state_dict is byte-identical to pre-K4 and old checkpoints load.
        self.score_dist = score_dist
        if score_dist:
            self.score_dist_head = nn.Sequential(
                nn.Conv2d(channels, 1, 1, bias=False),
                nn.BatchNorm2d(1),
                nn.ReLU(inplace=True),
            )
            self.score_dist_fc1 = nn.Linear(n * n, channels)
            self.score_dist_fc2 = nn.Linear(channels, 2 * n * n + 1)

    def forward(self, x):
        x = self.stem(x)
        x = self.tower(x)

        p = self.policy_head(x).flatten(1)
        log_pi = F.log_softmax(self.policy_fc(p), dim=1)

        v = self.value_head(x).flatten(1)
        v = F.relu(self.value_fc1(v))
        v = torch.tanh(self.value_fc2(v)).squeeze(-1)

        own = torch.tanh(self.ownership_head(x).flatten(1))       # (B, n*n) in [-1, 1]

        s = self.score_head(x).flatten(1)
        s = F.relu(self.score_fc1(s))
        score = self.score_fc2(s).squeeze(-1)                     # (B,) margin (norm units)
        if not self.score_dist:
            return log_pi, v, own, score                          # pre-K4 arity, exact

        d = self.score_dist_head(x).flatten(1)
        d = F.relu(self.score_dist_fc1(d))
        dist = F.log_softmax(self.score_dist_fc2(d), dim=1)       # (B, 2n²+1) log-probs
        return log_pi, v, own, score, dist
