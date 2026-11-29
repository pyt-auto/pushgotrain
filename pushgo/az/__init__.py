"""AlphaZero pieces for push-Go.

`game.py` is pure engine glue (no torch) implementing the alpha-zero-general
`Game` interface against the tested zero-dependency engine. The neural net and
training harness (torch) live alongside it in later milestones and are imported
lazily, so importing `pushgo.az.game` never pulls in torch.
"""
