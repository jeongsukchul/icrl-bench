"""Shared specifications for the paired ICRL studies. No simulator imports."""
from dataclasses import dataclass


@dataclass(frozen=True)
class TrialSpec:
    name: str
    episodes: int
    horizon: int
    budgeted: bool

    def __post_init__(self):
        if self.episodes < 1 or self.horizon < 1:
            raise ValueError("Episode count and horizon must be positive")


XLAND = TrialSpec("XLand-MiniGrid-R1-9x9", episodes=20, horizon=243, budgeted=False)
DARKPOINT = TrialSpec("darkpoint", episodes=20, horizon=75, budgeted=True)
