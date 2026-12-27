"""Static latent inference choices. Environment and policy settings live outside this spec."""

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class LatentSpec:
    estimator: str
    readout: str
    particles: int
    temperature: float | None = None

    def __post_init__(self):
        if type(self.particles) is not int or self.particles < 1:
            raise ValueError("Expected a positive integer particle count")
        if self.estimator in ("det", "rma_event"):
            allowed = ("point",)
        elif self.estimator in ("gaussian", "gmm", "fm"):
            allowed = ("sample", "mean", "tilt", "set")
        else:
            raise ValueError(f"Unknown posterior {self.estimator!r}")
        if self.readout not in allowed:
            raise ValueError(f"Incompatible posterior/readout: {self.estimator}/{self.readout}")
        if self.readout == "tilt":
            t = self.temperature
            if type(t) not in (int, float) or not math.isfinite(t) or t <= 0:
                raise ValueError("Tilt requires a finite positive temperature")
        elif self.temperature is not None:
            raise ValueError("Temperature requires tilt")

    @classmethod
    def darkpoint(cls, arm, particles):
        if arm.get("estimator") not in ("rma_event", "fm", "gaussian", "gmm") or "readout" not in arm:
            raise ValueError("Expected a DarkPoint estimator and readout")
        if "temperature" in arm and arm["readout"] != "tilt":
            raise ValueError("Temperature requires tilt")
        if particles % 2:
            raise ValueError("DarkPoint uses antithetic pairs")
        if arm["readout"] == "set" and not arm.get("explicit"):
            raise ValueError("Set requires an explicit actor")
        return cls(arm["estimator"], arm["readout"], particles, arm.get("temperature"))
