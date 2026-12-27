"""Dimensionless parameters for the 2D NEPCM--water cavity model.

Symbols follow Ghalambaz et al. (2019), especially Eqs. (13), (21), and
(24)--(25). The model is dimensionless, so no dimensional material properties
are introduced here.
"""

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class ModelParameters:
    """Validated dimensionless inputs for the paper's NEPCM suspension model.

    ``theta_f`` and ``delta`` are the paper's :math:`\\theta_f` and
    :math:`\\delta`; ``lambda_`` is its sensible heat-capacity ratio
    :math:`\\lambda`.

    The paper reports dilute-suspension calculations up to a particle volume
    fraction of 5%. Its text also describes the range as ``0 < phi < 0.05``;
    0.05 is admitted here because the paper explicitly reports 5% cases.
    ``particle_expansion_ratio=0`` encodes the paper's simplification
    ``phi beta_p / beta_f = 0`` in Eq. (19b).
    """

    pr: float = 6.2
    ra: float = 1.0e5
    phi: float = 0.03
    ste: float = 0.313
    theta_f: float = 0.3
    delta: float = 0.05
    density_ratio: float = 0.9
    lambda_: float = 0.4
    nc: float = 3.0
    nv: float = 3.0
    particle_expansion_ratio: float = 0.0

    def __post_init__(self) -> None:
        positive = {
            "pr": self.pr,
            "ra": self.ra,
            "ste": self.ste,
            "density_ratio": self.density_ratio,
            "lambda_": self.lambda_,
        }
        for name, value in positive.items():
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive; got {value!r}")

        if not math.isfinite(self.phi) or not 0.0 < self.phi <= 0.05:
            raise ValueError("phi must satisfy 0 < phi <= 0.05 for this dilute model")
        if not math.isfinite(self.theta_f) or not 0.0 < self.theta_f < 1.0:
            raise ValueError("theta_f must lie strictly between the cold and hot values (0, 1)")
        if not math.isfinite(self.delta) or self.delta <= 0.0:
            raise ValueError("delta must be finite and positive")
        if self.theta_f - self.delta / 2.0 < 0.0 or self.theta_f + self.delta / 2.0 > 1.0:
            raise ValueError("the phase-change interval must lie within 0 <= theta <= 1")

        for name, value in {"nc": self.nc, "nv": self.nv}.items():
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive; got {value!r}")
        if (
            not math.isfinite(self.particle_expansion_ratio)
            or self.particle_expansion_ratio < 0.0
        ):
            raise ValueError(
                "particle_expansion_ratio must be finite and non-negative; "
                f"got {self.particle_expansion_ratio!r}"
            )


DEFAULT_PARAMETERS = ModelParameters()

