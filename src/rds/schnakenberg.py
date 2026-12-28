"""
Schnakenberg reaction-diffusion kinetics (Ref [57], Eq. 2.8–2.9).

    f(a1, a2) = a1² a2 − a1 + k1
    g(a1, a2) = −a1² a2 + k2

Steady state: a1* = k1 + k2,  a2* = k2 / (k1 + k2)²

This is the RDS used throughout the master's thesis. It generates
Turing patterns but does NOT inherently produce stable cell polarization
(single dominant peak). Multiple peaks and oscillatory dynamics are typical
(see thesis §4.2–4.3).
"""

from dataclasses import dataclass
from typing import Tuple
import numpy as np
from .base import ReactionDiffusionSystem, RDSParameters


@dataclass
class SchnakenbergParameters(RDSParameters):
    """Parameters for Schnakenberg kinetics (Table 2.2)."""
    k1: float = 0.1   # Feed rate for activator
    k2: float = 0.9   # Feed rate for inhibitor


class SchnakenbergRDS(ReactionDiffusionSystem):
    """Schnakenberg activator-inhibitor kinetics."""

    def __init__(self, params: SchnakenbergParameters):
        super().__init__(params)
        self.k1 = params.k1
        self.k2 = params.k2

    def reaction_f(self, a1, a2):
        """γ(a1² a2 − a1 + k1) — Eq. 2.8, first equation."""
        return self.params.gamma * (a1**2 * a2 - a1 + self.k1)

    def reaction_g(self, a1, a2):
        """γ(−a1² a2 + k2) — Eq. 2.8, second equation."""
        return self.params.gamma * (-a1**2 * a2 + self.k2)

    def steady_state(self) -> Tuple[float, float]:
        """
        Homogeneous steady state:
            a1* = k1 + k2
            a2* = k2 / (k1 + k2)²
        """
        a1s = self.k1 + self.k2
        a2s = self.k2 / a1s**2
        return (a1s, a2s)

    def jacobian_at_steady_state(self) -> np.ndarray:
        """
        J = γ [[2 a1* a2* − 1,  a1*²],
               [−2 a1* a2*,    −a1*²]]

        At steady state with a1* = k1+k2, a2* = k2/(k1+k2)²:
            f_a1 = 2(k1+k2)·k2/(k1+k2)² − 1 = 2k2/(k1+k2) − 1
                 = (k2 − k1) / (k1 + k2)
            f_a2 = (k1+k2)²
            g_a1 = −2k2/(k1+k2)
            g_a2 = −(k1+k2)²
        """
        a1s, a2s = self.steady_state()
        gamma = self.params.gamma

        J = np.array([
            [gamma * (2 * a1s * a2s - 1), gamma * a1s**2],
            [gamma * (-2 * a1s * a2s),    gamma * (-a1s**2)]
        ])
        return J
