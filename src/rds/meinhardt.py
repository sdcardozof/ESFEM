"""
Meinhardt reaction-diffusion system for cell polarisation and chemotactic migration.

Based on: Hernández-Aristizábal 2021 (thesis), Section 3, Equations 3.8–3.10.

Three-variable model on evolving curve Γ(t):
  a1 — autocatalytic activator      (surface PDE, slow diffusion d1)
  a2 — global inhibitor             (space-independent ODE, mean-field)
  a3 — local inhibitor              (surface PDE, fast diffusion d3)

Surface PDEs (Eq. 3.8):
  ∂•a1 + a1 ∇_Γ·v − d1 Δ_Γ a1 = γ [ se·(a1²/a2 + k1) / ((s3+a3)(1+s1·a1²)) − r1·a1 ]
  ∂•a3 + a3 ∇_Γ·v − d3 Δ_Γ a3 = γ [ k2·a1 − r3·a3 ]

Global inhibitor ODE (Eq. 3.9):
  da2/dt = γ·r2·(â1 − a2)
  where â1 = (1/|Γ|) ∫_Γ a1 ds   (mean of a1 over membrane)

Forward-Euler update (Eq. 3.24):
  a2^{m+1} = (a2^m + γ·τ·r2·â1^m) / (1 + γ·τ·r2)

Signalling parameter (Eq. 3.10):
  se = r1 · (1 + ηs·|Γ(t)|/Hx²(x)) · (1 + ηn·RND)
  For spontaneous migration: ηs = 0, ηn = 0  →  se = r1
"""

from dataclasses import dataclass, field
from typing import Optional, Tuple
import numpy as np


@dataclass
class MeinhardtParameters:
    """
    Parameters for the Meinhardt 3-variable RDS (Table 3.2 from thesis).

    Fixed parameters apply to all experiments; d1, d3, k2, s1 vary per experiment.
    """
    # Kinetic scaling
    gamma: float = 2500.0   # Reaction strength γ

    # Fixed kinetic parameters (Table 3.2)
    k1:   float = 0.1       # Basal activator production
    s3:   float = 0.2       # Michaelis-Menten constant (local inhibitor saturation)
    r1:   float = 0.02      # Activator consumption / basal se level
    r2:   float = 0.03      # Global inhibitor production/consumption rate
    r3:   float = 0.013     # Local inhibitor consumption rate

    # Signalling (Eq. 3.10); set both to 0 for spontaneous migration
    eta_s: float = 0.02     # Chemotactic signal strength ηs
    eta_n: float = 0.01     # Noise strength ηn

    # Variable parameters (depend on experiment; defaults from Exp. 8)
    d1:   float = 10.0      # Activator diffusion
    d3:   float = 20.0      # Local inhibitor diffusion
    k2:   float = 0.0025    # Local inhibitor production rate
    s1:   float = 0.005     # Activator saturation constant

    # Initial conditions
    a1_0: float = 1.0
    a2_0: float = 1.0
    a3_0: float = 1.0


# ---------------------------------------------------------------------------
# Preset experiment configurations
# ---------------------------------------------------------------------------

def experiment_8() -> MeinhardtParameters:
    """
    Experiment 8 — chemotactic migration (Table 3.2, variable part).
    Uses ηs=0.02, ηn=0.01 to bias the signal toward a source.
    """
    return MeinhardtParameters(
        d1=10.0, d3=20.0, k2=0.0025, s1=0.005,
        eta_s=0.02, eta_n=0.01,
    )


def experiment_17() -> MeinhardtParameters:
    """
    Experiment 17 — spontaneous migration (Table 3.2, variable part).
    Signal parameters zeroed out: se = r1 everywhere.
    """
    return MeinhardtParameters(
        d1=1.0, d3=2.0, k2=0.005, s1=0.005,
        eta_s=0.0, eta_n=0.0,
    )


# ---------------------------------------------------------------------------
# Core RDS class
# ---------------------------------------------------------------------------

class MeinhardtRDS:
    """
    Meinhardt 3-variable reaction-diffusion system (Hernández-Aristizábal 2021, §3).

    Usage in the time-stepping loop:
    1. Compute se at each surface node via compute_se().
    2. Assemble and solve the ESFEM weak form for a1 and a3 using
       reaction_a1() and reaction_a3() as the right-hand-side source terms.
    3. Update the scalar a2 via update_a2() using the mean of the new a1.
    """

    def __init__(self, params: MeinhardtParameters):
        self.p = params

    # ------------------------------------------------------------------
    # Signalling parameter se (Eq. 3.10)
    # ------------------------------------------------------------------

    def compute_se(
        self,
        membrane_length: float,
        Hx: np.ndarray,
        rng: Optional[np.random.Generator] = None,
    ) -> np.ndarray:
        """
        Compute the spatially-varying signal parameter se at each surface node.

        se(x) = r1 · (1 + ηs·|Γ(t)|/Hx(x)²) · (1 + ηn·RND)

        For spontaneous migration (ηs=ηn=0): se = r1 everywhere.

        Args:
            membrane_length: Current arc length |Γ(t)|.
            Hx: Array of distances from each surface node to the signal source.
                Shape (N,). Must be strictly positive to avoid division by zero.
            rng: NumPy random Generator for reproducible noise. If None a
                 fresh default_rng() is used. Ignored when eta_n == 0.

        Returns:
            Array of shape (N,) with se values at each node.
        """
        p = self.p
        Hx = np.asarray(Hx, dtype=float)

        chemotactic = 1.0 + p.eta_s * membrane_length / (Hx**2 + 1e-14)

        if p.eta_n != 0.0:
            if rng is None:
                rng = np.random.default_rng()
            noise = 1.0 + p.eta_n * rng.uniform(-1.0, 1.0, size=Hx.shape)
        else:
            noise = 1.0

        return p.r1 * chemotactic * noise

    # ------------------------------------------------------------------
    # Reaction terms (right-hand sides of the surface PDEs)
    # ------------------------------------------------------------------

    def reaction_a1(self, a1, a2: float, a3, se):
        """
        Reaction term for the activator a1 (Eq. 3.9, first equation).

        f1 = γ · [ se·(a1²/a2 + k1) / ((s3 + a3)·(1 + s1·a1²)) − r1·a1 ]

        Args:
            a1:  UFL Function or scalar — activator at current time.
            a2:  Python float — global (space-independent) inhibitor.
            a3:  UFL Function or scalar — local inhibitor at current time.
            se:  UFL Function or scalar — signalling parameter (from compute_se
                 interpolated onto the mesh, or a UFL constant for se=r1).

        Returns:
            UFL expression (or scalar) for γ·f1.

        Note:
            a2 enters as a scalar float because it is space-independent.
            A small regularisation (1e-14) guards against a2 → 0.
        """
        p = self.p
        a2_reg = float(a2) + 1e-14
        return p.gamma * (
            se * (a1**2 / a2_reg + p.k1) / ((p.s3 + a3) * (1.0 + p.s1 * a1**2))
            - p.r1 * a1
        )

    def reaction_a3(self, a1, a3):
        """
        Reaction term for the local inhibitor a3 (Eq. 3.9, third equation).

        f3 = γ · (k2·a1 − r3·a3)

        Args:
            a1: UFL Function or scalar — activator.
            a3: UFL Function or scalar — local inhibitor.

        Returns:
            UFL expression (or scalar) for γ·f3.
        """
        p = self.p
        return p.gamma * (p.k2 * a1 - p.r3 * a3)

    # ------------------------------------------------------------------
    # Global inhibitor ODE (scalar, space-independent)
    # ------------------------------------------------------------------

    def update_a2(self, a2_old: float, a1_mean: float, tau: float) -> float:
        """
        Forward-Euler step for the global inhibitor ODE (Eq. 3.24).

        Continuous ODE:
            da2/dt = γ·r2·(â1 − a2)

        Backward-Euler in a2, explicit in â1 gives the exact update:
            a2^{m+1} = (a2^m + γ·τ·r2·â1^m) / (1 + γ·τ·r2)

        Args:
            a2_old:  Current value of the global inhibitor a2^m.
            a1_mean: Mean of a1 over Γ at the current step: â1^m.
            tau:     Time-step size τ.

        Returns:
            Updated scalar a2^{m+1}.
        """
        p = self.p
        coeff = p.gamma * tau * p.r2
        return (a2_old + coeff * a1_mean) / (1.0 + coeff)

    # ------------------------------------------------------------------
    # Initial conditions
    # ------------------------------------------------------------------

    def initial_conditions(
        self, n_nodes: int, amplitude: float = 0.05, seed: int = 42
    ) -> Tuple[np.ndarray, float, np.ndarray]:
        """
        Perturbed homogeneous initial conditions around (a1_0, a2_0, a3_0).

        Args:
            n_nodes:   Number of surface nodes N.
            amplitude: Max random perturbation relative to the IC value.
            seed:      Random seed for reproducibility.

        Returns:
            (a1_init, a2_init, a3_init) where a1_init and a3_init are arrays
            of shape (N,) and a2_init is a scalar float.
        """
        p = self.p
        rng = np.random.default_rng(seed)

        a1 = p.a1_0 * (1.0 + rng.uniform(-amplitude, amplitude, n_nodes))
        a2 = float(p.a2_0)
        a3 = p.a3_0 * (1.0 + rng.uniform(-amplitude, amplitude, n_nodes))

        return a1, a2, a3
