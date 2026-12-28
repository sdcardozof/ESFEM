"""
Abstract base class for reaction-diffusion systems on evolving surfaces.

All RDS implementations must define reaction terms f(a) that appear in:
    ∂•aₖ + aₖ ∇_Γ·V − dₖ ΔΓ aₖ = fₖ(a)   (Eq. 2.6)

Each RDS provides:
- Reaction terms as UFL expressions (for FEniCSx assembly)
- Steady state computation (for initial condition perturbation)
- Turing instability analysis (for parameter validation)
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Tuple, Dict, Optional
import numpy as np


@dataclass
class RDSParameters:
    """Base parameter container. Subclass for specific kinetics."""
    d1: float = 1.0       # Diffusion coefficient, species 1
    d2: float = 10.0      # Diffusion coefficient, species 2
    gamma: float = 100.0  # Kinetic scaling factor (γ in Eq. 2.7)


class ReactionDiffusionSystem(ABC):
    """Abstract interface for reaction-diffusion kinetics."""

    def __init__(self, params: RDSParameters):
        self.params = params

    @abstractmethod
    def reaction_f(self, a1, a2):
        """
        Reaction term for species 1 (activator).

        Args:
            a1: UFL function or scalar — activator concentration
            a2: UFL function or scalar — inhibitor concentration

        Returns:
            UFL expression for γ·f(a1, a2) (includes γ scaling)
        """
        pass

    @abstractmethod
    def reaction_g(self, a1, a2):
        """
        Reaction term for species 2 (inhibitor).

        Args:
            a1: UFL function or scalar — activator concentration
            a2: UFL function or scalar — inhibitor concentration

        Returns:
            UFL expression for γ·g(a1, a2) (includes γ scaling)
        """
        pass

    @abstractmethod
    def steady_state(self) -> Tuple[float, float]:
        """
        Compute the spatially homogeneous steady state (a1*, a2*).

        Returns:
            Tuple of (a1_star, a2_star)
        """
        pass

    @abstractmethod
    def jacobian_at_steady_state(self) -> np.ndarray:
        """
        Compute the Jacobian matrix of (f, g) at the steady state.

        Returns:
            2x2 numpy array [[f_a1, f_a2], [g_a1, g_a2]]
        """
        pass

    def turing_conditions(self) -> Dict[str, bool]:
        """
        Check necessary conditions for Turing instability (diffusion-driven).

        For the system with diffusion ratio d = d2/d1:
        1. tr(J) < 0  (stable without diffusion)
        2. det(J) > 0  (stable without diffusion)
        3. d·f_a1 + g_a2 > 0  (diffusion destabilizes)
        4. (d·f_a1 + g_a2)² − 4d·det(J) > 0  (real critical wavenumber)

        Returns:
            Dict with condition names and whether they are satisfied
        """
        J = self.jacobian_at_steady_state()
        d = self.params.d2 / self.params.d1
        tr = J[0, 0] + J[1, 1]
        det = J[0, 0] * J[1, 1] - J[0, 1] * J[1, 0]
        cross = d * J[0, 0] + J[1, 1]

        return {
            "trace_negative": tr < 0,
            "det_positive": det > 0,
            "cross_diffusion_positive": cross > 0,
            "discriminant_positive": cross**2 - 4 * d * det > 0,
            "all_satisfied": (tr < 0 and det > 0 and cross > 0
                              and cross**2 - 4 * d * det > 0),
        }

    def critical_gamma(self) -> Optional[float]:
        """
        Estimate the critical γ above which Turing patterns form.

        Uses the dispersion relation on a 1D domain of length L = 2π
        (circumference of unit circle).

        Returns:
            Critical γ value, or None if Turing conditions not satisfiable
        """
        J = self.jacobian_at_steady_state()
        d = self.params.d2 / self.params.d1

        tr = J[0, 0] + J[1, 1]
        det_J = J[0, 0] * J[1, 1] - J[0, 1] * J[1, 0]

        if det_J <= 0 or tr >= 0:
            return None

        # Critical wavenumber squared
        cross = d * J[0, 0] + J[1, 1]
        disc = cross**2 - 4 * d * det_J

        if disc < 0:
            return None

        # γ_c from the condition that the cross term exceeds threshold
        # This is a simplified estimate; exact value depends on domain geometry
        k2_c = np.sqrt(det_J / d)
        gamma_c = k2_c * (d + 1) / cross if cross > 0 else None

        return gamma_c

    def perturbed_initial_condition(
        self, amplitude: float = 0.1, seed: int = 42
    ) -> Tuple[callable, callable]:
        """
        Generate initial conditions as small random perturbations
        around the steady state (as in thesis §4.2).

        Args:
            amplitude: Maximum perturbation magnitude
            seed: Random seed for reproducibility

        Returns:
            Tuple of callables (a1_init, a2_init) that take (x) coordinates
        """
        a1s, a2s = self.steady_state()
        rng = np.random.default_rng(seed)

        def a1_init(x):
            n = x.shape[1]
            return np.full(n, a1s) + rng.uniform(-amplitude, amplitude, n)

        def a2_init(x):
            n = x.shape[1]
            return np.full(n, a2s) + rng.uniform(-amplitude, amplitude, n)

        return a1_init, a2_init
