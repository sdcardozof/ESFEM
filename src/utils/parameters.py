"""
Parameter dataclasses for the cell motility model.

All parameter sets from the thesis are defined here for reproducibility.
"""

from dataclasses import dataclass, field
from typing import Tuple


@dataclass
class MechanicalParameters:
    """
    Mechanical parameters for the membrane evolution law (Eq. 2.10).
    """
    kp: Tuple[float, float] = (0.15, 0.0)  # Protrusion coefficient vector
    ks: float = 2e-3                         # Surface tension coefficient
    kb: float = 5e-4                         # Bending rigidity coefficient
    omega: float = 1.0                       # Viscous drag (set to 1 by non-dim)


@dataclass
class AreaConstraintParameters:
    """
    Parameters for the area conservation ODE (Eq. 2.13).

    dλ/dt = β₁λ(A − A_T + dA/dt) / (A_T(λ + β₁)) − β₂λ
    """
    lambda_0: float = 0.15    # Initial Lagrange multiplier
    beta_1: float = 1.0       # Feedback control strength
    beta_2: float = 0.001     # Decay factor
    A_target: float = None    # Target area (defaults to initial area A₀)


@dataclass
class SimulationParameters:
    """
    Numerical / time-stepping parameters.
    """
    tau: float = 0.001         # Time step
    T_f: float = 100.0         # Final time
    n_elements: int = 3430     # Number of mesh elements
    element_degree: int = 1    # Finite element polynomial degree
    radius: float = 1.0        # Initial circle radius
    center: Tuple[float, float] = (0.0, 0.0)  # Initial circle center
    seed: int = 42             # Random seed for initial perturbation
    perturbation_amplitude: float = 0.1  # IC perturbation magnitude
    save_interval: int = 100   # Save every N steps
    # Stopping criteria
    A_max: float = 50.0        # Stop if area exceeds this
    A_min: float = 1e-4        # Stop if area falls below this


@dataclass
class ExperimentConfig:
    """
    Complete experiment configuration.
    """
    name: str = "default"
    rds_type: str = "schnakenberg"  # "schnakenberg" or "meinhardt_2s" or "meinhardt_3s"
    mechanical: MechanicalParameters = field(default_factory=MechanicalParameters)
    area: AreaConstraintParameters = field(default_factory=AreaConstraintParameters)
    simulation: SimulationParameters = field(default_factory=SimulationParameters)
    # RDS-specific params stored as dict (passed to the RDS constructor)
    rds_params: dict = field(default_factory=lambda: {
        "d1": 1.0, "d2": 10.0, "gamma": 100.0, "k1": 0.1, "k2": 0.9
    })


# =========================================================================
# Pre-defined configurations from thesis
# =========================================================================

def thesis_table_4_1() -> ExperimentConfig:
    """Table 4.1: Baseline parameters for coupled model simulations."""
    return ExperimentConfig(
        name="thesis_table_4_1",
        rds_type="schnakenberg",
        mechanical=MechanicalParameters(kp=(0.15, 0.0), ks=2e-3, kb=5e-4),
        area=AreaConstraintParameters(lambda_0=0.15, beta_1=1.0, beta_2=0.001),
        simulation=SimulationParameters(tau=0.001, T_f=100.0, n_elements=3430),
        rds_params={"d1": 1.0, "d2": 10.0, "gamma": 100.0, "k1": 0.1, "k2": 0.9},
    )


def thesis_table_4_4_exp3() -> ExperimentConfig:
    """Table 4.4, Experiment 3: Single peak, directional motion (crashes at t≈19)."""
    return ExperimentConfig(
        name="thesis_table_4_4_exp3",
        rds_type="schnakenberg",
        mechanical=MechanicalParameters(kp=(0.15, 0.0), ks=1e-3, kb=1e-2),
        area=AreaConstraintParameters(lambda_0=0.15, beta_1=1.0, beta_2=0.001),
        simulation=SimulationParameters(tau=0.001, T_f=50.0, n_elements=3430),
        rds_params={"d1": 0.5, "d2": 50.0, "gamma": 10.0, "k1": 0.1, "k2": 0.9},
    )


def meinhardt_baseline() -> ExperimentConfig:
    """
    Recommended starting configuration for Meinhardt 2-species.
    Based on Elliott et al. 2012 parameter regime.
    """
    return ExperimentConfig(
        name="meinhardt_baseline",
        rds_type="meinhardt_2s",
        mechanical=MechanicalParameters(kp=(0.15, 0.0), ks=1e-3, kb=1e-2),
        area=AreaConstraintParameters(lambda_0=0.15, beta_1=1.0, beta_2=0.001),
        simulation=SimulationParameters(tau=0.001, T_f=50.0, n_elements=3430),
        rds_params={"d1": 0.01, "d2": 1.0, "gamma": 50.0, "sigma_a": 0.01},
    )
