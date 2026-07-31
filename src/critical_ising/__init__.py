"""Critical Ising Stage 0 Monte Carlo reference package."""

from .wolff import BETA_CRITICAL, simulate_wolff_chain

__all__ = ["BETA_CRITICAL", "simulate_wolff_chain"]
__version__ = "0.1.0"

