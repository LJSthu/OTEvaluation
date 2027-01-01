"""Public API for the corrected NumPy solver."""

from .stability import Result, solve, solve_candidates

__all__ = ["Result", "solve", "solve_candidates"]
