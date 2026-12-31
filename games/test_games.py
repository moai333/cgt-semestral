"""Small payoff matrices with known game-theoretic solutions."""

import numpy as np


def matching_pennies() -> np.ndarray:
    """Return matching pennies, whose value and equilibrium strategies are uniform."""
    return np.array([[1.0, -1.0], [-1.0, 1.0]])


def saddle_point_game() -> np.ndarray:
    """Return a game with a pure saddle point at row 0, column 1, of value 1."""
    return np.array([[3.0, 1.0], [2.0, 0.0]])


def dominant_action_game() -> np.ndarray:
    """Return a game where Player 1's first row strictly dominates the second."""
    return np.array([[1.0, 1.0], [0.0, 0.0]])
