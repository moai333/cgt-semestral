"""Linear-programming benchmark for finite two-player zero-sum games."""

import numpy as np
from scipy.optimize import linprog


def solve_lp(A: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Solve both minimax LPs and return the value and optimal strategies.

    ``A[i, j]`` is Player 1's payoff when Player 1 uses pure strategy ``i``
    and Player 2 uses pure strategy ``j``. Player 1 maximizes this payoff;
    Player 2 minimizes it.
    """
    A = np.asarray(A, dtype=float)
    if A.ndim != 2 or A.shape[0] == 0 or A.shape[1] == 0:
        raise ValueError("A must be a non-empty two-dimensional payoff matrix")
    if not np.all(np.isfinite(A)):
        raise ValueError("A must contain only finite payoffs")

    rows, columns = A.shape

    # Player 1 maximizes v subject to A.T @ p1 >= v and sum(p1) = 1.
    # linprog minimizes, so minimize -v.
    objective1 = np.zeros(rows + 1)
    objective1[-1] = -1
    constraints1 = np.column_stack((-A.T, np.ones(columns)))
    simplex1 = np.concatenate((np.ones(rows), np.zeros(1)))[None, :]

    primal = linprog(
        objective1,
        A_ub=constraints1,
        b_ub=np.zeros(columns),
        A_eq=simplex1,
        b_eq=np.ones(1),
        bounds=[(0, None)] * rows + [(None, None)],
        method="highs",
    )
    if not primal.success:
        raise RuntimeError(f"Player 1 maximin LP failed: {primal.message}")

    # Player 2 minimizes w subject to A @ p2 <= w and sum(p2) = 1.
    objective2 = np.zeros(columns + 1)
    objective2[-1] = 1
    constraints2 = np.column_stack((A, -np.ones(rows)))
    simplex2 = np.concatenate((np.ones(columns), np.zeros(1)))[None, :]

    dual = linprog(
        objective2,
        A_ub=constraints2,
        b_ub=np.zeros(rows),
        A_eq=simplex2,
        b_eq=np.ones(1),
        bounds=[(0, None)] * columns + [(None, None)],
        method="highs",
    )
    if not dual.success:
        raise RuntimeError(f"Player 2 minimax LP failed: {dual.message}")

    strategy1 = primal.x[:rows]
    strategy2 = dual.x[:columns]
    maximin_value = -float(primal.fun)
    minimax_value = float(dual.fun)

    if not np.isclose(maximin_value, minimax_value, rtol=0.0, atol=1e-8):
        raise RuntimeError(
            "Primal and dual game values disagree: "
            f"{maximin_value} versus {minimax_value}"
        )

    return (maximin_value + minimax_value) / 2, strategy1, strategy2
