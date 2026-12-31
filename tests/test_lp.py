import numpy as np
import pytest

from kuhn import KuhnPoker
from games.test_games import matching_pennies, saddle_point_game
from solvers import solve_lp


def test_solve_matching_pennies():
    # Proposal Table 4: LP on matching pennies; value 0 and uniform strategies.
    matrix = matching_pennies()

    value, strategy1, strategy2 = solve_lp(matrix)

    assert value == pytest.approx(0, abs=1e-8)
    assert strategy1 == pytest.approx([0.5, 0.5], abs=1e-8)
    assert strategy2 == pytest.approx([0.5, 0.5], abs=1e-8)


def test_solve_game_with_pure_saddle_point():
    # Proposal Table 4: LP on a game with a pure saddle point.
    matrix = saddle_point_game()

    value, strategy1, strategy2 = solve_lp(matrix)

    assert value == pytest.approx(1, abs=1e-8)
    assert strategy1 == pytest.approx([1, 0], abs=1e-8)
    assert strategy2 == pytest.approx([0, 1], abs=1e-8)


def test_solve_kuhn_game():
    # Proposal Section 1.5 (C1, C2, C8-C9) and Table 4: valid strategies,
    # non-negative equilibrium gap, known Kuhn value, and primal/dual guarantees.
    matrix = KuhnPoker().payoff_matrix()

    value, strategy1, strategy2 = solve_lp(matrix)

    assert value == pytest.approx(-1 / 18, abs=1e-8)
    assert strategy1.shape == (27,)
    assert strategy2.shape == (64,)
    assert np.all(strategy1 >= 0)
    assert np.all(strategy2 >= 0)
    assert strategy1.sum() == pytest.approx(1, abs=1e-12)
    assert strategy2.sum() == pytest.approx(1, abs=1e-12)

    maximin_guarantee = np.min(strategy1 @ matrix)
    minimax_bound = np.max(matrix @ strategy2)
    gap = minimax_bound - maximin_guarantee
    assert maximin_guarantee == pytest.approx(-1 / 18, abs=1e-8)
    assert minimax_bound == pytest.approx(-1 / 18, abs=1e-8)
    assert gap >= -1e-12
    assert gap <= 1e-8


def test_kuhn_lp_equilibrium_behavior_matches_known_family():
    # Proposal Section 1.5 (C10) and Table 4: LP behavioral strategy must fit
    # the stated Kuhn equilibrium family.
    game = KuhnPoker()
    matrix = game.payoff_matrix()
    _, strategy1, strategy2 = solve_lp(matrix)

    behavior1 = game.behavioral(strategy1, player=1)
    behavior2 = game.behavioral(strategy2, player=2)

    alpha = behavior1[0, 0]
    assert -1e-6 <= alpha <= 1 / 3 + 1e-6
    assert behavior1[1, 0] == pytest.approx(0, abs=1e-6)
    assert behavior1[2, 0] == pytest.approx(3 * alpha, abs=1e-6)
    assert behavior1[0, 1] == pytest.approx(0, abs=1e-6)
    assert behavior1[1, 1] == pytest.approx(1 / 3 + alpha, abs=1e-6)
    if alpha < 1 / 3 - 1e-6:
        assert behavior1[2, 1] == pytest.approx(1, abs=1e-6)
    elif np.isfinite(behavior1[2, 1]):
        assert -1e-6 <= behavior1[2, 1] <= 1 + 1e-6

    assert behavior2[:, 0] == pytest.approx([1 / 3, 0, 1], abs=1e-6)
    assert behavior2[:, 1] == pytest.approx([0, 1 / 3, 1], abs=1e-6)


@pytest.mark.parametrize(
    ("bet", "expected_value"),
    [(0.5, -1 / 60), (1.0, -1 / 18), (1.5, -1 / 28), (2.0, 0.0)],
)
def test_solve_kuhn_game_for_different_bet_sizes(bet, expected_value):
    # Proposal Table 4: Kuhn values for alternate bet sizes.
    matrix = KuhnPoker(ante=1, bet=bet).payoff_matrix()

    value, _, _ = solve_lp(matrix)

    assert value == pytest.approx(expected_value, abs=1e-8)


@pytest.mark.parametrize(
    "matrix",
    [
        np.array([]),
        np.array([[1.0, np.nan]]),
        np.array([[1.0, np.inf]]),
    ],
)
def test_rejects_invalid_payoff_matrices(matrix):
    # Additional solver input-validation test; not a separate proposal case.
    with pytest.raises(ValueError):
        solve_lp(matrix)
