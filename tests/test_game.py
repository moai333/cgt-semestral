import numpy as np
import pytest

from kuhn import CARD_NAMES, DEALS, KuhnPoker
from games.test_games import dominant_action_game


def test_hand_payoffs_and_zero_sum_result():
    # Proposal Table 4: Terminal payoffs; also confirms the two players' payoffs
    # sum to zero for a representative fold outcome.
    game = KuhnPoker()
    strategy1 = ("bet", "bet", "bet")
    strategy2 = ("check", "fold", "check", "fold", "check", "fold")

    result = game.play_hand("J", "Q", strategy1, strategy2)

    assert result.sequence == "bet, fold"
    assert result.payoff1 == 1
    assert result.payoff2 == -1


def test_showdown_uses_ante_and_bet():
    # Additional model check: payoff scaling with the configurable bet size.
    game = KuhnPoker(ante=1, bet=2)

    assert game.outcome_payoff("K", "J", "bet, call") == 3
    assert game.outcome_payoff("J", "K", "check, bet, call") == -3


def test_all_30_terminal_payoffs():
    # Proposal Table 4: Terminal payoffs for all six deals and five sequences.
    game = KuhnPoker()
    sequences = {
        "check, check": lambda winner_sign: winner_sign,
        "bet, fold": lambda winner_sign: 1,
        "bet, call": lambda winner_sign: 2 * winner_sign,
        "check, bet, fold": lambda winner_sign: -1,
        "check, bet, call": lambda winner_sign: 2 * winner_sign,
    }

    tested = 0
    for card1, card2 in DEALS:
        winner_sign = 1 if CARD_NAMES.index(card1) > CARD_NAMES.index(card2) else -1
        for sequence, expected_payoff in sequences.items():
            assert game.outcome_payoff(
                card1, card2, sequence
            ) == pytest.approx(expected_payoff(winner_sign))
            tested += 1

    assert tested == 30


def test_strategy_enumeration_and_matrix_dimensions():
    # Proposal Table 4: Strategy enumeration (27 reduced P1 and 64 P2 plans).
    strategies1, strategies2 = KuhnPoker.strategies()
    matrix = KuhnPoker().payoff_matrix()

    assert len(strategies1) == 27
    assert len(set(strategies1)) == 27
    assert len(strategies2) == 64
    assert len(set(strategies2)) == 64
    assert matrix.shape == (27, 64)
    assert np.isfinite(matrix).all()


def test_always_bet_vs_fold_and_call_matrix_payoffs():
    # Proposal Table 4: Matrix entries for always-bet vs. always-fold/call,
    # plus the specified check-fold vs. bet-after-check profile.
    game = KuhnPoker()
    strategies1, strategies2 = game.strategies()
    bet_row = strategies1.index(("bet", "bet", "bet"))
    check_fold_row = strategies1.index(("check-fold",) * 3)
    fold_column = strategies2.index(("check", "fold") * 3)
    call_column = strategies2.index(("check", "call") * 3)
    bet_after_check_column = strategies2.index(("bet", "fold") * 3)
    matrix = game.payoff_matrix()

    assert matrix[bet_row, fold_column] == pytest.approx(1)
    assert matrix[bet_row, call_column] == pytest.approx(0)
    assert matrix[check_fold_row, bet_after_check_column] == pytest.approx(-1)


def test_behavioral_strategy_conversion():
    # Proposal Table 4: Behavioral conversion example (bet with probability
    # 1/2 and conditional call-after-check probability 0).
    strategies1, _ = KuhnPoker.strategies()
    probabilities = np.zeros(len(strategies1))
    probabilities[strategies1.index(("bet", "check-fold", "check-call"))] = 0.5
    probabilities[strategies1.index(("check-fold", "check-fold", "check-fold"))] = 0.5

    result = KuhnPoker().behavioral(probabilities, player=1)

    assert result[0, 0] == pytest.approx(0.5)
    assert result[0, 1] == pytest.approx(0)


def test_invalid_deal_is_rejected():
    # Additional input-validation test; not a separate proposal test case.
    game = KuhnPoker()
    with pytest.raises(ValueError):
        game.play_hand(
            "J",
            "J",
            ("bet", "bet", "bet"),
            ("check", "fold", "check", "fold", "check", "fold"),
        )


def test_dominant_action_game_has_strictly_dominant_first_row():
    # Proposal Table 4: Supplies/checks the dominant-action game setup.
    # The proposal's FP/RM behavior assertions require Delov's learning code.
    matrix = dominant_action_game()

    assert np.all(matrix[0] > matrix[1])
