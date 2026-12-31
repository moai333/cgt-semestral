"""Kuhn poker rules and normal-form game construction."""

from dataclasses import dataclass
from itertools import product
from math import isfinite
from typing import TypeAlias

import numpy as np


CARD_NAMES = ("J", "Q", "K")
DEALS = (
    ("J", "Q"),
    ("J", "K"),
    ("Q", "J"),
    ("Q", "K"),
    ("K", "J"),
    ("K", "Q"),
)

P1_ACTIONS = ("bet", "check-call", "check-fold")
P1Strategy: TypeAlias = tuple[str, str, str]
P2Strategy: TypeAlias = tuple[str, str, str, str, str, str]

_P1_ACTIONS = frozenset(P1_ACTIONS)
_P2_CHECK_ACTIONS = frozenset(("check", "bet"))
_P2_RESPONSE_ACTIONS = frozenset(("fold", "call"))
_P2_CARD_PLANS = tuple(product(("check", "bet"), ("fold", "call")))
_TERMINAL_SEQUENCES = frozenset(
    (
        "check, check",
        "bet, fold",
        "bet, call",
        "check, bet, fold",
        "check, bet, call",
    )
)
_CARD_RANK = {card: rank for rank, card in enumerate(CARD_NAMES)}


@dataclass(frozen=True)
class HandResult:
    """Outcome of one deal under a pair of pure strategies."""

    card1: str
    card2: str
    sequence: str
    payoff1: float
    payoff2: float


class KuhnPoker:
    """Rules and normal-form representation of three-card Kuhn poker.

    Player 1 strategies store one choice for each card, in J/Q/K order:
    ``bet``, ``check-call``, or ``check-fold``. Player 2 strategies store
    two choices per card, in J/Q/K order: action after a check, then response
    to a bet (``fold`` or ``call``).
    """

    def __init__(self, ante: float = 1, bet: float = 1) -> None:
        self._validate_stake("ante", ante)
        self._validate_stake("bet", bet)
        self.ante = float(ante)
        self.bet = float(bet)

    @staticmethod
    def _validate_stake(name: str, amount: float) -> None:
        if not isinstance(amount, (int, float)) or not isfinite(amount) or amount < 0:
            raise ValueError(f"{name} must be a finite, non-negative number")

    @staticmethod
    def _validate_cards(card1: str, card2: str) -> None:
        if card1 not in _CARD_RANK or card2 not in _CARD_RANK:
            raise ValueError("Cards must be J, Q, or K")
        if card1 == card2:
            raise ValueError("The same card cannot be dealt to both players")

    @staticmethod
    def _validate_strategy1(strategy: tuple[str, ...]) -> None:
        if len(strategy) != 3 or any(action not in _P1_ACTIONS for action in strategy):
            raise ValueError(
                "Player 1 strategy must contain one bet/check-call/check-fold "
                "choice for each card"
            )

    @staticmethod
    def _validate_strategy2(strategy: tuple[str, ...]) -> None:
        if len(strategy) != 6:
            raise ValueError("Player 2 strategy must contain six actions")
        for index in (0, 2, 4):
            if strategy[index] not in _P2_CHECK_ACTIONS:
                raise ValueError("Player 2's after-check actions must be check or bet")
        for index in (1, 3, 5):
            if strategy[index] not in _P2_RESPONSE_ACTIONS:
                raise ValueError("Player 2's responses to a bet must be fold or call")

    def outcome_payoff(self, card1: str, card2: str, sequence: str) -> float:
        """Return Player 1's net payoff for a terminal betting sequence."""
        self._validate_cards(card1, card2)
        if sequence not in _TERMINAL_SEQUENCES:
            raise ValueError(f"Unknown terminal sequence: {sequence}")

        winner_sign = 1 if _CARD_RANK[card1] > _CARD_RANK[card2] else -1
        payoffs = {
            "check, check": winner_sign * self.ante,
            "bet, fold": self.ante,
            "bet, call": winner_sign * (self.ante + self.bet),
            "check, bet, fold": -self.ante,
            "check, bet, call": winner_sign * (self.ante + self.bet),
        }
        return float(payoffs[sequence])

    def play_hand(
        self,
        card1: str,
        card2: str,
        strategy1: P1Strategy,
        strategy2: P2Strategy,
    ) -> HandResult:
        """Resolve one deal using the players' complete pure strategies."""
        self._validate_cards(card1, card2)
        self._validate_strategy1(strategy1)
        self._validate_strategy2(strategy2)

        card1_index = _CARD_RANK[card1]
        card2_index = _CARD_RANK[card2]
        p1_action = strategy1[card1_index]

        if p1_action == "bet":
            p2_response = strategy2[2 * card2_index + 1]
            sequence = "bet, fold" if p2_response == "fold" else "bet, call"
        else:
            p2_after_check = strategy2[2 * card2_index]
            if p2_after_check == "check":
                sequence = "check, check"
            elif p1_action == "check-fold":
                sequence = "check, bet, fold"
            else:
                sequence = "check, bet, call"

        payoff1 = self.outcome_payoff(card1, card2, sequence)
        return HandResult(
            card1=card1,
            card2=card2,
            sequence=sequence,
            payoff1=payoff1,
            payoff2=-payoff1,
        )

    @staticmethod
    def strategies() -> tuple[list[P1Strategy], list[P2Strategy]]:
        """Enumerate the 27 reduced Player 1 and 64 Player 2 strategies."""
        strategies1 = list(product(P1_ACTIONS, repeat=3))
        strategies2 = [
            (plan_j[0], plan_j[1], plan_q[0], plan_q[1], plan_k[0], plan_k[1])
            for plan_j, plan_q, plan_k in product(_P2_CARD_PLANS, repeat=3)
        ]
        return strategies1, strategies2

    def payoff_matrix(self) -> np.ndarray:
        """Return the 27-by-64 matrix of expected Player 1 payoffs."""
        strategies1, strategies2 = self.strategies()
        matrix = np.empty((len(strategies1), len(strategies2)), dtype=float)

        for row, strategy1 in enumerate(strategies1):
            for column, strategy2 in enumerate(strategies2):
                matrix[row, column] = sum(
                    self.play_hand(card1, card2, strategy1, strategy2).payoff1
                    for card1, card2 in DEALS
                ) / len(DEALS)

        return matrix

    def behavioral(self, probabilities: np.ndarray, player: int) -> np.ndarray:
        """Convert a normal-form mixed strategy to information-set probabilities.

        Rows follow J/Q/K. Player 1 columns are opening-bet and call-after-check-
        bet probabilities. Player 2 columns are bet-after-check and call-facing-
        bet probabilities.
        """
        probabilities = np.asarray(probabilities, dtype=float)
        expected_size = 27 if player == 1 else 64 if player == 2 else None
        if expected_size is None:
            raise ValueError("player must be 1 or 2")
        if probabilities.ndim != 1 or probabilities.size != expected_size:
            raise ValueError(
                f"Player {player} mixed strategy must have {expected_size} entries"
            )
        if (
            not np.all(np.isfinite(probabilities))
            or np.any(probabilities < 0)
            or not np.isclose(probabilities.sum(), 1, rtol=0, atol=1e-12)
        ):
            raise ValueError(
                "Mixed strategy must contain finite non-negative probabilities "
                "that sum to 1"
            )

        strategies1, strategies2 = self.strategies()
        behavioral = np.full((3, 2), np.nan, dtype=float)

        if player == 1:
            for card_index in range(3):
                opening_bet_mass = sum(
                    probability
                    for probability, strategy in zip(probabilities, strategies1)
                    if strategy[card_index] == "bet"
                )
                call_mass = sum(
                    probability
                    for probability, strategy in zip(probabilities, strategies1)
                    if strategy[card_index] == "check-call"
                )
                reached_mass = sum(
                    probability
                    for probability, strategy in zip(probabilities, strategies1)
                    if strategy[card_index] in ("check-call", "check-fold")
                )
                behavioral[card_index, 0] = opening_bet_mass
                if reached_mass > 0:
                    behavioral[card_index, 1] = call_mass / reached_mass
            return behavioral

        for card_index in range(3):
            behavioral[card_index, 0] = sum(
                probability
                for probability, strategy in zip(probabilities, strategies2)
                if strategy[2 * card_index] == "bet"
            )
            behavioral[card_index, 1] = sum(
                probability
                for probability, strategy in zip(probabilities, strategies2)
                if strategy[2 * card_index + 1] == "call"
            )
        return behavioral
