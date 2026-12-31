"""Walk-through of the Kuhn poker game model and its LP equilibrium solver.

Run from the project directory with:

    python tmp2.py

The examples use the game's existing API and print compact results so the
relationship between hands, pure strategies, the payoff matrix, and the LP
solution is easy to follow.
"""

import numpy as np

from kuhn import KuhnPoker
from solvers import solve_lp


def main() -> None:
    # Create the game with the proposal's default ante and bet.
    game = KuhnPoker(ante=1, bet=1)
    print("1) Create the game")
    print(f"   Ante: {game.ante:g}; bet: {game.bet:g}")

    # A pure strategy is a complete plan for all cards. Player 1 stores one
    # action for J/Q/K; Player 2 stores (after-check, facing-bet) for each card.
    player1_strategy = ("bet", "check-call", "check-fold")
    player2_strategy = ("check", "fold", "bet", "call", "check", "call")
    print("\n2) Read complete pure strategies")
    print(f"   Player 1 (J, Q, K): {player1_strategy}")
    print(f"   Player 2 (J check/bet response, Q ..., K ...): {player2_strategy}")

    # Resolve one specific deal. The actions for cards not dealt are still part
    # of each complete strategy, but do not affect this hand.
    hand = game.play_hand(
        card1="J",
        card2="Q",
        strategy1=player1_strategy,
        strategy2=player2_strategy,
    )
    print("\n3) Play one hand using those plans")
    print(
        f"   Deal: P1={hand.card1}, P2={hand.card2}; "
        f"sequence: {hand.sequence}"
    )
    print(f"   Payoffs: P1={hand.payoff1:g}, P2={hand.payoff2:g}")

    # A terminal payoff can also be evaluated directly, without passing whole
    # strategy plans to play_hand.
    direct_payoff = game.outcome_payoff("J", "Q", "bet, fold")
    print("\n4) Calculate a terminal payoff directly")
    print(f"   J vs Q, 'bet, fold' -> Player 1 payoff {direct_payoff:g}")

    # Enumerate every complete plan. These orderings define the payoff matrix:
    # Player 1 strategies are rows and Player 2 strategies are columns.
    strategies1, strategies2 = game.strategies()
    matrix = game.payoff_matrix()
    print("\n5) Enumerate strategies and build the normal-form matrix")
    print(f"   Player 1 pure strategies (rows): {len(strategies1)}")
    print(f"   Player 2 pure strategies (columns): {len(strategies2)}")
    print(f"   Matrix shape: {matrix.shape}")
    row = strategies1.index(player1_strategy)
    column = strategies2.index(player2_strategy)
    print(
        f"   A[{row}, {column}] = {matrix[row, column]:g}: "
        "expected P1 payoff for this strategy pair, averaged over all six deals"
    )
    print(f"   Example row {row}: {matrix[row]}")

    # solve_lp independently solves Player 1's maximin and Player 2's minimax
    # linear programs. Each returned vector is a distribution over that
    # player's complete pure strategies.
    value, probabilities1, probabilities2 = solve_lp(matrix)
    print("\n6) Solve the game with the LP benchmark")
    print(f"   Game value to Player 1: {value:.10f} (known value: {-1 / 18:.10f})")
    print(
        "   P1 mixed-strategy vector: "
        f"{len(probabilities1)} probabilities, sum={probabilities1.sum():.10f}"
    )
    print(
        "   P2 mixed-strategy vector: "
        f"{len(probabilities2)} probabilities, sum={probabilities2.sum():.10f}"
    )

    # These are guarantees against any opponent pure strategy. Their difference
    # is the saddle-point gap; at an exact equilibrium, it is zero.
    p1_guarantee = float(np.min(probabilities1 @ matrix))
    p2_bound = float(np.max(matrix @ probabilities2))
    print(f"   P1 guaranteed payoff: {p1_guarantee:.10f}")
    print(f"   P2 upper bound on P1 payoff: {p2_bound:.10f}")
    print(f"   Saddle-point gap: {p2_bound - p1_guarantee:.3e}")

    # Behavioral probabilities summarize what the mixed complete plans imply
    # at each information set. Rows are J/Q/K. Player 1's columns are
    # opening-bet and call-after-check; Player 2's are bet-after-check and
    # call-facing-bet.
    behavior1 = game.behavioral(probabilities1, player=1)
    behavior2 = game.behavioral(probabilities2, player=2)
    print("\n7) Convert mixed plans to behavioral probabilities")
    print("   Rows are J, Q, K.")
    print("   P1 columns: [bet initially, call after checking]:")
    print(behavior1)
    print("   P2 columns: [bet after P1 checks, call when facing a bet]:")
    print(behavior2)


if __name__ == "__main__":
    main()
