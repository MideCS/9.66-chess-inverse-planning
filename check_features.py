"""Sanity checks on the goal scores.

1. Qh5 position (1.e4 e5 2.Qh5 Nc6): top moves under each goal. Qxf7+ should NOT top "attack".
2. Flatness: in how many positions does each goal score every legal move the same?
   A flat goal can't tell moves apart, so it can't be inferred from them.
"""
import sys

import chess
import numpy as np

from chessgoals.data import read_games
from chessgoals.features import GOALS, goal_utilities, net_material, position_features

pgn = sys.argv[1] if len(sys.argv) > 1 else "data/opera_game.pgn"

board = chess.Board()
for san in "e4 e5 Qh5 Nc6".split():
    board.push_san(san)
moves, F = position_features(board.fen())
U = goal_utilities(F)
print("After 1.e4 e5 2.Qh5 Nc6 -- top 5 moves per goal:")
for g, name in enumerate(GOALS):
    top = np.argsort(-U[g])[:5]
    print(f"  {name:9s}", ", ".join(f"{board.san(chess.Move.from_uci(moves[i]))} {U[g, i]:+.2f}"
                                    for i in top))
print("  net material of Qxf7+:", net_material(board, chess.Move.from_uci("h5f7")))

fens = []
for game in read_games(pgn):
    b = game.board()
    for mv in game.mainline_moves():
        fens.append(b.fen())
        b.push(mv)
flat, tied = np.zeros(len(GOALS)), np.zeros(len(GOALS))
for fen in fens:
    U = goal_utilities(position_features(fen)[1])
    flat += np.ptp(U, axis=1) < 1e-9
    tied += (U > U.max(axis=1, keepdims=True) - 1e-9).mean(axis=1)
print(f"\nOver {len(fens)} positions, per goal:")
print("  positions where every move scores the same:",
      ", ".join(f"{g} {f / len(fens):.0%}" for g, f in zip(GOALS, flat)))
print("  average share of moves tied for the top score:",
      ", ".join(f"{g} {t / len(fens):.0%}" for g, t in zip(GOALS, tied)))
