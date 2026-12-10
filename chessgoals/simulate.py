"""Simulated goal-directed players, for checking the method where the truth is known.

Each side holds a goal; before each of its own moves it keeps that goal, or with
probability `hazard` redraws one from the prior. It then plays a move sampled from
softmax(beta * U_goal), which is exactly the model's own generative story.
    hazard = 0   one goal per game (history should help a lot, more k = better)
    hazard = 0.2 goals last ~5 moves on average (history helps, then plateaus/peaks)
    hazard = 1   a fresh goal every move (history is useless: the null case)

With blend_weights, the player has NO goals: every move uses one fixed mix of the goal
scores, softmax(beta * sum_g w_g U_g). Used as a false-positive check for the goal model.
"""
import chess
import chess.pgn
import numpy as np
from scipy.special import softmax

from .features import position_utilities


def simulate_games(n_games, beta, hazard, prior, max_plies=70, seed=0, utils=None,
                   blend_weights=None):
    rng = np.random.default_rng(seed)
    utils = {} if utils is None else utils
    games, true_goals = [], {}          # true_goals[(game_id, color, own_move_no)] = goal
    for gid in range(n_games):
        board, game = chess.Board(), chess.pgn.Game()
        game.headers.update({"White": "simW", "Black": "simB", "Result": "*"})
        node, goal = game, {chess.WHITE: None, chess.BLACK: None}
        count = {chess.WHITE: 0, chess.BLACK: 0}
        while not board.is_game_over() and board.ply() < max_plies:
            side = board.turn
            if goal[side] is None or rng.random() < hazard:
                goal[side] = rng.choice(len(prior), p=prior)
            fen = board.fen()
            if fen not in utils:
                utils[fen] = position_utilities(fen)
            moves, U = utils[fen]
            u = U[goal[side]] if blend_weights is None else np.asarray(blend_weights) @ U
            p = softmax(beta * u)
            move = chess.Move.from_uci(moves[rng.choice(len(moves), p=p)])
            count[side] += 1
            true_goals[(gid, "white" if side else "black", count[side])] = goal[side]
            node = node.add_variation(move)
            board.push(move)
        games.append(game)
    return games, true_goals, utils
