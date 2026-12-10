"""Goal search (option A): score a move by where it leads, not just by the move.

For each legal move: play it, then look `ply - 1` more half-moves ahead. You pick your
moves to maximize the goal's evaluation; the opponent picks theirs to minimize it (they
defend against what you are after, and against losing material). Each goal searches
separately. At 2 ply, a reply that leaves you a mate in one counts as a forced win.

evaluator "goals": the 4 goals (attack, defend, develop, material).
evaluator "blend": control with ONE goal, the average of the 4 evaluations, so there is
                   nothing to infer. If "goals" beats "blend", inferring the goal matters.

Scores are from the perspective of the player making the move ("us").
"""
import json
import os
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import chess
import numpy as np

from .features import CENTER, GOALS, VALUE, king_zone

WIN = 30.0                   # forced mate (capped so it doesn't swamp the softmax)
MATERIAL_W = 1.5 / 3         # shared material term per pawn, same as the 1-ply "loses" weight


def material(board, color):
    return sum(VALUE[p.piece_type] for p in board.piece_map().values()
               if p.color == color and p.piece_type != chess.KING)


def en_prise(board, color):
    """Value of `color`'s pieces that are attacked and undefended, or attacked by something cheaper."""
    total = 0
    for sq, p in board.piece_map().items():
        if p.color != color or p.piece_type == chess.KING:
            continue
        attackers = board.attackers(not color, sq)
        if attackers and (not board.attackers(color, sq) or
                          min(VALUE[board.piece_type_at(a)] for a in attackers) < VALUE[p.piece_type]):
            total += VALUE[p.piece_type]
    return total


def pressure(board, color):
    """Squares around `color`'s king attacked by the opponent."""
    return sum(board.is_attacked_by(not color, sq) for sq in king_zone(board, color))


def developed(board, color):
    back = 0 if color == chess.WHITE else 7
    minors = sum(1 for sq, p in board.piece_map().items() if p.color == color
                 and p.piece_type in (chess.KNIGHT, chess.BISHOP) and chess.square_rank(sq) != back)
    k = board.king(color)
    castled = chess.square_rank(k) == back and chess.square_file(k) in (1, 2, 6)
    center = sum(len(board.attackers(color, sq)) for sq in CENTER)
    return minors + castled + center / 2


def evaluate(board, us):
    """Each goal's evaluation of a quiet position (us to move), as an array in GOALS order."""
    them = not us
    mat = material(board, us) - material(board, them)
    return np.array([
        MATERIAL_W * mat + pressure(board, them) / 3,                        # attack
        MATERIAL_W * mat - (en_prise(board, us) + pressure(board, us)) / 3,  # defend
        MATERIAL_W * mat + developed(board, us),                             # develop
        1.0 * mat + en_prise(board, them) / 3,                               # material
    ])


def has_mate_in_one(board):
    for m in board.legal_moves:
        if board.gives_check(m):
            board.push(m)
            mate = board.is_checkmate()
            board.pop()
            if mate:
                return True
    return False


def leaf(board, us, evaluator):
    v = evaluate(board, us)
    return v.mean(keepdims=True) if evaluator == "blend" else v


def search(board, us, depth, evaluator, n):
    """(n,) value of `board` for each goal, `depth` more half-moves of search."""
    if board.is_checkmate():
        return np.full(n, -WIN if board.turn == us else WIN)
    if board.is_stalemate() or board.is_insufficient_material():
        return np.zeros(n)
    if depth == 0:
        return leaf(board, us, evaluator)
    moves = list(board.legal_moves)
    vals = []
    for m in moves:
        board.push(m)
        vals.append(search(board, us, depth - 1, evaluator, n))
        board.pop()
    vals = np.array(vals)
    if board.turn == us:
        return vals.max(axis=0)
    if depth == 1:
        # Opponent to move, our reply is next: a reply that leaves us a mate in one is a
        # forced win. Only check replies that could be the worst for some goal.
        worst = vals.min(axis=0)
        for i in np.argsort(vals.min(axis=1)):
            if not (vals[i] <= worst + 1e-9).any():
                continue
            board.push(moves[i])
            if has_mate_in_one(board):
                vals[i] = WIN
            board.pop()
            worst = vals.min(axis=0)
        return worst
    return vals.min(axis=0)


def position_utilities(fen, ply=2, evaluator="goals"):
    """All legal moves (sorted UCI) and their (n_goals, n_moves) search-based utilities."""
    board = chess.Board(fen)
    us, n = board.turn, (1 if evaluator == "blend" else len(GOALS))
    moves = sorted(board.legal_moves, key=lambda m: m.uci())
    cols = []
    for m in moves:
        board.push(m)
        cols.append(search(board, us, ply - 1, evaluator, n))
        board.pop()
    U = np.stack(cols, axis=1)
    U = U - U.max(axis=1, keepdims=True)        # softmax only sees differences within a position
    return [m.uci() for m in moves], U


def search_utilities(fens, ply=2, evaluator="goals", workers=None):
    """{fen: (moves, U)} for every fen, computed in parallel and cached on disk."""
    cache_path = Path(f"results/search_cache_{evaluator}_ply{ply}.json")
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    todo = [f for f in fens if f not in cache]
    if todo:
        workers = workers or max(1, min(6, (os.cpu_count() or 2) - 1, len(todo) // 4))
        job = partial(position_utilities, ply=ply, evaluator=evaluator)
        with Pool(workers) as pool:
            for i, (fen, (moves, U)) in enumerate(zip(todo, pool.imap(job, todo, chunksize=2))):
                cache[fen] = [moves, U.tolist()]
                if (i + 1) % 100 == 0:
                    print(f"  search: {i + 1}/{len(todo)} positions")
        cache_path.parent.mkdir(exist_ok=True, parents=True)
        cache_path.write_text(json.dumps(cache))
    return {f: (cache[f][0], np.array(cache[f][1])) for f in fens}
