"""Stockfish evals of every legal move (Methodology step 5), cached on disk."""
import json
import os
from pathlib import Path

import chess
import chess.engine
import numpy as np

STOCKFISH = os.environ.get(
    "STOCKFISH_PATH",
    r"C:\Users\midet\tools\stockfish\stockfish\stockfish-windows-x86-64-universal.exe")
MATE_CAP = 10.0  # pawns


def eval_all_moves(engine, fen, moves, depth):
    """Eval (pawns, mover's point of view, capped at +-10) for each move in `moves`."""
    board = chess.Board(fen)
    # Time cap as a backstop: with many threads one position once ran for 20+ minutes.
    infos = engine.analyse(board, chess.engine.Limit(depth=depth, time=15), multipv=len(moves))
    score = {}
    for info in infos:
        s = info["score"].pov(board.turn)
        pawns = s.score(mate_score=100_000) / 100
        score[info["pv"][0].uci()] = float(np.clip(pawns, -MATE_CAP, MATE_CAP))
    return np.array([score[m] for m in moves])


def eval_positions(positions, depth=10, cache_path="results/stockfish_cache.json"):
    """positions: {fen: [uci, ...]} -> {fen: np.array of evals}."""
    cache_path = Path(cache_path)
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    todo = [f for f in positions if f"{depth}|{f}" not in cache]
    if todo:
        with chess.engine.SimpleEngine.popen_uci(STOCKFISH) as engine:
            engine.configure({"Threads": 4, "Hash": 256})   # more threads hung on some positions
            for i, fen in enumerate(todo):
                cache[f"{depth}|{fen}"] = eval_all_moves(engine, fen, positions[fen], depth).tolist()
                if (i + 1) % 50 == 0:
                    print(f"  stockfish: {i + 1}/{len(todo)} positions")
                    cache_path.write_text(json.dumps(cache))
        cache_path.parent.mkdir(exist_ok=True, parents=True)
        cache_path.write_text(json.dumps(cache))
    return {f: np.array(cache[f"{depth}|{f}"]) for f in positions}
