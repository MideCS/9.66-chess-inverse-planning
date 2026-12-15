"""How long does one game take to score, with nothing cached?

    python time_game.py data/mide_game_2026-12-06.pgn
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import sys
import tempfile
import time
from functools import partial
from multiprocessing import Pool

from chessgoals.data import build_examples, read_games
from chessgoals.engine import eval_positions
from chessgoals.search import position_utilities


def main():
    examples, _ = build_examples(read_games(sys.argv[1]), time_control=None)
    fens = sorted({e.fen for e in examples} | {f for e in examples for f, _ in e.history})
    targets = sorted({e.fen for e in examples})
    print(f"{len(examples)} target moves, {len(fens)} distinct positions (targets + history)")

    t = time.time()
    with Pool(6) as pool:
        res = pool.map(partial(position_utilities, ply=2, evaluator="goals"), fens, chunksize=2)
    ts = time.time() - t
    print(f"2-ply goal search, 6 workers: {ts:.0f}s ({ts / len(fens):.2f}s per position)")

    moves = dict(zip(fens, (m for m, _ in res)))
    with tempfile.TemporaryDirectory() as tmp:
        t = time.time()
        eval_positions({f: moves[f] for f in targets}, cache_path=os.path.join(tmp, "sf.json"))
        tf = time.time() - t
    print(f"Stockfish, all legal moves, depth 10: {tf:.0f}s ({tf / len(targets):.2f}s per target position)")
    print(f"total about {(ts + tf) / 60:.1f} min for this game")


if __name__ == "__main__":
    main()
