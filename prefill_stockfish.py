"""Fill the Stockfish cache for a pilot_real run using several engines in parallel.

pilot_real.py evaluates positions with one engine; for big runs (e.g. --quality, which also
needs the history positions) run this first with the same data arguments, then pilot_real.py
finds everything cached. Each worker runs its own engine with few threads.

  python prefill_stockfish.py --pgn data/my_games.pgn --player <name> --min-clock 30 --kmax 10
"""
import argparse
import json
import os
from multiprocessing import Pool
from pathlib import Path

import chess
import chess.engine
import numpy as np

from chessgoals.data import build_examples, read_games
from chessgoals.engine import STOCKFISH, eval_all_moves

CACHE = Path("results/stockfish_cache.json")


def worker(job):
    idx, fens, depth, threads = job
    shard = Path(f"results/stockfish_shard_{idx}.json")
    out = json.loads(shard.read_text()) if shard.exists() else {}
    with chess.engine.SimpleEngine.popen_uci(STOCKFISH) as engine:
        engine.configure({"Threads": threads, "Hash": 128})
        for i, fen in enumerate(fens):
            key = f"{depth}|{fen}"
            if key in out:
                continue
            moves = sorted(m.uci() for m in chess.Board(fen).legal_moves)
            out[key] = eval_all_moves(engine, fen, moves, depth).tolist()
            if (i + 1) % 25 == 0:
                shard.write_text(json.dumps(out))
    shard.write_text(json.dumps(out))
    return len(out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pgn", required=True)
    p.add_argument("--player", default=None)
    p.add_argument("--skip", type=int, default=5)
    p.add_argument("--kmax", type=int, default=5)
    p.add_argument("--min-clock", type=float, default=None)
    p.add_argument("--max-positions", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--depth", type=int, default=10)
    p.add_argument("--engines", type=int, default=8)
    p.add_argument("--threads", type=int, default=2, help="threads per engine")
    args = p.parse_args()

    # Same example selection as pilot_real.py.
    examples, _ = build_examples(read_games(args.pgn), args.player, args.skip, args.kmax, args.min_clock)
    rng = np.random.default_rng(args.seed)
    if len(examples) > args.max_positions:
        examples = [examples[i] for i in sorted(rng.choice(len(examples), args.max_positions, replace=False))]
    fens = sorted({ex.fen for ex in examples} | {f for ex in examples for f, _ in ex.history})

    cache = json.loads(CACHE.read_text()) if CACHE.exists() else {}
    todo = [f for f in fens if f"{args.depth}|{f}" not in cache]
    print(f"{len(fens)} positions, {len(todo)} to evaluate with {args.engines} engines x {args.threads} threads",
          flush=True)
    jobs = [(i, todo[i::args.engines], args.depth, args.threads) for i in range(args.engines)]
    with Pool(args.engines) as pool:
        for n in pool.imap_unordered(worker, jobs):
            print(f"  worker done: {n} positions", flush=True)
    for i in range(args.engines):
        shard = Path(f"results/stockfish_shard_{i}.json")
        if shard.exists():
            cache.update(json.loads(shard.read_text()))
            shard.unlink()
    CACHE.write_text(json.dumps(cache))
    print(f"cache now {len(cache)} positions", flush=True)


if __name__ == "__main__":
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    main()
