"""Pilot on real games: end-to-end smoke test of the full pipeline.

    python pilot_real.py --pgn data/opera_game.pgn                       # both sides
    python pilot_real.py --pgn data/my_games.pgn --player <username> --test-frac 0.3

With one game there is nothing to hold out, so results are in-sample and only show
that the pipeline runs and what the models predict; they are not evidence either way.
"""
import argparse
import json

import chess
import numpy as np

from chessgoals.data import build_examples, read_games
from chessgoals.engine import eval_positions
from chessgoals.features import GOALS, position_features
from chessgoals.model import (bootstrap_diff, fit_baseline, fit_goal_model, goal_posterior,
                              log_predict_baseline, log_predict_goal, make_batch, metrics, played_logp, uniform_logp)

p = argparse.ArgumentParser()
p.add_argument("--pgn", default="data/opera_game.pgn")
p.add_argument("--player", default=None)
p.add_argument("--skip", type=int, default=5)
p.add_argument("--kmax", type=int, default=5)
p.add_argument("--depth", type=int, default=10)
p.add_argument("--min-clock", type=float, default=None)
p.add_argument("--max-positions", type=int, default=1000)
p.add_argument("--test-frac", type=float, default=0.0, help="fraction of games held out")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--out", default="results/pilot_real.json")
args = p.parse_args()

games = read_games(args.pgn)
examples, tc = build_examples(games, args.player, args.skip, args.kmax, args.min_clock)
rng = np.random.default_rng(args.seed)
if len(examples) > args.max_positions:
    examples = [examples[i] for i in sorted(rng.choice(len(examples), args.max_positions, replace=False))]
print(f"{len(games)} games, time control filter = {tc}, {len(examples)} target moves")

fens = {ex.fen for ex in examples} | {f for ex in examples for f, _ in ex.history}
feats = {f: position_features(f) for f in fens}
evals = eval_positions({ex.fen: feats[ex.fen][0] for ex in examples}, depth=args.depth)
batch = make_batch(examples, feats, evals)

# Split by game. With a single game, fit and evaluate on the same moves (in-sample).
game_ids = np.unique(batch.game)
n_test = int(round(args.test_frac * len(game_ids)))
test_games = rng.choice(game_ids, n_test, replace=False) if n_test else game_ids
fit_games = np.setdiff1d(game_ids, test_games) if n_test else game_ids
fit, test = batch.subset(np.isin(batch.game, fit_games)), batch.subset(np.isin(batch.game, test_games))
print(f"fit on {len(fit)} moves / {len(fit_games)} games, test on {len(test)} moves / "
      f"{len(test_games)} games{'  (IN-SAMPLE)' if not n_test else ''}")

results, logps = {}, {}
logps["uniform"] = uniform_logp(test)
results["uniform"] = metrics(logps["uniform"], test)
bl = fit_baseline(fit)
logps["stockfish"] = log_predict_baseline(test, bl["beta"])
results["stockfish"] = {**metrics(logps["stockfish"], test), "beta": bl["beta"]}
for k in range(args.kmax + 1):
    m = fit_goal_model(fit, k)
    logps[f"k={k}"] = log_predict_goal(test, k, m["beta"], m["log_prior"])
    results[f"k={k}"] = {**metrics(logps[f"k={k}"], test), "beta": m["beta"],
                         "prior": dict(zip(GOALS, np.exp(m["log_prior"]).round(3)))}

print(f"\n{'model':10s} {'NLL/move':>9s} {'top1':>6s} {'top3':>6s} {'beta':>7s}")
for name, r in results.items():
    print(f"{name:10s} {r['nll']:9.3f} {r['top1']:6.2f} {r['top3']:6.2f} {r.get('beta', float('nan')):7.2f}")

# The hypothesis lives in the moves that were NOT the engine's top choice.
played_eval = test.E[np.arange(len(test)), test.y]
best_eval = np.where(test.mask, test.E, -np.inf).max(axis=1)
off_engine = played_eval < best_eval - 1e-6
print(f"\n{off_engine.sum()} of {len(test)} moves were not Stockfish's top choice:")
print(f"{'model':10s} {'NLL off':>8s} {'top1 off':>9s} {'NLL on':>7s} {'top1 on':>8s}")
for name, logp in logps.items():
    off = metrics(logp[off_engine], test.subset(off_engine)) if off_engine.any() else None
    on = metrics(logp[~off_engine], test.subset(~off_engine)) if (~off_engine).any() else None
    results[name]["off_engine"], results[name]["on_engine"] = off, on
    fmt = lambda r, key: f"{r[key]:.3f}" if r else "  -  "
    print(f"{name:10s} {fmt(off, 'nll'):>8s} {fmt(off, 'top1'):>9s} {fmt(on, 'nll'):>7s} {fmt(on, 'top1'):>8s}")

lp = {k: played_logp(v, test) for k, v in logps.items()}
for a, b in [("k=1", "k=0"), ("k=1", "stockfish"), ("k=0", "stockfish")]:
    d, ci = bootstrap_diff(lp[a], lp[b], test.game)
    print(f"{a} vs {b}: mean log-lik gain {d:+.3f} nats/move, 95% CI by game {ci[0]:+.3f}..{ci[1]:+.3f}")

# Per-move view: what did each model expect, and what was played?
test_ex = [ex for ex in examples if ex.game_id in set(test_games.tolist())]
print("\nmove-by-move (top prediction of each model; * = matches the played move)")
k1 = fit_goal_model(fit, 1)
post = np.exp(goal_posterior(test, 1, k1["beta"], k1["log_prior"]))
rows = []
for i, ex in enumerate(test_ex):
    board, moves = chess.Board(ex.fen), feats[ex.fen][0]
    san = lambda j: board.san(chess.Move.from_uci(moves[j]))
    tops = {name: san(int(np.argmax(logps[name][i]))) for name in ("stockfish", "k=0", "k=1")}
    played = san(moves.index(ex.move))
    goal = GOALS[int(np.argmax(post[i]))]
    rows.append({"color": ex.color, "move_no": ex.move_number, "played": played,
                 **tops, "k1_goal": goal, "k1_goal_p": round(float(post[i].max()), 2)})
    marks = "  ".join(f"{n}={t}{'*' if t == played else ' '}" for n, t in tops.items())
    print(f"  {ex.color:5s} {ex.move_number:2d}  played {played:7s} {marks}   inferred goal: {goal} ({post[i].max():.2f})")

with open(args.out, "w") as f:
    json.dump({"args": vars(args), "results": results, "moves": rows}, f, indent=2, default=float)
print(f"\nsaved {args.out}")
