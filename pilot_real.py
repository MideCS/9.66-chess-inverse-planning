"""Pilot on real games: end-to-end smoke test of the full pipeline.

    python pilot_real.py --pgn data/opera_game.pgn                       # both sides
    python pilot_real.py --pgn data/my_games.pgn --player <username> --test-frac 0.3

With one game there is nothing to hold out, so results are in-sample and only show
that the pipeline runs and what the models predict; they are not evidence either way.
"""
import os
# One math-library thread per process: the search runs in several worker processes,
# and each grabbing many threads ran out of memory.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import json

import chess
import numpy as np

from chessgoals.data import build_examples, read_games
from chessgoals.engine import eval_positions
from chessgoals.features import GOALS, position_utilities
from chessgoals.model import (bootstrap_diff, fit_baseline, fit_blend, fit_goal_model, fit_sticky,
                              goal_posterior_sticky, log_predict_baseline, log_predict_blend,
                              log_predict_goal, log_predict_sticky, make_batch, metrics, played_logp,
                              uniform_logp)


def main():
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
    p.add_argument("--goals", choices=["1ply", "search", "blend"], default="1ply",
                   help="1ply (default): score what the move does; search: older 2-ply version, "
                        "goals scored by where the move leads; "
                        "blend: control, the same search with one averaged goal")
    p.add_argument("--quality", action="store_true",
                   help="also fit variants where every goal shares a Stockfish-eval term (one more number)")
    p.add_argument("--quality-source", choices=["stockfish", "maia"], default="stockfish",
                   help="what scores move quality: Stockfish evals, or Maia-2 log-probabilities "
                        "(human-like, rating-conditioned). With maia, every 'stockfish' row below is Maia.")
    p.add_argument("--fit-prior", action="store_true",
                   help="fit the goal prior (default: uniform, every goal equally likely a priori)")
    p.add_argument("--ply", type=int, default=2, help="search depth in half-moves (search/blend only)")
    p.add_argument("--lapse", type=float, default=0.05, help="fixed share of uniform 'unexplained move' probability")
    p.add_argument("--out", default="results/pilot_real.json")
    args = p.parse_args()
    import chessgoals.model
    chessgoals.model.LAPSE = args.lapse

    games = read_games(args.pgn)
    examples, tc = build_examples(games, args.player, args.skip, args.kmax, args.min_clock)
    rng = np.random.default_rng(args.seed)
    if len(examples) > args.max_positions:
        examples = [examples[i] for i in sorted(rng.choice(len(examples), args.max_positions, replace=False))]
    print(f"{len(games)} games, time control filter = {tc}, {len(examples)} target moves")

    fens = {ex.fen for ex in examples} | {f for ex in examples for f, _ in ex.history}
    if args.goals in ("search", "blend"):
        from chessgoals.search import search_utilities
        feats = search_utilities(sorted(fens), ply=args.ply,
                                 evaluator="goals" if args.goals == "search" else "blend")
    else:
        feats = {f: position_utilities(f) for f in fens}
    # --quality also needs Stockfish evals of the history positions (more engine time).
    eval_fens = fens if args.quality else {ex.fen for ex in examples}
    if args.quality_source == "maia":
        from chessgoals.maia import maia_positions
        elos = {ex.fen: ex.elo for ex in examples}
        for ex in examples:
            for f, _ in ex.history:
                elos.setdefault(f, ex.elo)
        evals = maia_positions({f: feats[f][0] for f in eval_fens}, elos)
        print("quality source: Maia-2 rapid (rows labeled 'stockfish' are Maia)")
    else:
        evals = eval_positions({f: feats[f][0] for f in eval_fens}, depth=args.depth)
    batch = make_batch(examples, feats, evals)
    names = GOALS if batch.U.shape[1] == len(GOALS) else ["blend"]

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
                             "prior": dict(zip(names, np.exp(m["log_prior"]).round(3)))}

    st = fit_sticky(fit, fit_prior=args.fit_prior)
    logps["sticky"] = log_predict_sticky(test, st["beta"], st["log_prior"], st["h"])
    results["sticky"] = {**metrics(logps["sticky"], test), "beta": st["beta"], "h": st["h"],
                         "prior": dict(zip(names, np.exp(st["log_prior"]).round(3)))}
    dur = f"goals last ~{1 / st['h']:.1f} moves" if st["h"] > 0.01 else "no switching detected within the history window"
    print(f"sticky model: fitted switch rate h = {st['h']:.2f} ({dur})")
    if len(names) > 1:
        bf = fit_blend(fit)
        logps["blend-fit"] = log_predict_blend(test, bf["beta"], bf["w"])
        results["blend-fit"] = {**metrics(logps["blend-fit"], test), "beta": bf["beta"],
                                "w": dict(zip(names, bf["w"].round(3)))}
        print("control (fitted blend): weights", results["blend-fit"]["w"])
    if args.quality:
        # Goal picks the TYPE of move, Stockfish eval picks WHICH move (one extra number, beta_q).
        sq = fit_sticky(fit, fit_prior=args.fit_prior, quality=True)
        logps["sticky+q"] = log_predict_sticky(test, sq["beta"], sq["log_prior"], sq["h"], sq["beta_q"])
        results["sticky+q"] = {**metrics(logps["sticky+q"], test), "beta": sq["beta"], "h": sq["h"], "beta_q": sq["beta_q"]}
        bq = fit_blend(fit, quality=True)
        logps["blend+q"] = log_predict_blend(test, bq["beta"], bq["w"], bq["beta_q"])
        results["blend+q"] = {**metrics(logps["blend+q"], test), "beta": bq["beta"], "beta_q": bq["beta_q"],
                              "w": dict(zip(names, bq["w"].round(3)))}
        print(f"quality term: sticky+q h = {sq['h']:.2f}, beta = {sq['beta']:.2f}, beta_q = {sq['beta_q']:.2f}; "
              f"blend+q beta_q = {bq['beta_q']:.2f}, stockfish alone beta = {bl['beta']:.2f}")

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
        top1_off = "  n/a" if name == "stockfish" else fmt(off, 'top1')   # 0 by construction
        print(f"{name:10s} {fmt(off, 'nll'):>8s} {top1_off:>9s} {fmt(on, 'nll'):>7s} {fmt(on, 'top1'):>8s}")

    lp = {k: played_logp(v, test) for k, v in logps.items()}
    print()
    pairs = [("k=1", "k=0"), ("sticky", "k=0"), ("sticky", "stockfish")]
    if "sticky+q" in lp:
        pairs += [("sticky+q", "stockfish"), ("sticky+q", "blend+q")]
    for a, b in pairs:
        d, ci = bootstrap_diff(lp[a], lp[b], test.game)
        print(f"{a} vs {b}: mean log-lik gain {d:+.3f} nats/move, 95% CI by game {ci[0]:+.3f}..{ci[1]:+.3f}")

    # MAIN TEST: do goals add anything beyond search? Same scores, goal inferred vs. fixed blend.
    if "blend-fit" in lp:
        print("\nMAIN TEST  goals (sticky) vs fixed blend, same search; > 0 means goals help"
              + ("" if n_test else "   [IN-SAMPLE: not a real test]"))
        for label, sel in [("all moves", np.ones(len(test), bool)), ("off-engine moves", off_engine)]:
            if sel.any():
                d, ci = bootstrap_diff(lp["sticky"][sel], lp["blend-fit"][sel], test.game[sel])
                results.setdefault("main_test", {})[label] = {"gain": d, "ci": ci, "n": int(sel.sum())}
                print(f"  {label:17s} {d:+.3f} nats/move, 95% CI by game {ci[0]:+.3f}..{ci[1]:+.3f}  (n={sel.sum()})")

    # Per-move view: what did each model expect, and what was played?
    test_ex = [ex for ex in examples if ex.game_id in set(test_games.tolist())]
    print("\nmove-by-move (top prediction of each model; * = matches the played move)")
    post = np.exp(goal_posterior_sticky(test, st["beta"], st["log_prior"], st["h"]))
    rows = []
    for i, ex in enumerate(test_ex):
        board, moves = chess.Board(ex.fen), feats[ex.fen][0]
        san = lambda j: board.san(chess.Move.from_uci(moves[j]))
        tops = {name: san(int(np.argmax(logps[name][i]))) for name in ("stockfish", "k=0", "sticky")}
        played = san(moves.index(ex.move))
        goal = names[int(np.argmax(post[i]))]
        rows.append({"color": ex.color, "move_no": ex.move_number, "played": played,
                     **tops, "goal": goal, "goal_p": round(float(post[i].max()), 2)})
        marks = "  ".join(f"{n}={t}{'*' if t == played else ' '}" for n, t in tops.items())
        print(f"  {ex.color:5s} {ex.move_number:2d}  played {played:7s} {marks}   inferred goal: {goal} ({post[i].max():.2f})")

    with open(args.out, "w") as f:
        json.dump({"args": vars(args), "results": results, "moves": rows}, f, indent=2, default=float)
    print(f"\nsaved {args.out}")


if __name__ == "__main__":
    main()
