"""Export one game's model internals as JSON for the move-by-move viewer.

    python export_viewer.py --pgn data/mide_game_2026-12-06.pgn --label "Mide, rapid 2026-12-06" --out viewer/mide.json

Fits on the game itself (in-sample, like the single-game pilots), then records for every
target move: the board, the move played, the goal belief after each previous own move
(prior -> evidence -> belief, the number-game step), and each model's top predictions.
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import json
from pathlib import Path

import chess
import numpy as np
from scipy.special import logsumexp

from chessgoals.data import build_examples, read_games
from chessgoals.engine import eval_positions
from chessgoals.features import GOALS
from chessgoals.model import (fit_baseline, fit_blend, fit_sticky, log_move_given_goal,
                              log_predict_baseline, log_predict_blend, log_predict_sticky, make_batch)
from chessgoals.features import position_utilities


def san(fen, uci):
    b = chess.Board(fen)
    return b.san(chess.Move.from_uci(uci))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pgn", required=True)
    p.add_argument("--label", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--anonymize", action="store_true", help="replace player names with White/Black")
    p.add_argument("--fit-prior", action="store_true", help="fit the goal prior instead of holding it uniform")
    p.add_argument("--quality", action="store_true",
                   help="goal model and blend also use the Stockfish eval (goal picks the type, eval picks the move)")
    args = p.parse_args()

    games = read_games(args.pgn)
    examples, _ = build_examples(games, time_control=None)
    fens = sorted({ex.fen for ex in examples} | {f for ex in examples for f, _ in ex.history})
    utils = {f: position_utilities(f) for f in fens}
    eval_fens = fens if args.quality else [ex.fen for ex in examples]
    evals = eval_positions({f: utils[f][0] for f in eval_fens})
    b = make_batch(examples, utils, evals)

    st = fit_sticky(b, fit_prior=args.fit_prior, quality=args.quality)
    bf, bl = fit_blend(b, quality=args.quality), fit_baseline(b)
    beta, log_prior, h, bq = st["beta"], st["log_prior"], st["h"], st["beta_q"]
    preds = {"goals": log_predict_sticky(b, beta, log_prior, h, bq),
             "blend": log_predict_blend(b, bf["beta"], bf["w"], bf["beta_q"]),
             "stockfish": log_predict_baseline(b, bl["beta"])}

    # Belief trajectory through the history, exactly as goal_posterior_sticky computes it.
    ll = log_move_given_goal(b.HU, b.Hmask, beta, E=b.HE, beta_q=bq)
    played = np.take_along_axis(ll, b.Hy[:, :, None, None], axis=-1)[..., 0]     # (N, K, G)
    # What the move itself says about the goal (it only enters the belief for later moves).
    ll_now = log_move_given_goal(b.U, b.mask, beta, E=b.E, beta_q=bq)
    own = np.take_along_axis(ll_now, b.y[:, None, None], axis=-1)[..., 0]          # (N, G)
    own = np.exp(own - logsumexp(own, axis=1, keepdims=True))

    g = games[0].headers
    names = {"white": "White" if args.anonymize else g.get("White", "White"),
             "black": "Black" if args.anonymize else g.get("Black", "Black")}
    moves_out = []
    for i, ex in enumerate(examples):
        belief, steps = log_prior.copy(), []
        for j, (fen, uci) in enumerate(ex.history):
            evidence = played[i, j] - logsumexp(played[i, j])                  # normalized over goals
            belief = belief + played[i, j]
            belief -= logsumexp(belief)
            steps.append({"san": san(fen, uci), "uci": uci, "fen": fen,
                          "evidence": np.exp(evidence).round(3).tolist(),
                          "belief": np.exp(belief).round(3).tolist()})
            belief = np.logaddexp(np.log1p(-h) + belief, np.log(h) + log_prior)
        n = int(b.mask[i].sum())
        moves = utils[ex.fen][0]
        tops = {}
        for name, lp in preds.items():
            order = np.argsort(-lp[i, :n])[:5]
            tops[name] = [{"san": san(ex.fen, moves[k]), "uci": moves[k], "p": round(float(np.exp(lp[i, k])), 3)}
                          for k in order]
            # how many other legal moves score exactly as high as the top guess (arrow is arbitrary then)
            tops[name + "_ties"] = int((np.abs(lp[i, :n] - lp[i, order[0]]) < 1e-9).sum() - 1)
        y = int(b.y[i])
        ev = b.E[i, :n]
        moves_out.append({
            "color": ex.color, "move_number": ex.move_number, "fen": ex.fen,
            "played": {"san": san(ex.fen, ex.move), "uci": ex.move},
            "p_played": {name: round(float(np.exp(lp[i, y])), 3) for name, lp in preds.items()},
            "eval_played": round(float(ev[y]), 2), "eval_best": round(float(ev.max()), 2),
            "engine_choice": bool(ev[y] >= ev.max() - 1e-6),
            "history": steps,
            "belief_now": np.exp(belief).round(3).tolist(),
            "evidence_now": own[i].round(3).tolist(),
            "top": tops, "n_legal": n,
        })

    moves_out.sort(key=lambda m: (m["move_number"], m["color"] != "white"))
    out = {"label": args.label, "players": names,
           "result": g.get("Result", "*"), "goals": GOALS,
           "quality": bool(args.quality),
           "fitted": {"beta": round(beta, 2), "h": round(h, 2), "beta_q": round(bq, 2),
                      "prior": np.exp(log_prior).round(3).tolist(),
                      "blend_w": bf["w"].round(3).tolist()},
           "moves": moves_out}
    Path(args.out).parent.mkdir(exist_ok=True, parents=True)
    Path(args.out).write_text(json.dumps(out))
    print(f"wrote {args.out}: {len(moves_out)} moves")


if __name__ == "__main__":
    main()
