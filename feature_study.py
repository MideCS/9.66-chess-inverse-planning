"""Feature study: which move-level features make the three goals match hand labels,
and predict moves, with as few parts as possible? (Occam: backward ablation.)

Scores each config two ways, per game:
  agree  = share of moves where the goal the move itself points to (argmax over goals of
           P(move | goal)) matches the hand label in labels/hand_labels.txt
  nll    = in-sample error per move of the sticky goal model with a uniform goal prior
A feature is dropped only if that is harmless on both games (deciding on one game alone
overfit it: agreement on the other game fell from 74% to 57%).
"""
import json
import os
import sys

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import chess
import numpy as np
from scipy.special import softmax

from chessgoals.data import build_examples, read_games
from chessgoals.features import candidate_features, standardize
from chessgoals.model import fit_sticky, make_batch

GAMES = {"mide": "data/mide_game_2026-12-06.pgn", "opera": "data/opera_game.pgn"}
GOALS = ["attack", "defend", "position"]
SCALE = {"check": 1, "captures": 3, "captures_gain": 3, "threats": 3, "threat_gain": 3, "king_zone": 3,
         "restore": 3, "safety_gain": 3, "defends": 3, "king_safety": 3,
         "develop": 1, "castle": 1, "center": 2, "mobility": 5, "open_file": 1, "pawn_push": 1,
         "passed": 1, "quiet": 1, "loses": 3}


def tag(ex):
    return f"{ex.move_number}{'.' if ex.color == 'white' else '...'}{chess.Board(ex.fen).san(chess.Move.from_uci(ex.move))}"


def load():
    labels = {}
    for line in open("labels/hand_labels.txt", encoding="utf-8"):
        if line.strip() and not line.startswith("#"):
            g, mv, lab = line.split()[:3]
            labels[(g, mv)] = "ADP".index(lab)
    data = {}
    for g, pgn in GAMES.items():
        exs, _ = build_examples(read_games(pgn), time_control=None)
        fens = {e.fen for e in exs} | {f for e in exs for f, _ in e.history}
        feats = {}
        for f in fens:
            b = chess.Board(f)
            moves = sorted(b.legal_moves, key=lambda m: m.uci())
            rows = [candidate_features(b, m) for m in moves]
            feats[f] = ([m.uci() for m in moves], {k: np.array([r[k] for r in rows]) / SCALE[k] for k in SCALE})
        y = np.array([labels[(g, tag(e))] for e in exs])
        data[g] = (exs, feats, y)
    return data


def utils_for(config, feats):
    """config: {goal: {feature: weight}}, plus optional "shared": {feature: weight} added to every goal."""
    out = {}
    for f, (moves, F) in feats.items():
        U = []
        for goal in GOALS:
            u = sum(w * F[k] for k, w in {**config.get("shared", {}), **config[goal]}.items())
            U.append(u if np.ndim(u) else np.zeros(len(moves)))
        out[f] = (moves, standardize(np.array(U, dtype=float)))
    return out


def score(config, data):
    res = {}
    for g, (exs, feats, y) in data.items():
        utils = utils_for(config, feats)
        b = make_batch(exs, utils)
        st = fit_sticky(b, fit_prior=False)
        logits = np.where(b.mask[:, None, :], st["beta"] * b.U, -1e9)
        p = softmax(logits, axis=2)[np.arange(len(b)), :, b.y]          # (N, G) P(played | goal)
        read = p.argmax(axis=1)
        conf = np.zeros((3, 3), int)
        np.add.at(conf, (y, read), 1)
        res[g] = {"agree": float((read == y).mean()), "nll": st["nll"] / len(b), "h": st["h"],
                  "recall": (np.diag(conf) / conf.sum(1)).round(2).tolist(), "conf": conf.tolist()}
    return res


def show(name, r):
    m, o = r["mide"], r["opera"]
    print(f"{name:34s} mide agree {m['agree']:.0%} nll {m['nll']:.3f} recall A/D/P {m['recall']} | "
          f"opera agree {o['agree']:.0%} nll {o['nll']:.3f}", flush=True)


def drop(config, goal, feat):
    c = {k: dict(v) for k, v in config.items()}
    del c[goal][feat]
    return c


if __name__ == "__main__":
    data = load()
    OLD = {"shared": {"loses": 1.5},
           "attack": {"check": 1, "threats": 1, "captures": 1.5},
           "defend": {"castle": 0.5, "defends": 1, "king_safety": 1},
           "position": {"king_zone": 1, "develop": 1, "castle": 1, "center": 0.5, "mobility": 1, "open_file": 0.5, "passed": 2}}
    FULL = {"shared": {"loses": 1},
            "attack": {"check": 1, "captures_gain": 1, "threats": 1, "threat_gain": 1, "king_zone": 1},
            "defend": {"restore": 1, "safety_gain": 1, "defends": 1, "king_safety": 1},
            "position": {"develop": 1, "castle": 1, "center": 1, "mobility": 1, "open_file": 1, "pawn_push": 1, "passed": 1}}
    show("old 1-ply goals", score(OLD, data))
    show("full, without quiet", score(FULL, data))
    FULL["position"]["quiet"] = 1
    show("full candidate set (all weights 1)", score(FULL, data))
    # Greedy backward elimination on your game: a feature may go only if dropping it costs at
    # most 1 labeled move of agreement AND at most 0.005 nats/move of fit. Among those, drop
    # the one whose removal helps most. Repeat until none can go.
    cur, base = FULL, score(FULL, data)
    while True:
        best = None
        for goal in ["shared"] + GOALS:
            for feat in list(cur.get(goal, {})):
                if goal != "shared" and len(cur[goal]) == 1:
                    continue
                c = drop(cur, goal, feat); r = score(c, data)
                # must be harmless on BOTH games (one game alone overfits: see README)
                lost_moves = {g: (base[g]["agree"] - r[g]["agree"]) * len(data[g][2]) for g in data}
                lost_fit = {g: r[g]["nll"] - base[g]["nll"] for g in data}
                if max(lost_moves.values()) > 1.01 or max(lost_fit.values()) > 0.005:
                    continue
                cost = sum(lost_moves.values()) + sum(lost_fit.values()) / 0.005
                if best is None or cost < best[0]:
                    best = (cost, goal, feat, c, r)
        if best is None:
            break
        cost, goal, feat, cur, base = best
        show(f"  - drop {goal}.{feat}", base)
    print("\nminimal config:", json.dumps(cur))
    show("minimal", base)
    json.dump({"config": cur, "score": base}, open("results/feature_study.json", "w"), indent=1)
