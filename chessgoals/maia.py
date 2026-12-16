"""Maia-2 move probabilities as a human-like alternative to Stockfish evals.

maia_positions returns, per fen, log P_maia(move) for the given legal moves (same order),
so it drops in wherever Stockfish evals are used: softmax(beta * logp) with beta = 1 is Maia itself.
Maia-2 conditions on the player's and opponent's rating, in 100-point bands from <1100 to >=2000.
"""
import json
from pathlib import Path

import chess
import numpy as np
import torch

from maia2 import inference, model as maia_model
from maia2.utils import mirror_move

_MODEL = None


def _load():
    global _MODEL
    if _MODEL is None:
        _MODEL = maia_model.from_pretrained(type="rapid", device="cpu", save_root="results/maia2_models")
        _MODEL.eval()
    return _MODEL


def maia_positions(positions, elos, cache_path="results/maia_cache.json", batch_size=256):
    """positions: {fen: [uci, ...]}; elos: {fen: rating} -> {fen: np.array of log-probs}."""
    all_moves_dict, elo_dict, _ = inference.prepare()
    band = {f: inference.map_to_category(elos.get(f) or 1000, elo_dict) for f in positions}
    key = lambda f: f"{band[f]}|{f}"
    cache_path = Path(cache_path)
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    todo = [f for f in positions if key(f) not in cache]
    if todo:
        m = _load()
        for s in range(0, len(todo), batch_size):
            chunk = todo[s:s + batch_size]
            boards, eself, legal = [], [], []
            for f in chunk:
                b, e, _, lm = inference.preprocessing(f, elos.get(f) or 1000, elos.get(f) or 1000,
                                                      elo_dict, all_moves_dict)
                boards.append(b); eself.append(e); legal.append(lm)
            e = torch.tensor(eself)
            with torch.no_grad():
                logits, _, _ = m(torch.stack(boards), e, e)   # opponent rating taken = player's
            logp = torch.log_softmax(logits.masked_fill(~torch.stack(legal).bool(), float("-inf")), -1)
            for f, row in zip(chunk, logp):
                black = f.split(" ")[1] == "b"
                out = []
                for u in positions[f]:
                    u2 = mirror_move(u) if black else u
                    j = all_moves_dict.get(u2)
                    out.append(float(row[j]) if j is not None else -20.0)   # move Maia never outputs
                cache[key(f)] = out
            print(f"  maia: {min(s + batch_size, len(todo))}/{len(todo)} positions", flush=True)
        cache_path.parent.mkdir(exist_ok=True, parents=True)
        cache_path.write_text(json.dumps(cache))
    return {f: np.array(cache[key(f)]) for f in positions}
