"""Check every memo model against the independent numpy implementation (Opera Game, no engine needed).

Random quality scores stand in for engine evals, so this runs in seconds.
"""
import jax.numpy as jnp
import numpy as np

from chessgoals import memo_model as mm
from chessgoals import model as npm
from chessgoals.data import build_examples, read_games
from chessgoals.features import GOALS, position_utilities
from chessgoals.model import LAPSE, make_batch

examples, _ = build_examples(read_games("data/opera_game.pgn"), skip_moves=5, k_max=5, time_control=None)
feats = {f: position_utilities(f) for e in examples for f in [e.fen] + [h for h, _ in e.history]}
rng = np.random.default_rng(0)
evals = {f: rng.normal(size=len(feats[f][0])) for f in feats}
b = make_batch(examples, feats, evals)
n, K, G = b.U.shape[-1], b.HU.shape[1], len(GOALS)
P = lambda a: jnp.asarray(np.pad(a, [(0, 0)] * (a.ndim - 1) + [(0, mm.NM - n)]), dtype=jnp.float64)

beta, bq, h, w = 1.7, 0.6, 0.3, np.array([0.2, 0.5, 0.3])
prior = np.array([0.5, 0.3, 0.2])
checks = {
    "sticky+q": (lambda i: mm.predict_goals(P(b.U[i]), P(b.E[i]), P(b.mask[i]), P(b.HU[i]), P(b.HE[i]),
                                            P(b.Hmask[i]), jnp.asarray(b.Hy[i]), jnp.asarray(prior),
                                            beta, bq, LAPSE, h, K),
                 npm.log_predict_sticky(b, beta, np.log(prior), h, bq)),
    "k=2":      (lambda i: mm.predict_goals(P(b.U[i]), P(b.E[i]), P(b.mask[i]), P(b.HU[i, -2:]), P(b.HE[i, -2:]),
                                            P(b.Hmask[i, -2:]), jnp.asarray(b.Hy[i, -2:]), jnp.asarray(prior),
                                            beta, 0.0, LAPSE, 0.0, 2),
                 npm.log_predict_goal(b, 2, beta, np.log(prior))),
    "blend+q":  (lambda i: mm.predict_blend(P(b.U[i]), jnp.asarray(w), P(b.E[i]), P(b.mask[i]), beta, bq, LAPSE),
                 npm.log_predict_blend(b, beta, w, bq)),
    "engine":   (lambda i: mm.predict_engine(P(b.E[i]), P(b.mask[i]), beta, LAPSE),
                 npm.log_predict_baseline(b, beta)),
}
for name, (memo_fn, ref) in checks.items():
    worst = max(float(np.abs(np.asarray(memo_fn(i))[:n] - np.exp(ref[i]))[b.mask[i]].max())
                for i in range(len(examples)))
    print(f"{name:9s} max |memo - numpy| over {len(examples)} positions: {worst:.1e}")
    assert worst < 1e-6
