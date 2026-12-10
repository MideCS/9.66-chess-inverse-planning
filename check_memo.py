"""Check that the memo version of inference + prediction matches the numpy model."""
import jax.numpy as jnp
import numpy as np

from chessgoals.data import build_examples, read_games
from chessgoals.features import GOALS, position_utilities
from chessgoals.memo_model import predict
from chessgoals.model import LAPSE, log_move_given_goal, log_predict_goal, make_batch

examples, _ = build_examples(read_games("data/opera_game.pgn"), time_control=None)
feats = {f: position_utilities(f) for e in examples for f in [e.fen] + [h for h, _ in e.history]}
b = make_batch(examples, feats)
beta, k, prior = 3.0, 2, np.full(len(GOALS), 1 / len(GOALS))
ref = np.exp(log_predict_goal(b, k, beta, np.log(prior)))

worst, Mx = 0.0, b.U.shape[2]
for i in range(len(examples)):
    ll = log_move_given_goal(b.HU[i, -k:], b.Hmask[i, -k:], beta)
    hist = np.take_along_axis(ll, b.Hy[i, -k:, None, None], -1)[..., 0].sum(0)
    U, mask = np.zeros((len(GOALS), 256)), np.zeros(256)
    U[:, :Mx], mask[:Mx] = b.U[i], b.mask[i]
    out = np.array(predict(jnp.array(U), jnp.array(mask), jnp.array(hist), jnp.array(prior), beta, LAPSE))
    worst = max(worst, float(np.abs(out[:Mx] - ref[i]).max()))
print(f"max |memo - numpy| over {len(examples)} positions: {worst:.2e}")
assert worst < 1e-4
