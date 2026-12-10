"""Goal-inference model, Stockfish-softmax baseline, fitting and metrics (numpy).

Arrays are padded to the largest number of legal moves so everything is vectorized:
    U     (N, G, M)     goal utilities of each legal move in the target position
    mask  (N, M)        True where a move slot is a real legal move
    y     (N,)          index of the move actually played
    HU    (N, K, G, M)  utilities in the player's K previous positions (oldest first)
    Hmask (N, K, M), Hy (N, K)
    E     (N, M)        Stockfish evals (pawns) for the baseline
"""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax

from .features import GOALS, goal_utilities

NEG = -1e9


@dataclass
class Batch:
    U: np.ndarray
    mask: np.ndarray
    y: np.ndarray
    HU: np.ndarray
    Hmask: np.ndarray
    Hy: np.ndarray
    game: np.ndarray
    E: np.ndarray | None = None

    def __len__(self):
        return len(self.y)

    def subset(self, idx):
        return Batch(*(None if v is None else v[idx] for v in
                       (self.U, self.mask, self.y, self.HU, self.Hmask, self.Hy, self.game, self.E)))


def make_batch(examples, feats, evals=None):
    """examples: list of data.Example; feats: {fen: (moves, F)}; evals: {fen: array}."""
    K = len(examples[0].history)
    M = max(len(feats[f][0]) for ex in examples for f in [ex.fen] + [h for h, _ in ex.history])
    N, G = len(examples), len(GOALS)
    U, mask, y = np.zeros((N, G, M)), np.zeros((N, M), bool), np.zeros(N, int)
    HU, Hmask, Hy = np.zeros((N, K, G, M)), np.zeros((N, K, M), bool), np.zeros((N, K), int)
    E = np.zeros((N, M)) if evals is not None else None

    def fill(fen, uci):
        moves, F = feats[fen]
        return goal_utilities(F), len(moves), moves.index(uci)

    for i, ex in enumerate(examples):
        u, n, y[i] = fill(ex.fen, ex.move)
        U[i, :, :n], mask[i, :n] = u, True
        if E is not None:
            E[i, :n] = evals[ex.fen]
        for j, (fen, uci) in enumerate(ex.history):
            u, n, Hy[i, j] = fill(fen, uci)
            HU[i, j, :, :n], Hmask[i, j, :n] = u, True
    game = np.array([ex.game_id for ex in examples])
    return Batch(U, mask, y, HU, Hmask, Hy, game, E)


# ---------- the model ----------

def log_move_given_goal(U, mask, beta):
    """log P(move | goal) = log softmax(beta * U_goal) over legal moves. (..., G, M)"""
    logits = np.where(mask[..., None, :], beta * U, NEG)
    return logits - logsumexp(logits, axis=-1, keepdims=True)


def goal_posterior(b, k, beta, log_prior):
    """log P(goal | last k own moves) for each example, (N, G)."""
    lp = np.broadcast_to(log_prior, (len(b), len(log_prior))).copy()
    if k > 0:
        ll = log_move_given_goal(b.HU[:, -k:], b.Hmask[:, -k:], beta)          # (N, k, G, M)
        played = np.take_along_axis(ll, b.Hy[:, -k:, None, None], axis=-1)[..., 0]  # (N, k, G)
        lp += played.sum(axis=1)       # goal assumed fixed over the k moves
    return lp - logsumexp(lp, axis=1, keepdims=True)


def log_predict_goal(b, k, beta, log_prior):
    """log P(next move) = log sum_g P(g | history) P(move | g), (N, M)."""
    post = goal_posterior(b, k, beta, log_prior)                       # (N, G)
    ll = log_move_given_goal(b.U, b.mask, beta)                        # (N, G, M)
    out = logsumexp(post[:, :, None] + ll, axis=1)
    return np.where(b.mask, out, -np.inf)


def log_predict_baseline(b, beta):
    logits = np.where(b.mask, beta * b.E, NEG)
    return np.where(b.mask, logits - logsumexp(logits, axis=1, keepdims=True), -np.inf)


# ---------- fitting (maximum likelihood) ----------

def _unpack(theta):
    beta = np.exp(theta[0])
    log_prior = np.log(softmax(np.concatenate([[0.0], theta[1:]])))
    return beta, log_prior


def played_logp(logp, b):
    return logp[np.arange(len(b)), b.y]


def fit_goal_model(b, k, fit_prior=True):
    G = len(GOALS)
    def nll(theta):
        if not fit_prior:
            theta = np.concatenate([theta, np.zeros(G - 1)])
        beta, lp = _unpack(theta)
        return -played_logp(log_predict_goal(b, k, beta, lp), b).sum()
    x0 = np.zeros(G if fit_prior else 1)
    res = minimize(nll, x0, method="L-BFGS-B", bounds=[(-5, 5)] + [(-8, 8)] * (len(x0) - 1))
    theta = res.x if fit_prior else np.concatenate([res.x, np.zeros(G - 1)])
    beta, lp = _unpack(theta)
    return {"beta": beta, "log_prior": lp, "nll": res.fun}


def fit_baseline(b):
    nll = lambda t: -played_logp(log_predict_baseline(b, np.exp(t[0])), b).sum()
    res = minimize(nll, [0.0], method="L-BFGS-B", bounds=[(-6, 4)])
    return {"beta": float(np.exp(res.x[0])), "nll": res.fun}


# ---------- evaluation ----------

def metrics(logp, b):
    lp = played_logp(logp, b)
    # Rank of the played move; ties split evenly (expected rank under random tie-breaking),
    # so a flat model gets chance-level accuracy rather than credit for every tie.
    higher = (logp > lp[:, None]).sum(axis=1)
    tied = (logp == lp[:, None]).sum(axis=1)          # includes the played move itself
    def topn(n):  # P(played move lands in the top n) under random tie-breaking
        return np.clip((n - higher) / tied, 0, 1)
    return {"nll": float(-lp.mean()), "top1": float(topn(1).mean()),
            "top3": float(topn(3).mean()), "n": len(b)}


def uniform_logp(b):
    n = b.mask.sum(axis=1, keepdims=True)
    return np.where(b.mask, -np.log(n), -np.inf)


def bootstrap_diff(lp_a, lp_b, game, n_boot=2000, seed=0):
    """Mean per-move log-lik difference (a - b) with a 95% CI, resampling whole games."""
    rng = np.random.default_rng(seed)
    games = np.unique(game)
    per_game = {g: (lp_a - lp_b)[game == g] for g in games}
    if len(games) < 2:
        return float((lp_a - lp_b).mean()), (np.nan, np.nan)
    boots = []
    for _ in range(n_boot):
        pick = rng.choice(games, len(games))
        boots.append(np.concatenate([per_game[g] for g in pick]).mean())
    return float((lp_a - lp_b).mean()), tuple(np.percentile(boots, [2.5, 97.5]))
