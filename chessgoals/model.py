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

from .features import GOALS

NEG = -1e9

# Lapse rate: every model mixes a fixed 5% of "unexplained move" (uniform over legal
# moves) into its softmax, so a few moves no score accounts for (e.g. sacrifices)
# can't force beta toward 0. Fixed, not fitted; applied identically to every model.
LAPSE = 0.05


def with_lapse(log_p, mask, lapse):
    """log((1 - lapse) * p + lapse / n_legal), for log-probs over the last axis."""
    if lapse == 0:
        return log_p
    log_uniform = -np.log(mask.sum(axis=-1, keepdims=True))
    return np.logaddexp(np.log1p(-lapse) + log_p, np.log(lapse) + log_uniform)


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
    HE: np.ndarray | None = None     # (N, K, M) Stockfish evals in the history positions (--quality)

    def __len__(self):
        return len(self.y)

    def subset(self, idx):
        return Batch(*(None if v is None else v[idx] for v in
                       (self.U, self.mask, self.y, self.HU, self.Hmask, self.Hy, self.game, self.E, self.HE)))


def make_batch(examples, utils, evals=None):
    """examples: list of data.Example; utils: {fen: (moves, U (G, n))}; evals: {fen: array}."""
    K = len(examples[0].history)
    M = max(len(utils[f][0]) for ex in examples for f in [ex.fen] + [h for h, _ in ex.history])
    N = len(examples)
    G = utils[examples[0].fen][1].shape[0]
    U, mask, y = np.zeros((N, G, M)), np.zeros((N, M), bool), np.zeros(N, int)
    HU, Hmask, Hy = np.zeros((N, K, G, M)), np.zeros((N, K, M), bool), np.zeros((N, K), int)
    E = np.zeros((N, M)) if evals is not None else None
    # History evals only if every history position was evaluated (needed for the quality term).
    has_hist = evals is not None and all(f in evals for ex in examples for f, _ in ex.history)
    HE = np.zeros((N, K, M)) if has_hist else None

    def fill(fen, uci):
        moves, u = utils[fen]
        return u, len(moves), moves.index(uci)

    for i, ex in enumerate(examples):
        u, n, y[i] = fill(ex.fen, ex.move)
        U[i, :, :n], mask[i, :n] = u, True
        if E is not None:
            E[i, :n] = evals[ex.fen]
        for j, (fen, uci) in enumerate(ex.history):
            u, n, Hy[i, j] = fill(fen, uci)
            HU[i, j, :, :n], Hmask[i, j, :n] = u, True
            if HE is not None:
                HE[i, j, :n] = evals[fen]
    game = np.array([ex.game_id for ex in examples])
    return Batch(U, mask, y, HU, Hmask, Hy, game, E, HE)


# ---------- the model ----------

def log_move_given_goal(U, mask, beta, lapse=None, E=None, beta_q=0.0):
    """log P(move | goal) = log softmax(beta * U_goal + beta_q * eval) over legal moves, plus lapse.
    The optional quality term (Stockfish eval, same for every goal) lets the goal pick the TYPE of
    move and quality pick WHICH move of that type. (..., G, M)"""
    lapse = LAPSE if lapse is None else lapse
    z = beta * U if (E is None or beta_q == 0) else beta * U + beta_q * E[..., None, :]
    logits = np.where(mask[..., None, :], z, NEG)
    return with_lapse(logits - logsumexp(logits, axis=-1, keepdims=True), mask[..., None, :], lapse)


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


def log_predict_baseline(b, beta, lapse=None):
    lapse = LAPSE if lapse is None else lapse
    logits = np.where(b.mask, beta * b.E, NEG)
    logp = with_lapse(logits - logsumexp(logits, axis=1, keepdims=True), b.mask, lapse)
    return np.where(b.mask, logp, -np.inf)


# ---------- fitting (maximum likelihood) ----------

def _unpack(theta):
    beta = np.exp(theta[0])
    log_prior = np.log(softmax(np.concatenate([[0.0], theta[1:]])))
    return beta, log_prior


def played_logp(logp, b):
    return logp[np.arange(len(b)), b.y]


def fit_goal_model(b, k, fit_prior=True):
    G = b.U.shape[1]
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


# ---------- sticky goals: the goal can switch between moves ----------
# Before each of the player's moves the goal stays the same with probability 1 - h,
# or is redrawn from the prior with probability h. h = 0 is a fixed goal over all
# the history; h = 1 means history is ignored (same as k = 0). Expected goal
# duration is about 1 / h moves. Uses all available history moves.

def goal_posterior_sticky(b, beta, log_prior, h, beta_q=0.0):
    """log P(goal at the target move | all previous own moves), (N, G)."""
    ll = log_move_given_goal(b.HU, b.Hmask, beta, E=b.HE, beta_q=beta_q)                              # (N, K, G, M)
    played = np.take_along_axis(ll, b.Hy[:, :, None, None], axis=-1)[..., 0]   # (N, K, G)
    belief = np.broadcast_to(log_prior, played[:, 0].shape).copy()
    for j in range(played.shape[1]):                 # oldest to newest
        belief = belief + played[:, j]               # observe move j (Bayes)
        belief -= logsumexp(belief, axis=1, keepdims=True)
        # goal may switch before the next move: (1 - h) * belief + h * prior
        belief = np.logaddexp(np.log1p(-h) + belief, np.log(h) + log_prior)
    return belief


def log_predict_sticky(b, beta, log_prior, h, beta_q=0.0):
    post = goal_posterior_sticky(b, beta, log_prior, h, beta_q)
    ll = log_move_given_goal(b.U, b.mask, beta, E=b.E, beta_q=beta_q)
    return np.where(b.mask, logsumexp(post[:, :, None] + ll, axis=1), -np.inf)


def fit_sticky(b, fit_prior=True, quality=False):
    """Fit beta, the goal prior and the switch rate h by maximum likelihood.
    fit_prior=False holds the prior uniform (every goal equally likely a priori).
    quality=True also fits beta_q, the weight on the Stockfish eval shared by every goal."""
    G = b.U.shape[1]
    nq = 1 if quality else 0
    def unpack(theta):
        prior = theta[1:G] if fit_prior else np.zeros(G - 1)
        beta, lp = _unpack(np.concatenate([[theta[0]], prior]))
        i = G if fit_prior else 1
        bq = float(np.exp(theta[i + 1])) if quality else 0.0
        return beta, lp, 1 / (1 + np.exp(-theta[i])), bq
    nll = lambda t: -played_logp(log_predict_sticky(b, *unpack(t)), b).sum()
    n = (G if fit_prior else 1) + 1 + nq
    res = minimize(nll, np.zeros(n), method="L-BFGS-B",
                   bounds=[(-5, 5)] + [(-8, 8)] * (n - 2 - nq) + [(-9, 9)] + [(-6, 4)] * nq)
    beta, lp, h, bq = unpack(res.x)
    return {"beta": beta, "log_prior": lp, "h": float(h), "beta_q": bq, "nll": res.fun}


# ---------- control: one fixed blend of the goals, nothing to infer ----------
# Uses exactly the same per-goal scores as the goal models, but combines them into ONE
# utility, sum_g w_g * U_g, with weights w fitted once for all moves. Same scores, about
# the same number of fitted numbers (beta + 3 weights vs beta + 3 prior + h); the only
# difference is structure: a fixed mix of wants vs. a goal that is inferred and can switch.

def log_predict_blend(b, beta, w, beta_q=0.0):
    U = np.einsum("g,ngm->nm", w, b.U)
    z = beta * U if beta_q == 0 else beta * U + beta_q * b.E
    logits = np.where(b.mask, z, NEG)
    logp = with_lapse(logits - logsumexp(logits, axis=1, keepdims=True), b.mask, LAPSE)
    return np.where(b.mask, logp, -np.inf)


def fit_blend(b, quality=False):
    G = b.U.shape[1]
    def unpack(theta):
        return (np.exp(theta[0]), softmax(np.concatenate([[0.0], theta[1:G]])),
                float(np.exp(theta[G])) if quality else 0.0)
    nll = lambda t: -played_logp(log_predict_blend(b, *unpack(t)), b).sum()
    res = minimize(nll, np.zeros(G + quality), method="L-BFGS-B",
                   bounds=[(-5, 5)] + [(-8, 8)] * (G - 1) + [(-6, 4)] * quality)
    beta, w, bq = unpack(res.x)
    return {"beta": beta, "w": w, "beta_q": bq, "nll": res.fun}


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
