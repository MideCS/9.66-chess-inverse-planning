"""Every model of the project written in memo (the PPL). These programs produce the results.

The world, per example (precomputed in Python and passed in as lookup tables):
    U   (G, M)     each goal's score for each move slot in the target position
    E   (M,)       move quality in the target position (Stockfish eval or Maia log-prob)
    ok  (M,)       1 for a real legal move, 0 for padding
    HU  (K, G, M), HE (K, M), Hok (K, M), Hy (K,)   the same for the player's K previous
                   positions (oldest first) and the index of the move played in each
    prior (G,)     P(goal) before any evidence

The player (inside the observer's head) holds one goal, sometimes lapses into a random
legal move, and otherwise picks a move by a softmax of beta * U_goal + bq * quality.
Before each move the goal stays with probability 1 - h, or is redrawn from the prior with
probability h. The observer watches the previous moves one at a time (Bayes' rule, the
number game with switching) and predicts the next move.

The helper functions below are table lookups. `logit` also subtracts each row's maximum
before exp, which leaves the softmax unchanged and keeps exp from overflowing.
"""
import jax
import jax.numpy as jnp
from memo import memo

jax.config.update("jax_enable_x64", True)

NG = 3                       # attack, defend, position
NM = 64                      # padded move slots (the largest position in the data has 61)
G = jnp.arange(NG)
M = jnp.arange(NM)
B = jnp.arange(2)            # a yes/no choice (lapse, switch)


# ---------- lookups (array indexing only) ----------

@jax.jit
def at(v, i):
    return v[i]

@jax.jit
def at2(v, i, j):
    return v[i, j]

@jax.jit
def is_played(Hy, t, m):
    return Hy[t] == m

@jax.jit
def logit(U, E, ok, g, m, beta, bq):
    """beta * U[g, m] + bq * E[m], minus its max over legal moves (softmax unchanged)."""
    z = beta * U + bq * E[None, :]
    z = jnp.where(ok[None, :] > 0, z, -jnp.inf)
    return (z - z.max(axis=1, keepdims=True))[g, m]

@jax.jit
def hlogit(HU, HE, Hok, t, g, m, beta, bq):
    return logit(HU[t], HE[t], Hok[t], g, m, beta, bq)

@jax.jit
def blend_logit(U, w, E, ok, m, beta, bq):
    z = beta * (w @ U) + bq * E
    z = jnp.where(ok > 0, z, -jnp.inf)
    return (z - z.max())[m]

@jax.jit
def engine_logit(E, ok, m, beta):
    z = jnp.where(ok > 0, beta * E, -jnp.inf)
    return (z - z.max())[m]


# ---------- inference: what goal does the player hold? ----------

@memo
def belief[g2: G](HU: ..., HE: ..., Hok: ..., Hy: ..., prior: ..., beta, bq, lapse, h, t):
    """P(goal at the move after history move t | history moves 0..t). Recursive in t."""
    obs: knows(g2)
    obs: thinks[
        # goal while making history move t: the prior at the start, else the belief so far
        player: chooses(g in G, wpp=at(prior, g) if t == 0 else
                        belief[g](HU, HE, Hok, Hy, prior, beta, bq, lapse, h, t - 1)),
        player: chooses(lapsed in B, wpp=lapse if lapsed == 1 else 1 - lapse),
        player: chooses(mv in M, wpp=at2(Hok, t, mv) * (1 if lapsed == 1 else
                                     exp(hlogit(HU, HE, Hok, t, g, mv, beta, bq)))),
        # before the next move the goal may switch
        player: chooses(switch in B, wpp=h if switch == 1 else 1 - h),
        player: chooses(g_next in G, wpp=at(prior, g_next) if switch == 1 else g_next == g),
    ]
    obs: observes_event(wpp=is_played(Hy, t, player.mv))     # the move actually played
    return obs[Pr[player.g_next == g2]]


# ---------- prediction: the next move ----------

@memo
def predict_goals[m: M](U: ..., E: ..., ok: ..., HU: ..., HE: ..., Hok: ..., Hy: ...,
                        prior: ..., beta, bq, lapse, h, K):
    """P(next move) = sum_g P(g | last K moves) P(move | g)  (posterior predictive)."""
    obs: knows(m)
    obs: thinks[
        player: chooses(g in G, wpp=at(prior, g) if K == 0 else
                        belief[g](HU, HE, Hok, Hy, prior, beta, bq, lapse, h, K - 1)),
        player: chooses(lapsed in B, wpp=lapse if lapsed == 1 else 1 - lapse),
        player: chooses(mv in M, wpp=at(ok, mv) * (1 if lapsed == 1 else
                                     exp(logit(U, E, ok, g, mv, beta, bq)))),
    ]
    return obs[Pr[player.mv == m]]


@memo
def predict_blend[m: M](U: ..., w: ..., E: ..., ok: ..., beta, bq, lapse):
    """Control: one fixed mix of the goal scores, nothing inferred from history."""
    obs: knows(m)
    obs: thinks[
        player: chooses(lapsed in B, wpp=lapse if lapsed == 1 else 1 - lapse),
        player: chooses(mv in M, wpp=at(ok, mv) * (1 if lapsed == 1 else
                                     exp(blend_logit(U, w, E, ok, mv, beta, bq)))),
    ]
    return obs[Pr[player.mv == m]]


@memo
def predict_engine[m: M](E: ..., ok: ..., beta, lapse):
    """Baseline: softmax of move quality alone (beta = 0 gives the uniform model)."""
    obs: knows(m)
    obs: thinks[
        player: chooses(lapsed in B, wpp=lapse if lapsed == 1 else 1 - lapse),
        player: chooses(mv in M, wpp=at(ok, mv) * (1 if lapsed == 1 else exp(engine_logit(E, ok, mv, beta)))),
    ]
    return obs[Pr[player.mv == m]]
