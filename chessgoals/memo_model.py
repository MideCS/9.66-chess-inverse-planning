"""The inference + prediction steps written in memo (for the code checkoff).

Scores are precomputed in Python and passed in as lookup tables:
    U    (G, M)  goal utilities of the M (padded) legal moves in the current position
    mask (M,)    1 for real legal moves, 0 for padding
    hist (G,)    log P(previous k moves | goal), summed over the k moves
    prior (G,)   P(goal)
"""
import jax
import jax.numpy as jnp
from memo import memo

from .features import GOALS

G = jnp.arange(len(GOALS))
M = jnp.arange(256)          # padded move slots (max legal moves in chess is 218)


@jax.jit
def util(U, g, m):
    return U[g, m]

@jax.jit
def legal(mask, m):
    return mask[m]

@jax.jit
def at(v, g):
    return v[g]


@memo
def predict[m: M](U: ..., mask: ..., hist: ..., prior: ..., beta):
    observer: knows(m)
    observer: thinks[
        player: chooses(g in G, wpp=at(prior, g)),
        player: chooses(mv in M, wpp=legal(mask, mv) * exp(beta * util(U, g, mv))),
    ]
    observer: observes_event(wpp=exp(at(hist, player.g)))   # Bayes: weight goals by the history
    return observer[Pr[player.mv == m]]
