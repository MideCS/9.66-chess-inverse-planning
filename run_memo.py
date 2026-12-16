"""Held-out test with every model run in memo (chessgoals/memo_model.py).

Same moves, split and scores as pilot_real.py. Each model's parameters are fitted by
maximum likelihood THROUGH the memo program (JAX gradients of its predictions), and the
test numbers come from memo. The numpy model (chessgoals/model.py) is kept only as an
independent check: at the end it re-scores the test moves with the memo-fitted parameters
and the two must agree.

    python run_memo.py --pgn data/mide_candidates.pgn --player JoshisMide --test-frac 0.3 \
        --min-clock 30 --kmax 10 --quality-source stockfish --out results/memo_heldout_stockfish.json
"""
import argparse
import json
import time

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize

from chessgoals import memo_model as mm
from chessgoals import model as npm
from chessgoals.data import build_examples, read_games
from chessgoals.features import GOALS, position_utilities
from chessgoals.model import LAPSE, bootstrap_diff, make_batch, metrics

NG = len(GOALS)


def pad(b):
    """Pad the move axis to memo's fixed 64 slots; arrays as JAX float64."""
    extra = mm.NM - b.U.shape[-1]
    assert extra >= 0, "a position has more legal moves than memo_model.NM"
    p = lambda a: np.pad(a, [(0, 0)] * (a.ndim - 1) + [(0, extra)])
    f = lambda a: jnp.asarray(p(a), dtype=jnp.float64)
    return dict(U=f(b.U), E=f(b.E), ok=f(b.mask), HU=f(b.HU), HE=f(b.HE), Hok=f(b.Hmask),
                Hy=jnp.asarray(b.Hy), y=jnp.asarray(b.y))


def softmax0(x):
    return jax.nn.softmax(jnp.concatenate([jnp.zeros(1), x]))


# ---------- one function per model: parameters -> P(each move), via memo ----------

def goals_probs(d, K, theta, fit_prior, sticky, quality):
    """K = history moves used (the last K); sticky: h fitted (else h = 0, goal fixed over K)."""
    i = 1
    beta = jnp.exp(theta[0])
    prior = softmax0(theta[i:i + NG - 1]) if fit_prior else jnp.ones(NG) / NG
    i += NG - 1 if fit_prior else 0
    h = jax.nn.sigmoid(theta[i]) if sticky else 0.0
    i += 1 if sticky else 0
    bq = jnp.exp(theta[i]) if quality else 0.0
    sl = slice(d["HU"].shape[1] - K, None)
    f = lambda U, E, ok, HU, HE, Hok, Hy: mm.predict_goals(
        U, E, ok, HU[sl], HE[sl], Hok[sl], Hy[sl], prior, beta, bq, LAPSE, h, K)
    return jax.vmap(f)(d["U"], d["E"], d["ok"], d["HU"], d["HE"], d["Hok"], d["Hy"])


def blend_probs(d, theta, quality):
    beta, w = jnp.exp(theta[0]), softmax0(theta[1:NG])
    bq = jnp.exp(theta[NG]) if quality else 0.0
    f = lambda U, E, ok: mm.predict_blend(U, w, E, ok, beta, bq, LAPSE)
    return jax.vmap(f)(d["U"], d["E"], d["ok"])


def engine_probs(d, theta):
    f = lambda E, ok: mm.predict_engine(E, ok, jnp.exp(theta[0]), LAPSE)
    return jax.vmap(f)(d["E"], d["ok"])


def fit(probs_fn, d, x0, bounds, label):
    """Maximum likelihood with L-BFGS-B, gradients taken through the memo program."""
    def nll(theta):
        p = probs_fn(d, theta)
        return -jnp.log(p[jnp.arange(p.shape[0]), d["y"]]).sum()
    vg = jax.jit(jax.value_and_grad(nll))
    t0 = time.time()
    res = minimize(lambda t: tuple(np.asarray(v, dtype=float) for v in vg(jnp.asarray(t))),
                   np.asarray(x0, float), jac=True, method="L-BFGS-B", bounds=bounds)
    print(f"  fitted {label:9s} in {time.time() - t0:5.1f}s  train NLL/move {res.fun / len(d['y']):.3f}", flush=True)
    return res.x


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pgn", default="data/mide_candidates.pgn")
    p.add_argument("--player", default=None)
    p.add_argument("--skip", type=int, default=5)
    p.add_argument("--kmax", type=int, default=10)
    p.add_argument("--min-clock", type=float, default=30)
    p.add_argument("--max-positions", type=int, default=1000)
    p.add_argument("--test-frac", type=float, default=0.3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--depth", type=int, default=10)
    p.add_argument("--quality-source", choices=["stockfish", "maia"], default="stockfish")
    p.add_argument("--out", default="results/memo_heldout.json")
    args = p.parse_args()

    # ----- data: identical to pilot_real.py -----
    games = read_games(args.pgn)
    examples, tc = build_examples(games, args.player, args.skip, args.kmax, args.min_clock)
    rng = np.random.default_rng(args.seed)
    if len(examples) > args.max_positions:
        examples = [examples[i] for i in sorted(rng.choice(len(examples), args.max_positions, replace=False))]
    fens = {ex.fen for ex in examples} | {f for ex in examples for f, _ in ex.history}
    feats = {f: position_utilities(f) for f in fens}
    if args.quality_source == "maia":
        from chessgoals.maia import maia_positions
        elos = {ex.fen: ex.elo for ex in examples}
        for ex in examples:
            for f, _ in ex.history:
                elos.setdefault(f, ex.elo)
        evals = maia_positions({f: feats[f][0] for f in fens}, elos)
    else:
        from chessgoals.engine import eval_positions
        evals = eval_positions({f: feats[f][0] for f in fens}, depth=args.depth)
    batch = make_batch(examples, feats, evals)
    game_ids = np.unique(batch.game)
    n_test = int(round(args.test_frac * len(game_ids)))
    test_games = rng.choice(game_ids, n_test, replace=False)
    fit_games = np.setdiff1d(game_ids, test_games)
    fb, tb = batch.subset(np.isin(batch.game, fit_games)), batch.subset(np.isin(batch.game, test_games))
    F, T = pad(fb), pad(tb)
    eng = "Maia-2" if args.quality_source == "maia" else "Stockfish"
    print(f"memo run, quality source {eng}: fit on {len(fb)} moves / {len(fit_games)} games, "
          f"test on {len(tb)} moves / {len(test_games)} games", flush=True)

    # ----- fit every model through memo -----
    G1 = NG - 1
    specs = {}   # name -> (probs_fn(d, theta), theta, numpy re-scoring fn(theta))
    th = fit(engine_probs, F, [0.0], [(-6, 4)], "engine")
    specs["engine"] = (engine_probs, th, lambda t: npm.log_predict_baseline(tb, np.exp(t[0])))
    for k in range(args.kmax + 1):
        fn = lambda d, t, k=k: goals_probs(d, k, t, fit_prior=True, sticky=False, quality=False)
        th = fit(fn, F, np.zeros(NG), [(-5, 5)] + [(-8, 8)] * G1, f"k={k}")
        specs[f"k={k}"] = (fn, th, lambda t, k=k: npm.log_predict_goal(
            tb, k, np.exp(t[0]), np.log(np.asarray(softmax0(jnp.asarray(t[1:]))))))
    K = args.kmax
    fn = lambda d, t: goals_probs(d, K, t, fit_prior=False, sticky=True, quality=False)
    th = fit(fn, F, [0.0, 0.0], [(-5, 5), (-9, 9)], "sticky")
    specs["sticky"] = (fn, th, lambda t: npm.log_predict_sticky(
        tb, np.exp(t[0]), np.log(np.ones(NG) / NG), 1 / (1 + np.exp(-t[1]))))
    fn = lambda d, t: goals_probs(d, K, t, fit_prior=False, sticky=True, quality=True)
    th = fit(fn, F, [0.0, 0.0, 0.0], [(-5, 5), (-9, 9), (-6, 4)], "sticky+q")
    specs["sticky+q"] = (fn, th, lambda t: npm.log_predict_sticky(
        tb, np.exp(t[0]), np.log(np.ones(NG) / NG), 1 / (1 + np.exp(-t[1])), np.exp(t[2])))
    fn = lambda d, t: blend_probs(d, t, quality=False)
    th = fit(fn, F, np.zeros(NG), [(-5, 5)] + [(-8, 8)] * G1, "blend")
    specs["blend"] = (fn, th, lambda t: npm.log_predict_blend(
        tb, np.exp(t[0]), np.asarray(softmax0(jnp.asarray(t[1:NG])))))
    fn = lambda d, t: blend_probs(d, t, quality=True)
    th = fit(fn, F, np.zeros(NG + 1), [(-5, 5)] + [(-8, 8)] * G1 + [(-6, 4)], "blend+q")
    specs["blend+q"] = (fn, th, lambda t: npm.log_predict_blend(
        tb, np.exp(t[0]), np.asarray(softmax0(jnp.asarray(t[1:NG]))), np.exp(t[NG])))

    # ----- score the test games with memo -----
    n = tb.U.shape[-1]
    logps = {"uniform": np.log(np.asarray(engine_probs(T, jnp.asarray([-np.inf])))[:, :n])}
    worst = 0.0
    for name, (fn, th, np_fn) in specs.items():
        pr = np.asarray(fn(T, jnp.asarray(th)))[:, :n]
        logps[name] = np.where(tb.mask, np.log(np.where(tb.mask, pr, 1.0)), -np.inf)
        ref = np_fn(th)                                       # independent numpy check
        worst = max(worst, float(np.abs(np.exp(logps[name]) - np.exp(ref))[tb.mask].max()))
    print(f"check: largest |memo - numpy| probability over all test moves and models = {worst:.1e}")

    params = {}
    for name, (_, th, _) in specs.items():
        params[name] = {"beta": float(np.exp(th[0]))}
        if name in ("sticky", "sticky+q"):
            params[name]["h"] = float(1 / (1 + np.exp(-th[1])))
        if name == "sticky+q":
            params[name]["beta_q"] = float(np.exp(th[2]))
        if name.startswith("blend"):
            params[name]["w"] = dict(zip(GOALS, np.asarray(softmax0(jnp.asarray(th[1:NG]))).round(3).tolist()))
        if name == "blend+q":
            params[name]["beta_q"] = float(np.exp(th[NG]))
    print("fitted:", json.dumps({k: v for k, v in params.items() if not k.startswith("k=")}, default=float))

    results = {name: metrics(lp, tb) for name, lp in logps.items()}
    played_eval = tb.E[np.arange(len(tb)), tb.y]
    off = played_eval < np.where(tb.mask, tb.E, -np.inf).max(axis=1) - 1e-6
    print(f"\n{'model':10s} {'NLL/move':>9s} {'top1':>6s} {'top3':>6s}   {'NLL off-engine':>14s} (n={off.sum()})")
    for name, lp in logps.items():
        r = results[name]
        r["off_engine"] = metrics(lp[off], tb.subset(off))
        print(f"{name:10s} {r['nll']:9.3f} {r['top1']:6.2f} {r['top3']:6.2f}   {r['off_engine']['nll']:14.3f}")

    lp = {k: v[np.arange(len(tb)), tb.y] for k, v in logps.items()}
    print()
    comparisons = {}
    for a, b, sel in [("sticky", "engine", None), ("sticky+q", "engine", None), ("sticky", "k=0", None),
                      ("sticky", "blend", None), ("sticky", "blend", off), ("sticky+q", "blend+q", None)]:
        s = np.ones(len(tb), bool) if sel is None else sel
        dlt, ci = bootstrap_diff(lp[a][s], lp[b][s], tb.game[s])
        label = f"{a} vs {b}" + (" (off-engine)" if sel is not None else "")
        comparisons[label] = {"gain": dlt, "ci": ci}
        print(f"{label:32s} {dlt:+.3f} nats/move, 95% CI by game {ci[0]:+.3f}..{ci[1]:+.3f}")

    with open(args.out, "w") as f:
        json.dump({"args": vars(args), "engine": eng, "params": params, "results": results,
                   "comparisons": comparisons, "memo_vs_numpy_max_abs_diff": worst}, f, indent=2, default=float)
    print(f"\nsaved {args.out}")


if __name__ == "__main__":
    main()
