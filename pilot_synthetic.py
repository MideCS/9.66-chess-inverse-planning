"""Pilot on simulated players: does the method recover what we built in?

Checks, per condition (how often the simulated player switches goals):
  1. Parameter recovery: fitted beta and goal prior vs. the true ones.
  2. Goal recovery: does the inferred goal match the goal the player actually had?
  3. Q2 logic: held-out NLL vs. k. Expect gains that grow with k when goals are fixed,
     level off when goals switch, and no gain at all in the null (hazard = 1).
  4. Power: how many held-out moves are needed to detect the k=1 vs k=0 gain.

    python pilot_synthetic.py            # ~2-4 minutes
"""
import json

import numpy as np

from chessgoals.data import build_examples
from chessgoals.features import GOALS
from chessgoals.model import (bootstrap_diff, fit_goal_model, goal_posterior, log_move_given_goal,
                              log_predict_goal, make_batch, metrics, played_logp,
                              fit_sticky, goal_posterior_sticky, log_predict_sticky)
from chessgoals.simulate import simulate_games

BETA_TRUE = 4.0
PRIOR_TRUE = np.array([0.35, 0.20, 0.25, 0.20])   # attack, defend, develop, material
HAZARDS = [0.0, 0.2, 1.0]
N_GAMES, K_MAX = 40, 5

feats, report = {}, {}
for h in HAZARDS:
    games, true_goals, feats = simulate_games(N_GAMES, BETA_TRUE, h, PRIOR_TRUE, seed=1, utils=feats)
    examples, _ = build_examples(games, skip_moves=5, k_max=K_MAX, time_control=None)
    batch = make_batch(examples, feats)
    fit_idx = batch.game < N_GAMES // 2                       # split by game
    fit, test = batch.subset(fit_idx), batch.subset(~fit_idx)
    test_ex = [ex for ex, f in zip(examples, fit_idx) if not f]
    truth = np.array([true_goals[(ex.game_id, ex.color, ex.move_number)] for ex in test_ex])

    rows, lps = {}, {}
    for k in range(K_MAX + 1):
        m = fit_goal_model(fit, k)
        logp = log_predict_goal(test, k, m["beta"], m["log_prior"])
        lps[k] = played_logp(logp, test)
        post = goal_posterior(test, k, m["beta"], m["log_prior"])
        rows[k] = {**metrics(logp, test), "beta_hat": m["beta"],
                   "prior_hat": np.exp(m["log_prior"]).round(3).tolist(),
                   "goal_acc": float((post.argmax(1) == truth).mean())}
    st = fit_sticky(fit)
    logp = log_predict_sticky(test, st["beta"], st["log_prior"], st["h"])
    lps["sticky"] = played_logp(logp, test)
    post = goal_posterior_sticky(test, st["beta"], st["log_prior"], st["h"])
    rows["sticky"] = {**metrics(logp, test), "beta_hat": st["beta"], "h_hat": st["h"],
                      "prior_hat": np.exp(st["log_prior"]).round(3).tolist(),
                      "goal_acc": float((post.argmax(1) == truth).mean())}
    # Ceiling: the true goal is known, true beta.
    oracle = log_move_given_goal(test.U, test.mask, BETA_TRUE)[np.arange(len(test)), truth, test.y]

    d, ci = bootstrap_diff(lps[1], lps[0], test.game)
    sd = (lps[1] - lps[0]).std()
    n_needed = int(np.ceil((2.8 * sd / d) ** 2)) if d > 0 else None   # 80% power, alpha .05
    report[h] = {"n_fit": len(fit), "n_test": len(test), "by_k": rows,
                 "oracle_nll": float(-oracle.mean()), "k1_vs_k0": d, "k1_vs_k0_ci": ci,
                 "moves_needed_80pct_power": n_needed}

    print(f"\n=== hazard {h}  (fit {len(fit)} moves, test {len(test)} moves, 20 games each) ===")
    print(f"{'k':>6s} {'NLL':>7s} {'top1':>5s} {'top3':>5s} {'beta^':>6s} {'goal acc':>9s}   prior^ {GOALS}")
    for k, r in rows.items():
        print(f"{str(k):>6s} {r['nll']:7.3f} {r['top1']:5.2f} {r['top3']:5.2f} {r['beta_hat']:6.2f} "
              f"{r['goal_acc']:9.2f}   {r['prior_hat']}")
    print(f"oracle (true goal known) NLL {-oracle.mean():.3f};  true beta {BETA_TRUE}, "
          f"prior {PRIOR_TRUE.tolist()}, chance goal acc {PRIOR_TRUE.max():.2f}")
    # Confusion table at k = K_MAX: true goal (rows) vs inferred goal (columns).
    m = fit_goal_model(fit, K_MAX)
    inferred = goal_posterior(test, K_MAX, m["beta"], m["log_prior"]).argmax(1)
    conf = np.zeros((len(GOALS), len(GOALS)), int)
    np.add.at(conf, (truth, inferred), 1)
    report[h]["confusion_kmax"] = conf.tolist()
    print(f"confusion at k={K_MAX} (rows = true goal, cols = inferred, % of row):")
    print("            " + " ".join(f"{g[:8]:>8s}" for g in GOALS))
    for g, row in zip(GOALS, conf):
        print(f"  {g:9s} " + " ".join(f"{100 * c / max(row.sum(), 1):8.0f}" for c in row))
    ds, cis = bootstrap_diff(lps["sticky"], lps[0], test.game)
    report[h]["sticky_vs_k0"], report[h]["sticky_vs_k0_ci"] = ds, cis
    print(f"sticky: h^ = {st['h']:.2f} (true {h}); vs k=0 {ds:+.3f} nats/move, 95% CI {cis[0]:+.3f}..{cis[1]:+.3f}")
    print(f"k=1 vs k=0: {d:+.3f} nats/move, 95% CI {ci[0]:+.3f}..{ci[1]:+.3f}; "
          f"moves needed for 80% power ~ {n_needed}")

with open("results/pilot_synthetic.json", "w") as f:
    json.dump(report, f, indent=2, default=float)
print("\nsaved results/pilot_synthetic.json")
