"""Does the main test (goals vs fixed blend) give the right answer when we know the truth?

Two kinds of simulated players, both scored with the same goal scores:
  goal players   switch between goals (hazard 0.2)  -> goals model should WIN
  blend players  always use one fixed mix, no goals -> goals model should NOT win
                                                       (false-positive check)
Held-out test games, 95% CI by game. Uses 1-ply goal scores for speed: this checks the
comparison itself, which works the same with search scores.

    python pilot_controls.py      # ~3 minutes
"""
import json

import numpy as np

from chessgoals.data import build_examples
from chessgoals.features import GOALS
from chessgoals.model import (bootstrap_diff, fit_blend, fit_sticky, log_predict_blend,
                              log_predict_sticky, make_batch, played_logp)
from chessgoals.simulate import simulate_games

BETA_TRUE = 4.0
MIX = np.array([0.35, 0.20, 0.25, 0.20])     # goal prior for goal players, weights for blend players
N_GAMES = 40

conditions = {
    "goal players (h=0.2)": dict(hazard=0.2, blend_weights=None),
    "blend players (no goals)": dict(hazard=0.0, blend_weights=MIX),
}
utils, report = {}, {}
for name, cfg in conditions.items():
    games, _, utils = simulate_games(N_GAMES, BETA_TRUE, cfg["hazard"], MIX, seed=2, utils=utils,
                                     blend_weights=cfg["blend_weights"])
    examples, _ = build_examples(games, skip_moves=5, k_max=5, time_control=None)
    batch = make_batch(examples, utils)
    fit_idx = batch.game < N_GAMES // 2
    fit, test = batch.subset(fit_idx), batch.subset(~fit_idx)

    st, bf = fit_sticky(fit), fit_blend(fit)
    lp_goal = played_logp(log_predict_sticky(test, st["beta"], st["log_prior"], st["h"]), test)
    lp_blend = played_logp(log_predict_blend(test, bf["beta"], bf["w"]), test)
    d, ci = bootstrap_diff(lp_goal, lp_blend, test.game)
    verdict = "goals win" if ci[0] > 0 else ("blend wins" if ci[1] < 0 else "no difference")
    report[name] = {"gain_goals_vs_blend": d, "ci": ci, "verdict": verdict,
                    "nll_goals": float(-lp_goal.mean()), "nll_blend": float(-lp_blend.mean()),
                    "h_hat": st["h"], "w_hat": bf["w"].round(3).tolist(), "n_test": len(test)}
    print(f"\n{name}: {len(test)} held-out moves")
    print(f"  goals (sticky) NLL {-lp_goal.mean():.3f}  (h^ = {st['h']:.2f})")
    print(f"  fixed blend    NLL {-lp_blend.mean():.3f}  (w^ = {dict(zip(GOALS, bf['w'].round(2)))})")
    print(f"  goals vs blend: {d:+.3f} nats/move, 95% CI {ci[0]:+.3f}..{ci[1]:+.3f}  -> {verdict}")

with open("results/pilot_controls.json", "w") as f:
    json.dump(report, f, indent=2, default=float)
print("\nsaved results/pilot_controls.json")
