# 9.66 Final Project: Inverse Planning for Chess Move Prediction

Does inferring a player's goal from their last k moves predict their next move better
than Stockfish-softmax? The design doc is the "9.66 Final Project" PDF.

## Layout

| Path | What it is |
|---|---|
| `chessgoals/data.py` | PGN → (last k own moves, position, move played) examples; time-control and clock filters |
| `chessgoals/features.py` | python-chess move features + hand-set goal weights `W` (4 goals × 10 features), incl. net material via static exchange evaluation |
| `chessgoals/engine.py` | Stockfish eval of every legal move (multipv, depth 10, mates capped at ±10), cached |
| `chessgoals/model.py` | Bayesian goal inference, posterior predictive, Stockfish baseline, ML fitting, metrics, game-level bootstrap |
| `chessgoals/memo_model.py` | the inference + prediction step in memo (`check_memo.py` verifies it matches numpy) |
| `chessgoals/search.py` | goal search (option A): a move is scored by the position it leads to, opponent replies against your goal; `blend` = one-goal control |
| `chessgoals/simulate.py` | simulated goal-directed players with a known goal-switch rate |
| `pilot_real.py` | end-to-end run on a PGN |
| `pilot_synthetic.py` | recovery checks on simulated players (incl. goal confusion table) |
| `pilot_controls.py` | checks the main test on simulated players: goal players (goals should win) vs no-goal blend players (goals should not) |
| `compare_runs.py` | side-by-side table of `pilot_real` runs |
| `check_features.py` | goal-score sanity checks (Qh5 position, how often goals can't separate moves) |

## Setup

```
uv venv %USERPROFILE%\.venvs\966 --python 3.12
uv pip install --python %USERPROFILE%\.venvs\966 chess numpy scipy memo-lang
```
Stockfish: download from stockfishchess.org and set `STOCKFISH_PATH` (defaults to the path in `engine.py`).

## Run

```
python pilot_synthetic.py                       # ~3.5 min
python pilot_controls.py                        # ~3 min, main-test sanity check
python pilot_real.py --pgn data/opera_game.pgn  # smoke test, in-sample (2-ply goal search by default)
python pilot_real.py --goals blend             # one-goal control; --goals 1ply for the no-search version
python pilot_real.py --pgn data/my_games.pgn --player <username> --test-frac 0.3
python check_memo.py
python check_features.py
```

## To understand (Mide's notes)

- **How the switch rate h is learned.** Walk through `goal_posterior_sticky` and `fit_sticky` in
  `chessgoals/model.py`: the forward pass (observe a move → Bayes update; then mix with the prior
  with weight h) and how maximum likelihood picks h. Goal duration is geometric with mean 1/h.

## Ideas parked for later

- **Tunnel vision (mixture over search depth).** On each move the player searches at depth d with
  probability w_d: P(move | goal) = w1·P1 + w2·P2 + w3·P3. 1 ply = never considering the opponent's
  reply ("hope chess"), 2 ply = considering their best reply, 3 ply = also planning the follow-up.
  Gives "% of moves where you don't consider the reply", a natural Q3 measure (should drop with Elo),
  and explains goal-directed blunders. Costs 2 fitted weights; needs a synthetic recovery check first,
  since depth and goal can explain the same moves. Background: Van Opheusden et al. (2023).
  **For now the project uses 2-ply search only** (the default: `--goals search --ply 2`).

## Pilot findings

### Round 4 (Dec 10, 2026): the main test and its controls

**Main test** (printed by `pilot_real.py` as `MAIN TEST`): goals (sticky) vs a **fitted fixed blend**
(`blend-fit`) on held-out games, overall and on off-engine moves, 95% CI by game. Both use exactly
the same per-goal scores; the blend combines them into one utility with fitted weights (β + 3 weights
vs β + 3 prior + h), so the only difference is structure: inferred, switching goals vs a fixed mix.

**Does the test give the right answer on simulated players?** (held-out, ~1,100 moves each)

| Simulated players | goals vs blend | verdict |
|---|---|---|
| have goals, switch ~every 5 moves | +0.36 [+0.29, +0.42] | goals win ✓ (h fitted 0.17, true 0.2) |
| no goals, one fixed blend | −0.10 [−0.13, −0.07] | blend wins ✓ (weights recovered ≈ true) |

So the test is not biased toward finding goals.

**Opera Game, in-sample:** the fitted blend nearly ties the goals (2.145 vs 2.130; off-engine 2.06 vs 1.94),
with weights defend 0.32 / material 0.68. The goals' edge over a *fair* control is small on this game.

The held-out code path (player filter, time control, split by game, CI) was dry-run on simulated PGNs.
**Next: run on Mide's games:** `python pilot_real.py --pgn data/<file>.pgn --player <username> --test-frac 0.3`

### Round 3 (Dec 10, 2026): lapse, sticky goals, search, control

Changes: every model mixes in a fixed 5% "unexplained move" (uniform) so a few odd moves can't
crush β; **sticky goals** (switch rate h fitted; replaces choosing k); **goal search**: a move
is scored by the position it leads to after the opponent's reply that is worst for your goal;
a **one-goal control** (same search, the 4 evaluations averaged) to test whether goals matter.

**Sticky goals on synthetic players:** h recovered exactly (true 0 / 0.2 / 1 → fitted 0.00 / 0.19 / 1.00).
Matches or beats the best fixed k and never loses to k=0 (+0.50, +0.22, 0.00 nats/move vs k=0).

**Opera Game, error per move (in-sample, 23 moves; Stockfish 1.49, uniform 3.24):**

| | 1 ply | 2 ply | 3 ply |
|---|---|---|---|
| 4 goals (sticky) | 2.50 | 2.13 | 1.84 |
| control: 1 blended goal | 2.71 | 2.30 | 1.95 |
| off-engine moves (9): goals / control (Stockfish 3.09) | 1.96 / 2.59 | 1.94 / 2.41 | 1.70 / 1.88 |

- Search does most of the work; deeper is better. 3-ply costs ~12 s/position (~3 h per version for 1,000 positions).
- Goals beat the control at every depth, but by 0.12–0.21, about what 4 extra fitted parameters buy
  in-sample (AIC ≈ 0.17/move here). Not separable on one game.
- Inferred goals are unstable across depths (1 ply: defend; 2 ply: material/attack; 3 ply: defend):
  with search, defend acts as a general "don't hang anything" score. Goals need to be more distinct.

**Main test for real data:** 4 goals vs a *fitted* one-goal blend (same search, same number of
parameters), scored on held-out games, overall and on off-engine moves. Plus a synthetic
false-positive check (no-goal players → goals model should not win).

### Round 2 (Dec 10, 2026): 4 goals, net-material features

Changes: dropped *simplify* (goals are now attack = king only, defend, develop, grab material);
material is scored net of recaptures (static exchange evaluation), and every goal shares a
strong penalty for losing material; new features for threats, center control, king safety;
threats only count when the moved piece can't simply be taken.

**Synthetic players** (true β = 4, 20 fitting + 20 test games per condition, about 1,100 test moves):

| Goal switching | NLL k=0 | best k | Goal recovery at k=5 | k=1 vs k=0 | moves for 80% power |
|---|---|---|---|---|---|
| never (hazard 0) | 2.66 | 5 (NLL 2.15) | 91% (chance 35%) | +0.25 [+0.19, +0.31] | ~57 |
| ~every 5 moves (0.2) | 2.55 | 2 (NLL 2.41) | 63% | +0.14 [+0.09, +0.17] | ~214 |
| every move (1.0, null) | 2.49 | 0 | 28% | −0.26 [−0.31, −0.21] | – |

- Goals are now clearly distinguishable: with fixed goals each one is recovered 87–94% of the time,
  with no pair getting confused. With switching goals, attack and develop blur a little.
- The no-lasting-goals case got more negative: sharper goals make the fixed-goal model more confidently wrong.
  A sticky-goal variant (fitted switch rate h) would fix this; parked for now to limit fitted parameters.

**Opera Game** (in-sample, 23 moves): inferred goals now look sensible (develop 14, attack 7, material 2;
before: material on every move). But overall fit is near random (NLL 3.05 vs uniform 3.24, Stockfish 1.46)
because Morphy's sacrifices (Nxb5, Qb8+) lose material, so every goal ranks them near-impossible and β
drops to ~1. On the 9 moves that weren't Stockfish's choice, goal k=0 edges Stockfish (2.95 vs 3.06),
too few moves to mean anything; an earlier, larger edge came partly from the threats bug.

**Open: sacrifices.** Options: (1) a fixed lapse rate (5% uniform mixed into every model, Stockfish too)
so unexplained moves don't collapse β; (2) a weaker loss penalty for attack; (3) a "payoff" feature
(does the material loss lead to mate). Leaning (1) now, decide (2) vs (3) on real games.

### Round 1 (Dec 10, 2026): 5 goals, original features

**Synthetic players** (true β = 4, 20 fitting + 20 test games per condition, about 1,100 test moves):

| Goal switching | NLL k=0 | best k | NLL at best k | Goal recovery at k=5 | k=1 vs k=0 |
|---|---|---|---|---|---|
| never (hazard 0) | 2.90 | 5 (still improving) | 2.50 | 82% (chance 30%) | +0.18 nats [+0.13, +0.24] |
| ~every 5 moves (0.2) | 2.80 | 2 | 2.68 | 45% | +0.11 nats [+0.07, +0.16] |
| every move (1.0, null) | **2.70** | 0 | 2.70 | 22% | **−0.16 nats** [−0.19, −0.12] |

- The method works when its assumptions hold. β is recovered (about 4.0–4.5), and the peak k tracks how long goals persist, which is the logic behind Q2.
- **Null case:** when goals don't persist, k ≥ 1 is clearly *worse* than k = 0, not just equal. The fixed-goal assumption makes the model overcommit to one goal, and the fit then pushes β down. On real data, "k=1 loses to k=0" is a meaningful result, but it can't separate "no goals" from "goals switch fast".
- The goal prior is recovered poorly, especially develop vs. defend. Defend, simplify and material score 0 for most moves, so those goals are hard to tell apart.
- About 100–250 held-out moves give 80% power for k=1 vs k=0 *at these simulated effect sizes*. The ~1,000-position plan has headroom, but the real effect may be smaller.

**Opera Game (Morphy 1858; 23 target moves, in-sample, smoke test only):** Stockfish NLL 1.46 / top-1 61%. Goal models score NLL 2.58–2.67 / top-1 28%; uniform is NLL 3.24. The pipeline runs end to end. Morphy plays close to engine-best, so this game says nothing about the hypothesis.

**Problems found (fixed in round 2 except 3)**
1. Hand-set weights: in the doc's worked example (1.e4 e5 2.Qh5 Nc6), "attack" ranks **Qxf7+** (which hangs the queen) above Bc4. The `material` feature counts the gross capture, not the net. Add a net-material/SEE feature or penalize `hangs` more.
2. Goals with no applicable move are uniform over all moves, so the "material" goal soaks up probability in quiet positions (it's the inferred goal on most Opera moves).
3. Consider a sticky-goal (HMM) variant with a fitted switch probability. It contains k=0 and fixed-goal k as special cases, so Q2 becomes a single fitted parameter.
