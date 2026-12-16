# 9.66 Final Project: Inverse Planning for Chess Move Prediction

Does inferring a player's goal from their last k moves predict their next move better
than Stockfish-softmax? The design doc is the "9.66 Final Project" PDF.

## Layout

| Path | What it is |
|---|---|
| `chessgoals/data.py` | PGN → (last k own moves, position, move played) examples; time-control and clock filters |
| `chessgoals/features.py` | what a move does, as 9 python-chess features → 3 goals (attack, defend, position), all weights 1; candidate features for the study |
| `chessgoals/engine.py` | Stockfish eval of every legal move (multipv, depth 10, mates capped at ±10), cached |
| `chessgoals/model.py` | Bayesian goal inference, posterior predictive, Stockfish baseline, ML fitting, metrics, game-level bootstrap |
| `chessgoals/memo_model.py` | every model in memo: recursive sticky-goal inference, goal prediction, fixed blend, engine baseline |
| `run_memo.py` | held-out test run entirely through memo (fitting by gradients through the memo programs); numpy re-scores as a check |
| `check_memo.py` | checks each memo model against the numpy implementation (`chessgoals/model.py`) |
| `chessgoals/maia.py` | Maia-2 move log-probabilities as an alternative quality source (`--quality-source maia`) |
| `make_figure.py` | results figure (`results/figures/results.png`, `.pdf`) from a `run_memo.py` result |
| `chessgoals/search.py` | older 2-ply goal search (a move scored by where it leads); kept for comparison, `--goals search` |
| `chessgoals/simulate.py` | simulated goal-directed players with a known goal-switch rate |
| `pilot_real.py` | end-to-end run on a PGN |
| `pilot_synthetic.py` | recovery checks on simulated players (incl. goal confusion table) |
| `pilot_controls.py` | checks the main test on simulated players: goal players (goals should win) vs no-goal blend players (goals should not) |
| `compare_runs.py` | side-by-side table of `pilot_real` runs |
| `check_features.py` | goal-score sanity checks (Qh5 position, how often goals can't separate moves) |
| `labels/hand_labels.txt` | hand labels (attack/defend/position) for every modeled move of both pilot games |
| `feature_study.py`, `feature_compare.py` | feature ablation against the hand labels (Round 5) |
| `prefill_stockfish.py` | fills the Stockfish cache with several engines in parallel before a big run |
| `export_viewer.py`, `viewer/` | move-by-move viewer: board, goal belief, per-move evidence, model predictions |

## Setup

```
uv venv %USERPROFILE%\.venvs\966 --python 3.12
uv pip install --python %USERPROFILE%\.venvs\966 chess numpy scipy memo-lang maia2 matplotlib
```
Stockfish: download from stockfishchess.org and set `STOCKFISH_PATH` (defaults to the path in `engine.py`).

## Run

```
python pilot_synthetic.py                       # ~3.5 min
python pilot_controls.py                        # ~3 min, main-test sanity check
python pilot_real.py --pgn data/opera_game.pgn  # smoke test, in-sample (move-type goals, uniform goal prior)
python pilot_real.py --goals search            # older 2-ply version for comparison
python feature_study.py; python feature_compare.py   # feature ablation vs hand labels
python pilot_real.py --pgn data/my_games.pgn --player <username> --test-frac 0.3
python run_memo.py --pgn data/my_games.pgn --player <username> --quality-source stockfish   # or maia
python make_figure.py results/memo_heldout.json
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
  The project now scores what each move does (Round 5), so this would apply to the search version only.

## Pilot findings

### Round 7 (Dec 16, 2026): everything in memo; Maia-2 as the quality source

- All models now run in memo (`run_memo.py`); the held-out numbers are identical to Round 6
  (memo vs numpy probabilities differ by at most 1e-8 on every test move).
- Maia-2 (rapid) replacing Stockfish, same split:

| test NLL/move | with Stockfish | with Maia-2 |
|---|---|---|
| engine alone | 2.351 | 1.421 (top-1 56%, top-3 81%) |
| goals + engine | 2.168 | 1.417 |
| blend + engine | 2.164 | 1.424 |
| goals + engine vs engine | +0.18 [+0.10, +0.27] | +0.004 [−0.016, +0.024] |

- Reading: the move-type preferences beat Stockfish because they carry human style the engine
  lacks; a human-trained model already has it, and the goals add nothing on top. Maia-2 puts all
  ratings under 1100 in one band, so it is a generic sub-1100 player here.

### Round 6 (Dec 15, 2026): held-out test on Mide's games

633 ten-minute games; 1,000 random moves (after move 5, >= 30 s on the clock), up to 10 moves of
history; fit on 700 moves / 331 games, test on 300 moves / 142 games. 95% CIs by game.

| NLL/move (test) | all | top-1 | top-3 | off-engine (153) |
|---|---|---|---|---|
| Stockfish | 2.351 | 36% | 60% | 3.070 |
| fixed blend | 2.430 | 31% | 61% | **2.742** |
| goals, no history (k=0) | 2.543 | 29% | 54% | 2.898 |
| goals, sticky (h = 0.32) | 2.581 | 28% | 53% | 2.877 |
| goals + quality (h = 0.20) | 2.168 | 37% | **68%** | 2.802 |
| blend + quality | **2.164** | 39% | 66% | 2.831 |

- Q1: goals alone lose to Stockfish (−0.23 [−0.40, −0.04]); with the quality term they beat it
  (+0.18 [+0.10, +0.27]). Move-type preferences add real information beyond move quality.
- Main test: inferring the goal from history does not beat stable tastes. Without quality the blend
  wins (−0.15 [−0.23, −0.06]); with quality it is a tie (−0.004 [−0.05, +0.04]).
- Q2: history does not help: error rises from k=0 (2.54) to k=10 (2.65); sticky vs k=0 −0.04 [−0.12, +0.03].
- Reading: for this player, a stable style predicts moves beyond the engine; a moment-to-moment
  intention inferred from recent moves does not, under these three move-type goals.
- Engine time: `prefill_stockfish.py` evaluates positions with 8 engines in parallel (~3.5x faster).

### Round 5b (Dec 14, 2026): optional shared move-quality term (`--quality`, for science)

P(move | goal) ∝ exp(β·U_goal + β_q·eval): the goal picks the type of move, the Stockfish eval
(shared by all goals) picks which one. One extra fitted number; not the default. In-sample:

| | your game | Opera |
|---|---|---|
| Stockfish alone | 2.452 | 1.485 |
| goals (sticky) | 2.545 | 2.947 |
| goals + quality | **2.159** | 1.411 |
| fixed blend + quality | 2.178 | **1.345** |

Move-type preferences on top of Stockfish help a lot on your game (−0.29 nats/move vs Stockfish
alone, top-1 39% vs 32%) and a little on Opera. Most of that comes from the type preferences
themselves (the blend gets it too); inferring the goal from history adds +0.02 on your game and
−0.07 on Opera. Single games, in-sample: the held-out run decides.

### Round 5 (Dec 14, 2026): goals = move types, chosen by ablation against hand labels

The question the model should answer is "what kind of move is the player thinking of next"
(attack, defend, or improve position), given their previous moves. To check whether the goals mean
that, every modeled move of both pilot games (117) was hand-labeled (`labels/hand_labels.txt`,
written before looking at model readings). Rules: attack = captures (incl. starting a trade),
checks, new threats; defend = saving a threatened piece, recapturing, answering a check;
position = development, castling, pawn moves, quiet improvement.

- The 2-ply search scoring matched the labels on only **41%** of moves (chance ≈ 35%). Scoring by
  where a move leads makes "saving a piece" good for every goal, so escapes read as attack.
- Scoring what the move does matched 57% with the old features. Adding defend features
  (recapture, safety gain) and then ablating (`feature_study.py`, `feature_compare.py`) gave
  **9 features, all weight 1: 71% agreement** (your game 70%, Opera 74%).
  - attack: check, captures (beyond recapturing), new threats
  - defend: recapture (restoring material), safety gain (threatened material reduced)
  - position: develop, castle, pawn push
  - shared: net material lost (so blunders look bad to every goal)
- Removing **mobility** was the big step (56% → 71%): it rises for almost any piece move, so it made
  position a "generally good move" catch-all. Center, king zone and "defends" also hurt.
  Every remaining feature costs agreement when removed.
- Deciding on one game alone overfit (Opera agreement fell 74% → 57%), so cuts had to be harmless
  on both games.
- The goal prior is now **uniform** by default (fitted prior: `--fit-prior`). It cost 0.02 nats/move
  and was mostly absorbing the catch-all.
- With cleaner readings, **goals persist**: h = 0.34 on your game (~3 moves), 0.12 on Opera (~8),
  versus 0.7–1.0 with the search scoring. Noisy readings had been hiding the streaks.
- Simulated players still check out: h recovered (0.19 for true 0.2, 0.97 for 1.0), goals
  recovered 87–99%, main test goals +0.55 for goal players and −0.24 for blend players.
- **But prediction got worse.** In-sample, the goal model (2.55) now loses to the fixed blend (2.47)
  and to k=0 with a fitted prior (2.48) on your game; Opera 2.95 vs blend 2.82. Move-type features
  say what kind of move is coming but barely rank moves within a type (all pawn pushes look alike),
  which the blend does better by mixing all features. Single-game numbers; h is unstable across
  feature sets on one game.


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
