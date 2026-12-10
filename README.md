# 9.66 Final Project: Inverse Planning for Chess Move Prediction

Does inferring a player's goal from their last k moves predict their next move better
than Stockfish-softmax? The design doc is the "9.66 Final Project" PDF.

## Layout

| Path | What it is |
|---|---|
| `chessgoals/data.py` | PGN → (last k own moves, position, move played) examples; time-control and clock filters |
| `chessgoals/features.py` | python-chess move features + hand-set goal weights `W` (5 goals × 8 features) |
| `chessgoals/engine.py` | Stockfish eval of every legal move (multipv, depth 10, mates capped at ±10), cached |
| `chessgoals/model.py` | Bayesian goal inference, posterior predictive, Stockfish baseline, ML fitting, metrics, game-level bootstrap |
| `chessgoals/memo_model.py` | the inference + prediction step in memo (`check_memo.py` verifies it matches numpy) |
| `chessgoals/simulate.py` | simulated goal-directed players with a known goal-switch rate |
| `pilot_real.py` | end-to-end run on a PGN |
| `pilot_synthetic.py` | recovery checks on simulated players |

## Setup

```
uv venv %USERPROFILE%\.venvs\966 --python 3.12
uv pip install --python %USERPROFILE%\.venvs\966 chess numpy scipy memo-lang
```
Stockfish: download from stockfishchess.org and set `STOCKFISH_PATH` (defaults to the path in `engine.py`).

## Run

```
python pilot_synthetic.py                       # ~3.5 min
python pilot_real.py --pgn data/opera_game.pgn  # smoke test, in-sample
python pilot_real.py --pgn data/my_games.pgn --player <username> --test-frac 0.3
python check_memo.py
```

## Pilot findings (Dec 10, 2026)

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

**Problems to fix before the real run**
1. Hand-set weights: in the doc's worked example (1.e4 e5 2.Qh5 Nc6), "attack" ranks **Qxf7+** (which hangs the queen) above Bc4. The `material` feature counts the gross capture, not the net. Add a net-material/SEE feature or penalize `hangs` more.
2. Goals with no applicable move are uniform over all moves, so the "material" goal soaks up probability in quiet positions (it's the inferred goal on most Opera moves).
3. Consider a sticky-goal (HMM) variant with a fitted switch probability. It contains k=0 and fixed-goal k as special cases, so Q2 becomes a single fitted parameter.
