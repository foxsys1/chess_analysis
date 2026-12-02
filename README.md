# Lichess Move-20 Game Outcome Prediction

Building a win/loss classifier from scratch using raw Lichess PGN dumps rather than clean Kaggle tables. The goal was never to squeeze out leaderboard points, but to answer a specific question: **How early can an engine evaluation and clock state predict the winner, and where does the signal actually live?**

**Final Holdout Performance:** Accuracy **0.7491** | Log Loss **0.5011** (CatBoost), tested on the final 20% chronological split (no future leakage).

---

## 1. The Dataset & Pipeline Decisions

Instead of pulling a pre-baked dataset, I streamed `lichess_db_standard_rated_2017-04.pgn.zst` directly using `zstandard` so the ~20 GB archive never had to be fully unpacked on disk. 

- **Data Sizing & Stockfish Depth Tradeoff:** Early exploratory runs showed that increasing sample size beyond ~20,000 games and pushing Stockfish depth beyond 10 yielded diminishing returns while massively scaling compute time. I locked the pipeline at ~38k training games with Stockfish depth 10.
- **Parallel Processing:** Evaluating positions sequentially took hours. Adding a multi-threaded Stockfish runner shaved runtime down to minutes.

---

## 2. Feature Engineering Journey

Features are strictly extracted at **move 20** (after testing 5, 10, 15, and 20 move cutoffs). Nothing post-move-20 is visible.

1. **Material & Position:** Standard piece values, knight/bishop development count, queen activation flag, legal move count (mobility), castling rights, and king safety flags.
2. **Clock Dynamics:** Remaining seconds, difference, base-time normalization, seconds per move, and clock trends (move 10 vs move 20 burn rate).
3. **Time Control Metadata:** Base seconds, increment, `has_increment` flag, and `log1p(base_sec)`.
4. **Engine Evaluation & Elo Interaction:** Stockfish evaluation (clipped to $\pm 1000$ to prevent mate scores from blowing up scaling), plus interaction terms like `eval * elo_gap` and `eval * rating_level` (since a +100 eval means something very different at 1200 vs 2400 Elo).

---

## 3. Iteration Log & Experiments (From Commit History)

| Phase / Date | What Was Tried | Outcome / Lesson Learned |
| :--- | :--- | :--- |
| **Nov 23** | Basic piece count + Logistic Regression / RF ensemble | Accuracy stuck around **0.64**. Too simple; needed engine evaluation and time control data. |
| **Nov 24** | Added parallel Stockfish evaluation + relative clocks + mobility features. | Accuracy jumped to **~0.67**. Parallel worker threads made iteration feasible. |
| **Nov 26** | Tested move 5, 10, 15, and 20 snapshots. | Accuracy scales smoothly with move count; move 20 gives a solid mid-game predictive window without being trivial. |
| **Nov 26** | Tried wrapping `eval_end` in a sigmoid function before feeding to Logistic Regression. | **Failed / Worse (0.7462 vs 0.7485).** Logistic regression already applies a sigmoid link function internally; manual pre-squashing hurt calibration. |
| **Nov 27** | Added `has_increment` and refined feature dropping via importance inspection. | Pushed CatBoost log loss down to **0.4998** (accuracy 0.7501). |

---

## 4. Final Benchmark Comparison

| Model | Accuracy | Log Loss | Notes |
| :--- | :--- | :--- | :--- |
| **CatBoost (Tuned)** | **0.7491** | **0.5011** | Best single model; matches 4-family ensemble |
| Logistic Regression | 0.7485 | 0.5085 | Surprisingly competitive linear baseline |
| Ensemble (4 families) | 0.7486 | 0.052 | Averaging probabilities produced no edge over CatBoost alone |
| Rating Heuristic (`elo_diff > 0`) | 0.6337 | — | Baseline: higher-rated player wins |
| Always White | 0.5135 | — | Base prior |

*Conclusion:* Once engine eval and clock states are included, tree models and linear models stop disagreeing significantly. The engine score absorbs most non-linear variance.

---

## 5. How to Run

```bash
pip install pandas numpy scikit-learn xgboost catboost python-chess zstandard requests matplotlib
cd chess_analysis
jupyter notebook chess_dataset.ipynb
```
*(Note: Ensure Stockfish is installed and update `SF_PATH` in the notebook configuration cell before running position evaluations).*
