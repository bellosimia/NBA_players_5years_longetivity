# NBA Player 5-Year Career Longevity — Gaussian Naive Bayes Classifier

A binary classification project predicting whether an NBA player's career lasts 5 years or more, based on early-career box score statistics. Built with Python and scikit-learn's `GaussianNB`.

## Project goal

Front offices invest heavily in rookies, and durability is as important as raw talent when justifying that investment. This project asks a focused question: can early-career stats predict whether a player sticks around for at least 5 years, and how much should a scouting department actually trust that prediction?

The point of this project isn't to maximize a metric. It's to implement Naive Bayes correctly, evaluate it honestly with the metrics that matter for this kind of decision, and be straight about where its core assumption breaks down.

## Dataset

- **1,340 players**, no missing values
- **8 raw features**: `fg`, `3p`, `ft` (shooting percentages), `reb`, `ast`, `stl`, `blk`, `tov` (per-game rate stats)
- **2 engineered features**: `total_points`, `efficiency`
- **Target**: `target_5yrs` (1 = career lasted 5+ years, 0 = it didn't). Class split is 62% / 38%.

## Modeling approach

1. Confirmed the target variable and checked class balance.
2. Checked for missing data and reviewed feature distributions. No scaling or encoding needed — `GaussianNB` fits a per-class mean and variance for each feature directly, so it doesn't require the standardization that distance-based models do.
3. Stratified 75/25 train/test split (1,005 train / 335 test) to preserve the 62/38 class balance in both sets.
4. Trained `sklearn.naive_bayes.GaussianNB` on the 10 features against `target_5yrs`.
5. Evaluated with a confusion matrix, precision, and recall rather than leaning on accuracy alone, since the two error types have very different real-world costs for a scouting department.
6. Tested the independence assumption directly with a feature correlation matrix, since several of these stats are mechanically linked (more usage means more points and more turnovers, more size means more rebounds and more blocks).

## Results

| Metric | Score |
|---|---|
| Accuracy | 0.621 |
| Precision | 0.779 |
| Recall | 0.543 |
| F1 | 0.640 |

**Confusion matrix (test set, n=335):**

|  | Predicted: Out | Predicted: Active 5yr+ |
|---|---|---|
| **Actual: Out** | 95 (TN) | 32 (FP) |
| **Actual: Active 5yr+** | 95 (FN) | 113 (TP) |

## Top predictive features

Ranked by standardized mean difference between the two outcome classes:

1. `total_points`
2. `reb`
3. `tov`
4. `stl`
5. `fg`
6. `blk`
7. `efficiency`
8. `ast`
9. `ft`
10. `3p` (essentially no signal — likely reflects the era this data is drawn from, predating the league-wide shift to high-volume 3-point shooting)

## On the independence assumption

Naive Bayes assumes that, given the class label, every feature is independent of every other feature. That assumption doesn't hold well here. `tov` correlates with `total_points` at 0.84, `ast` and `stl` both correlate with `tov` above 0.74, and `reb` correlates with `blk` at 0.70 — all of these are real basketball relationships (usage drives both scoring and turnovers; size drives both rebounding and shot-blocking), not statistical noise.

In practice, this means the model is likely treating one or two real underlying traits (usage, size) as several independent pieces of evidence, inflating confidence in either direction. The model still produces a usable ranking (precision of 0.78 says the positive calls are fairly trustworthy), which lines up with known behavior of Naive Bayes models: they're often more robust to violated independence assumptions than the underlying math would suggest, since classification only needs the relative ranking of class probabilities to come out right, not perfectly calibrated probabilities.

## Business read for a scouting department

- **Good for:** a fast first-pass filter on rookie statistical profiles, useful for flagging which specific stats are pulling a player's risk profile in either direction before committing more expensive scouting resources (film, interviews, medical evaluation).
- **Not good for:** cutting players from consideration on its own. Recall of 0.54 means the model misses close to half of the players who go on to have long careers. Given how scarce roster spots and draft picks are, that's too expensive an error to accept from a standalone gatekeeper.
- **Recommended use:** one input among several (film grades, medical reports, team-need analysis), not a final decision-maker. A low score should prompt closer scouting attention, not an automatic pass.

## Repository contents

- `naive_bayes_nba.ipynb` — full notebook, all cells executed, with markdown commentary throughout
- `extracted_nba_players_data.csv` — source dataset
- `README.md` — this file

## Requirements

```
pandas
numpy
scikit-learn
matplotlib
seaborn
```
