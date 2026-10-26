# Predicting Human Decision Quality and Blunder Risk in Chess

Code for my research project *Predicting Human Decision Quality and Blunder Risk Using Explainable Machine Learning: A Chess-Based Study*.

A chess engine can tell you exactly how bad a move was. It cannot tell you whether a human was likely to make that mistake in the first place. This project asks how far that can be predicted for each move, from what is known at the board: the players' ratings, the clock, the position, the engine's evaluation before the move and the player's recent form.

For every move, two models make a prediction:

1. **Decision quality**, a score from 0 to 100 (regression)
2. **Blunder risk**, the probability that the move loses 300 centipawns or more (classification)

## Results

5,000 rated Lichess games (July 2026), 331,640 moves. The models were tested on 65,355 moves from 1,000 games they never saw in training.

| Task | Final model | Result |
|---|---|---|
| Decision quality | XGBoost regressor (tuned) | R² = 0.121, MAE = 29.75, RMSE = 35.40 |
| Blunder risk | XGBoost classifier | ROC-AUC = 0.788 |
| Blunder risk, threshold 0.5 | | F1 = 0.233 (precision 14.6%, recall 57.7%) |
| Blunder risk, threshold 0.705 | | F1 = 0.275 (precision 22.7%, recall 34.9%) |

Only 4.86% of test moves are blunders, so a model that never predicted one would be 95% accurate and useless. That is why the results are reported with ROC-AUC, precision, recall and F1 rather than accuracy. Every baseline and confusion matrix is in [`docs/resultfor5000games.md`](docs/resultfor5000games.md), and the saved models' report card is in [`reports/report_card_summary.md`](reports/report_card_summary.md).

The game-level bootstrap confidence intervals, SHAP explanations, calibration check and the breakdowns by time control, rating and clock time are produced by [`src/models/paper_outputs.py`](src/models/paper_outputs.py) and written to `reports/paper_outputs/`.

## Method

**Data.** `scripts/download_dataset.py` streams the Lichess standard-rated archive for July 2026 and keeps the first 5,000 games that have a clock time (`%clk`) on every move, without downloading the whole multi-gigabyte file. 5,015 games were scanned (99.7% had clock data). Validation found no missing ratings, aborted games, unreadable time controls or missing clock values.

**Engine analysis.** Every position is analysed with Stockfish at depth 12. Forced mates are scored as ±10,000 centipawns. Centipawn loss (CPL) is the drop in evaluation from the mover's point of view, floored at 0.

**Labels.** Moves are bucketed as excellent (CPL < 10), good (10–49), inaccuracy (50–99), mistake (100–299) and blunder (≥ 300). An earlier version used 10/25/50/100, which labelled about 17% of moves as blunders, far too many for real games, so I switched to the standard bands (see [`docs/label_thresholds.md`](docs/label_thresholds.md)). Decision quality is `100 − min(CPL, 100)`.

**Features (22 model inputs).**

| Group | Features |
|---|---|
| Player | `player_elo`, `opponent_elo`, `rating_diff` |
| Time | `remaining_time`, `time_spent`, `time_remaining_ratio`, `time_pressure` (under 10% of the starting clock) |
| Position | `material_balance`, `piece_count`, `legal_move_count`, `king_safety`, `doubled_pawns`, `position_complexity`, `game_phase` (one-hot, 2 columns) |
| Engine | `eval_before` |
| Recent form | `rolling_avg_cpl`, `recent_accuracy`, `eval_trend`, `thinking_time_trend`, `decision_consistency`, `consecutive_errors` |

**Avoiding leakage.** The evaluation after the move, the evaluation swing and the move's own CPL are never used as inputs, because they are the outcome. The recent-form features use the player's previous five moves only (`shift(1)` before every rolling window). My first version included the current move by mistake, and every blunder classifier scored a perfect 1.000, which is how I found the bug.

**Training and evaluation.** Games are split 80/20 with `GroupShuffleSplit` (`random_state=42`), so no game appears in both sets. Linear/logistic regression, random forests and XGBoost are each trained with default settings and with a 30-iteration randomised search using 5-fold `GroupKFold` on the training games. Class imbalance is handled with balanced class weights. For blunders, the decision threshold is swept over 199 values to maximise F1. The final models and threshold were chosen on the held-out set, so the reported scores may be slightly optimistic.

## Repository structure

```
chess-decision-ml/
|-- scripts/download_dataset.py        stream games from the Lichess open database
|-- src/data/                          pgn_parser.py, cleaning.py
|-- src/stockfish/                     engine.py, run_full_analysis.py (checkpointed, resumable)
|-- src/features/                      feature_engineering.py, build_training_dataset.py
|-- src/models/                        training, tuning, model selection, evaluation, inference,
|                                      paper_outputs.py (figures, SHAP, bootstrap intervals)
|-- dashboard/app.py                   Streamlit app: results and live predictions on a new game
|-- reports/                           report card, threshold sweep and figures for the saved models
|-- docs/                              label thresholds and full 5,000-game results
|-- run_pipeline.bat                   the whole pipeline in order
|-- improve_models.bat                 retune and reselect models on existing data
`-- requirements.txt
```

Data (`data/`) and trained models (`models/*.pkl`) are not committed because of their size. The pipeline regenerates both.

## Reproducing the results

You need Python 3.11 and [Stockfish](https://stockfishchess.org/download/) installed and on your PATH.

```
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
run_pipeline.bat
```

`run_pipeline.bat` runs these steps in order, from the repo root:

```
python scripts/download_dataset.py
python src/data/pgn_parser.py
python src/data/cleaning.py
python src/stockfish/run_full_analysis.py
python src/features/feature_engineering.py
python src/features/build_training_dataset.py
python src/models/improve_pipeline.py
python src/models/evaluate_saved_models.py
python src/models/paper_outputs.py
```

The Stockfish step takes hours for 5,000 games. It saves a checkpoint every 500 positions and resumes from there if interrupted.

To explore the results and try the models on a game of your own:

```
streamlit run dashboard/app.py
```

## Limitations

- One platform and one month of games, mostly blitz and bullet (classical games are under 1%).
- The CPL bands are a convention. A win-probability definition of a blunder would treat already-winning positions differently.
- Many moves score exactly 0 or 100 on the quality scale, which limits how much any model can explain.
- `time_spent` is only known once the move is played, so the features describe what is known at the board rather than strictly before the decision.

## Author

Neel Dhakan
