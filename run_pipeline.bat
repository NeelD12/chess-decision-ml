@echo off
REM ============================================================
REM  Chess Decision ML - full pipeline, in order
REM
REM  download -> parse -> clean -> Stockfish analysis -> features
REM  -> training dataset -> train + tune + select models
REM  -> report card -> paper figures and statistics
REM
REM  Run from the repo root with the venv set up (see README).
REM  The Stockfish step is slow (hours for 5,000 games) but resumes
REM  from its last checkpoint if interrupted.
REM ============================================================

setlocal
cd /d "%~dp0"
set PY=venv\Scripts\python.exe

echo [1/9] Downloading games from the Lichess open database...
%PY% scripts\download_dataset.py || goto :error
echo [2/9] Parsing PGN into move-level rows...
%PY% src\data\pgn_parser.py || goto :error
echo [3/9] Validating and cleaning...
%PY% src\data\cleaning.py || goto :error
echo [4/9] Stockfish analysis (depth 12)...
%PY% src\stockfish\run_full_analysis.py || goto :error
echo [5/9] Feature engineering...
%PY% src\features\feature_engineering.py || goto :error
echo [6/9] Building X, y1, y2...
%PY% src\features\build_training_dataset.py || goto :error
echo [7/9] Training, tuning and selecting models...
%PY% src\models\improve_pipeline.py || goto :error
echo [8/9] Report card for the saved models...
%PY% src\models\evaluate_saved_models.py || goto :error
echo [9/9] Paper figures, SHAP and bootstrap statistics...
%PY% src\models\paper_outputs.py || goto :error

echo.
echo Pipeline complete. Results: reports\report_card_summary.md and reports\paper_outputs\
exit /b 0

:error
echo.
echo Pipeline stopped early - scroll up to see which step failed.
exit /b 1
