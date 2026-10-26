"""
Paper outputs - regenerates every number and chart the research paper uses,
from the SAVED models in models/ and the data already in data/processed/.

No retraining. No new Stockfish analysis. Same 80/20 game split (random_state=42)
as training.py.

Run from the repo root:
    venv\\Scripts\\python.exe src\\models\\paper_outputs.py

Takes roughly 5-15 minutes (the SHAP and bootstrap steps are the slow parts).
Everything is written to reports/paper_outputs/.
"""
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    average_precision_score, brier_score_loss, confusion_matrix, f1_score,
    mean_absolute_error, mean_squared_error, precision_recall_curve,
    precision_score, r2_score, recall_score, roc_auc_score, roc_curve,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from training import load_data, make_group_split  # noqa: E402
from prediction import load_models  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUT = PROJECT_ROOT / "reports" / "paper_outputs"
OUT.mkdir(parents=True, exist_ok=True)
MODELS_DIR = PROJECT_ROOT / "models"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

SEED = 42
N_BOOT = 2000
N_SHAP = 2000
THRESHOLDS = np.linspace(0.005, 0.995, 199)

plt.rcParams.update({
    "font.family": "serif", "font.size": 11, "axes.titlesize": 12,
    "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 100,
})
BLUE, GREY, RED = "#2b5c8a", "#9a9a9a", "#b03a2e"
summary = {}


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / f"{name}.png", dpi=200)
    plt.close(fig)
    print(f"  saved {name}.png")


def speed_class(tc: str) -> str:
    """Lichess speed categories: estimated duration = base + 40 x increment (seconds)."""
    try:
        base, inc = tc.split("+")
        est = float(base) + 40 * float(inc)
    except Exception:
        return "Unknown"
    if est < 30:
        return "UltraBullet"
    if est < 180:
        return "Bullet"
    if est < 480:
        return "Blitz"
    if est < 1500:
        return "Rapid"
    return "Classical"


def sweep(y, p):
    rows = []
    for t in THRESHOLDS:
        pred = (p >= t).astype(int)
        rows.append((t, precision_score(y, pred, zero_division=0),
                     recall_score(y, pred, zero_division=0), f1_score(y, pred, zero_division=0)))
    return pd.DataFrame(rows, columns=["threshold", "precision", "recall", "f1"])


def main():
    t0 = time.time()
    print("1/9  Loading data and saved models (no retraining)...")
    X, y1, y2, game_id = load_data()
    moves = pd.read_parquet(PROCESSED_DIR / "moves_features.parquet")
    assert len(moves) == len(X), "moves_features and X_features have different lengths"
    q_model, b_model, q_path, b_path = load_models()
    summary["models"] = {"quality": q_path.name, "blunder": b_path.name,
                         "quality_params": {k: v for k, v in q_model.get_params().items()
                                            if k in ("max_depth", "learning_rate", "subsample", "n_estimators")}}
    summary["n_features"] = int(X.shape[1])
    summary["feature_columns"] = list(X.columns)

    tr, te = make_group_split(X, game_id, test_size=0.2, random_state=SEED)
    X_tr, X_te = X.iloc[tr], X.iloc[te]
    y1_tr, y1_te = y1.iloc[tr].to_numpy(), y1.iloc[te].to_numpy()
    y2_tr, y2_te = y2.iloc[tr].to_numpy(), y2.iloc[te].to_numpy()
    g_te = game_id.iloc[te].to_numpy()
    m_te = moves.iloc[te].reset_index(drop=True)
    summary["split"] = {"train_moves": len(tr), "test_moves": len(te),
                        "train_games": int(game_id.iloc[tr].nunique()), "test_games": int(pd.Series(g_te).nunique()),
                        "blunder_rate_train": float(y2_tr.mean()), "blunder_rate_test": float(y2_te.mean())}

    print("2/9  Headline metrics (checking they match the report)...")
    q_pred = q_model.predict(X_te)
    b_prob = b_model.predict_proba(X_te)[:, 1]
    sw = sweep(y2_te, b_prob)
    best = sw.loc[sw.f1.idxmax()]
    t_best = float(best.threshold)
    pred_best = (b_prob >= t_best).astype(int)
    head = {
        "R2": r2_score(y1_te, q_pred), "MAE": mean_absolute_error(y1_te, q_pred),
        "RMSE": float(np.sqrt(mean_squared_error(y1_te, q_pred))),
        "baseline_MAE_predict_train_mean": mean_absolute_error(y1_te, np.full(len(y1_te), y1_tr.mean())),
        "AUC": roc_auc_score(y2_te, b_prob), "PR_AUC": average_precision_score(y2_te, b_prob),
        "threshold": t_best, "F1": float(best.f1), "precision": float(best.precision), "recall": float(best.recall),
        "F1_at_0.5": f1_score(y2_te, (b_prob >= 0.5).astype(int)),
        "confusion_matrix_tuned": confusion_matrix(y2_te, pred_best).tolist(),
        "brier": brier_score_loss(y2_te, b_prob),
        "imbalance_ratio_test": float((y2_te == 0).sum() / (y2_te == 1).sum()),
        "share_quality_exactly_100": float((y1 == 100).mean()), "share_quality_exactly_0": float((y1 == 0).mean()),
    }
    summary["headline"] = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in head.items()}
    if abs(head["R2"] - 0.121) > 0.005 or abs(head["AUC"] - 0.788) > 0.005:
        print("  WARNING: these don't match the report (R2 0.121, AUC 0.788). Check which .pkl files were loaded.")
    sw.to_csv(OUT / "threshold_sweep.csv", index=False)

    print("3/9  Bootstrap confidence intervals (2,000 game-level resamples)...")
    rng = np.random.default_rng(SEED)
    games = pd.Series(np.arange(len(g_te))).groupby(g_te).apply(np.array)
    gidx = list(games.values)
    stats = {"R2": [], "AUC": [], "PR_AUC": [], "F1": []}
    for _ in range(N_BOOT):
        pick = rng.integers(0, len(gidx), len(gidx))
        idx = np.concatenate([gidx[i] for i in pick])
        yq, pq, yb, pb = y1_te[idx], q_pred[idx], y2_te[idx], b_prob[idx]
        stats["R2"].append(r2_score(yq, pq))
        stats["AUC"].append(roc_auc_score(yb, pb))
        stats["PR_AUC"].append(average_precision_score(yb, pb))
        stats["F1"].append(f1_score(yb, (pb >= t_best).astype(int)))
    summary["bootstrap_95ci"] = {k: [round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4)]
                                 for k, v in stats.items()}

    print("4/9  Every saved model file, scored on the same test set...")
    rows = []
    for p in sorted(MODELS_DIR.glob("*.pkl")):
        try:
            import joblib
            m = joblib.load(p)
            if hasattr(m, "predict_proba"):
                pr = m.predict_proba(X_te)[:, 1]
                s = sweep(y2_te, pr)
                b = s.loc[s.f1.idxmax()]
                rows.append({"file": p.name, "task": "blunder", "AUC": roc_auc_score(y2_te, pr),
                             "PR_AUC": average_precision_score(y2_te, pr),
                             "F1_at_0.5": f1_score(y2_te, (pr >= 0.5).astype(int)),
                             "best_threshold": b.threshold, "F1_best": b.f1,
                             "precision_best": b.precision, "recall_best": b.recall})
            else:
                pq = m.predict(X_te)
                rows.append({"file": p.name, "task": "quality", "R2": r2_score(y1_te, pq),
                             "MAE": mean_absolute_error(y1_te, pq),
                             "RMSE": float(np.sqrt(mean_squared_error(y1_te, pq)))})
        except Exception as e:
            rows.append({"file": p.name, "error": str(e)[:120]})
    pd.DataFrame(rows).round(4).to_csv(OUT / "all_saved_models_on_test_set.csv", index=False)
    print("  note: files named *_300games_* were trained on the earlier 300-game sample")

    print("5/9  Dataset description and chess-level patterns (all 331,640 moves)...")
    mv = moves.copy()
    mv["speed"] = mv["time_control"].astype(str).map(speed_class)
    mv["is_blunder"] = y2.to_numpy()
    by_speed = mv.groupby("speed").agg(games=("game_id", "nunique"), moves=("game_id", "size"),
                                       blunder_rate=("is_blunder", "mean")).round(4)
    by_speed.to_csv(OUT / "by_time_control.csv")
    mv["rating_band"] = pd.cut(mv["player_elo"], [0, 1200, 1600, 2000, 4000],
                               labels=["<1200", "1200-1599", "1600-1999", "2000+"], right=False)
    mv.groupby("rating_band", observed=True).agg(moves=("game_id", "size"), blunder_rate=("is_blunder", "mean"),
                                                 mean_cpl=("cpl", "mean")).round(4).to_csv(OUT / "by_rating_band.csv")
    mv.groupby("game_phase").agg(moves=("game_id", "size"), blunder_rate=("is_blunder", "mean")).round(4) \
      .to_csv(OUT / "by_game_phase.csv")
    clock_bins = [0, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 1.01]
    clock_labels = ["<5%", "5-10%", "10-20%", "20-40%", "40-60%", "60-80%", "80-100%"]
    mv["clock_left"] = pd.cut(mv["time_remaining_ratio"].clip(0, 1), clock_bins, labels=clock_labels, right=False)
    clock = mv.groupby("clock_left", observed=True).agg(moves=("game_id", "size"),
                                                        blunder_rate=("is_blunder", "mean")).round(4)
    clock.to_csv(OUT / "blunder_rate_by_clock.csv")

    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.bar(clock.index.astype(str), clock.blunder_rate * 100, color=BLUE)
    for i, (r, n) in enumerate(zip(clock.blunder_rate, clock.moves)):
        ax.text(i, r * 100 + 0.2, f"{r*100:.1f}%", ha="center", fontsize=9)
    ax.set_xlabel("Share of starting clock time remaining")
    ax.set_ylabel("Blunder rate (%)")
    ax.set_title(f"Blunder rate by time left on the clock (all {len(mv):,} moves)")
    save(fig, "fig_blunder_rate_by_clock")

    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.hist(y1, bins=np.arange(0, 102, 2), color=BLUE)
    ax.set_xlabel("Decision quality (0-100)")
    ax.set_ylabel("Number of moves")
    ax.set_title(f"Distribution of decision quality: {head['share_quality_exactly_100']*100:.1f}% score 100, "
                 f"{head['share_quality_exactly_0']*100:.1f}% score 0")
    save(fig, "fig_quality_distribution")

    print("6/9  Regression figure...")
    fig, ax = plt.subplots(figsize=(5.5, 5))
    hb = ax.hexbin(y1_te, q_pred, gridsize=40, cmap="Blues", mincnt=1, bins="log")
    ax.plot([0, 100], [0, 100], "--", color=RED, linewidth=1, label="perfect prediction")
    ax.set_xlabel("Actual decision quality")
    ax.set_ylabel("Predicted decision quality")
    ax.set_title(f"Actual vs predicted, all {len(te):,} test moves (R² = {head['R2']:.3f})")
    fig.colorbar(hb, ax=ax, label="moves (log scale)")
    ax.legend(loc="upper left", frameon=False)
    save(fig, "fig_regression_actual_vs_predicted")

    print("7/9  Classification figures...")
    fpr, tpr, _ = roc_curve(y2_te, b_prob)
    prec, rec, _ = precision_recall_curve(y2_te, b_prob)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3))
    axes[0].plot(fpr, tpr, color=BLUE, label=f"XGBoost (AUC = {head['AUC']:.3f})")
    axes[0].plot([0, 1], [0, 1], ":", color=GREY, label="random guessing")
    axes[0].set_xlabel("False positive rate"); axes[0].set_ylabel("True positive rate")
    axes[0].set_title("ROC curve"); axes[0].legend(frameon=False, loc="lower right")
    axes[1].plot(rec, prec, color=BLUE, label=f"XGBoost (PR-AUC = {head['PR_AUC']:.3f})")
    axes[1].axhline(y2_te.mean(), linestyle=":", color=GREY, label=f"base rate ({y2_te.mean()*100:.2f}%)")
    axes[1].scatter([head["recall"]], [head["precision"]], color=RED, zorder=3,
                    label=f"chosen threshold ({t_best:.3f})")
    axes[1].set_xlabel("Recall"); axes[1].set_ylabel("Precision")
    axes[1].set_title("Precision-recall curve"); axes[1].legend(frameon=False)
    save(fig, "fig_roc_and_pr")

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(sw.threshold, sw.precision, color=GREY, label="precision")
    ax.plot(sw.threshold, sw.recall, "--", color=GREY, label="recall")
    ax.plot(sw.threshold, sw.f1, color=BLUE, linewidth=2, label="F1")
    ax.axvline(0.5, linestyle=":", color=GREY)
    ax.axvline(t_best, linestyle="--", color=RED, label=f"best F1 at {t_best:.3f}")
    ax.set_xlabel("Decision threshold"); ax.set_ylabel("Score")
    ax.set_title("How the threshold trades precision against recall")
    ax.legend(frameon=False)
    save(fig, "fig_threshold_sweep")

    frac_pos, mean_pred = calibration_curve(y2_te, b_prob, n_bins=10, strategy="quantile")
    pd.DataFrame({"mean_predicted": mean_pred, "observed_blunder_rate": frac_pos}).round(4) \
      .to_csv(OUT / "calibration_curve.csv", index=False)
    fig, ax = plt.subplots(figsize=(5, 4.6))
    ax.plot([0, 1], [0, 1], ":", color=GREY, label="perfectly calibrated")
    ax.plot(mean_pred, frac_pos, "o-", color=BLUE, label="XGBoost")
    ax.set_xlabel("Predicted blunder probability"); ax.set_ylabel("Observed blunder rate")
    ax.set_title("Calibration (10 equal-size bins)"); ax.legend(frameon=False)
    save(fig, "fig_calibration")

    test_df = pd.DataFrame({"speed": m_te["time_control"].astype(str).map(speed_class),
                            "elo": m_te["player_elo"], "y": y2_te, "p": b_prob,
                            "yq": y1_te, "pq": q_pred})
    test_df["band"] = pd.cut(test_df["elo"], [0, 1200, 1600, 2000, 4000],
                             labels=["<1200", "1200-1599", "1600-1999", "2000+"], right=False)
    rows = []
    for col in ["speed", "band"]:
        for name, g in test_df.groupby(col, observed=True):
            rows.append({"group_by": col, "group": name, "test_moves": len(g), "blunder_rate": g.y.mean(),
                         "AUC": roc_auc_score(g.y, g.p) if g.y.nunique() == 2 else np.nan,
                         "MAE": mean_absolute_error(g.yq, g.pq), "R2": r2_score(g.yq, g.pq)})
    pd.DataFrame(rows).round(4).to_csv(OUT / "test_results_by_group.csv", index=False)

    print("8/9  SHAP (2,000 test moves) - this is the slow part...")
    import shap
    sample = X_te.sample(N_SHAP, random_state=SEED)
    for name, model in [("quality", q_model), ("blunder", b_model)]:
        sv = shap.TreeExplainer(model).shap_values(sample)
        if isinstance(sv, list):
            sv = sv[1]
        imp = pd.Series(np.abs(sv).mean(axis=0), index=sample.columns).sort_values(ascending=False)
        corr = {c: (np.corrcoef(sample[c], sv[:, i])[0, 1] if sample[c].std() > 0 else np.nan)
                for i, c in enumerate(sample.columns)}
        pd.DataFrame({"mean_abs_shap": imp, "direction_corr_value_vs_shap": pd.Series(corr)}) \
          .sort_values("mean_abs_shap", ascending=False).round(4).to_csv(OUT / f"shap_{name}.csv")
        top = imp.head(10)[::-1]
        fig, ax = plt.subplots(figsize=(6.5, 4.2))
        ax.barh(top.index, top.values, color=BLUE)
        ax.set_xlabel("Mean |SHAP value|" + (" (quality points)" if name == "quality" else " (log-odds)"))
        ax.set_title(f"Top 10 features: {'decision quality' if name == 'quality' else 'blunder risk'}")
        save(fig, f"fig_shap_bar_{name}")
        plt.figure()
        shap.summary_plot(sv, sample, max_display=10, show=False)
        plt.title(f"SHAP values: {'decision quality' if name == 'quality' else 'blunder risk'}")
        plt.gcf().set_size_inches(7, 5)
        plt.tight_layout(); plt.savefig(OUT / f"fig_shap_beeswarm_{name}.png", dpi=200); plt.close("all")
        print(f"  saved fig_shap_beeswarm_{name}.png")

    print("9/9  Writing summary...")
    by_speed_out = by_speed.reset_index().to_dict(orient="records")
    summary["by_time_control"] = by_speed_out
    summary["runtime_minutes"] = round((time.time() - t0) / 60, 1)
    with open(OUT / "summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)
    print(json.dumps(summary["headline"], indent=2))
    print(json.dumps(summary["bootstrap_95ci"], indent=2))
    print(f"\nDone in {summary['runtime_minutes']} min. Outputs are in reports/paper_outputs/.")


if __name__ == "__main__":
    main()
