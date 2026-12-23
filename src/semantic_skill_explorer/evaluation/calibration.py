"""Out-of-fold probabilistic score calibration, threshold-free PR-AUC, ECE, Brier, and operating points."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    fbeta_score,
    precision_score,
    recall_score,
)


@dataclass
class ScoreCalibrator:
    """Calibrates arbitrary retriever scores (BM25, cosine, RRF, logits) onto [0, 1] probabilities.

    Must ALWAYS be fitted strictly on development folds (`dev_cv`), never on held-out test data.
    """

    method: Literal["platt", "isotonic"] = "platt"
    _model: Any = None
    _constant_prob: float | None = None
    is_fitted: bool = False

    def fit(self, scores: np.ndarray, y_true: np.ndarray) -> ScoreCalibrator:
        s = np.asarray(scores, dtype=float).reshape(-1)
        y = np.asarray(y_true, dtype=int).reshape(-1)
        if s.size != y.size:
            raise ValueError(f"scores ({s.size}) and y_true ({y.size}) length mismatch.")
        if s.size == 0:
            self._constant_prob = 0.0
            self.is_fitted = True
            return self

        unique_y = np.unique(y)
        if unique_y.size < 2 or float(np.std(s)) < 1e-12:
            self._constant_prob = float(np.mean(y))
            self.is_fitted = True
            return self

        self._constant_prob = None
        if self.method == "isotonic":
            iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
            iso.fit(s, y.astype(float))
            self._model = iso
        else:
            lr = LogisticRegression(solver="lbfgs", max_iter=500)
            lr.fit(s.reshape(-1, 1), y)
            self._model = lr

        self.is_fitted = True
        return self

    def predict_proba(self, scores: np.ndarray) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError("ScoreCalibrator must be fitted before predict_proba().")
        s = np.asarray(scores, dtype=float).reshape(-1)
        if s.size == 0:
            return np.zeros((0,), dtype=float)
        if self._constant_prob is not None:
            return np.full((s.size,), self._constant_prob, dtype=float)
        if self.method == "isotonic":
            probs = np.asarray(self._model.predict(s), dtype=float)
            return np.clip(probs, 0.0, 1.0)
        probs = self._model.predict_proba(s.reshape(-1, 1))[:, 1]
        return np.clip(np.asarray(probs, dtype=float), 0.0, 1.0)


@dataclass
class PerSkillCalibrator:
    """Fits an independent probabilistic calibrator per ESCO skill on dev folds."""

    method: Literal["platt", "isotonic"] = "platt"
    calibrators: dict[str, ScoreCalibrator] = field(default_factory=dict)
    fallback_calibrator: ScoreCalibrator = field(default_factory=ScoreCalibrator)

    def fit(
        self,
        scores: np.ndarray,
        y_true: np.ndarray,
        skill_ids: list[str],
    ) -> PerSkillCalibrator:
        s = np.asarray(scores, dtype=float)
        y = np.asarray(y_true, dtype=int)
        if not (s.size == y.size == len(skill_ids)):
            raise ValueError("scores, y_true, and skill_ids must have identical length.")

        self.fallback_calibrator = ScoreCalibrator(method=self.method).fit(s, y)
        self.calibrators = {}
        for sid in sorted(set(skill_ids)):
            mask = np.array([item == sid for item in skill_ids], dtype=bool)
            self.calibrators[sid] = ScoreCalibrator(method=self.method).fit(s[mask], y[mask])
        return self

    def predict_proba(self, scores: np.ndarray, skill_ids: list[str]) -> np.ndarray:
        s = np.asarray(scores, dtype=float)
        if s.size != len(skill_ids):
            raise ValueError("scores and skill_ids must have identical length.")
        probs = np.zeros((s.size,), dtype=float)
        for sid in sorted(set(skill_ids)):
            mask = np.array([item == sid for item in skill_ids], dtype=bool)
            cal = self.calibrators.get(sid, self.fallback_calibrator)
            probs[mask] = cal.predict_proba(s[mask])
        return probs


def compute_ece(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    """Expected Calibration Error (ECE) over uniform [0, 1] probability bins."""
    y = np.asarray(y_true, dtype=float).reshape(-1)
    p = np.clip(np.asarray(probs, dtype=float).reshape(-1), 0.0, 1.0)
    if y.size == 0:
        return 0.0
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = float(y.size)
    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        if i == n_bins - 1:
            mask = (p >= lo) & (p <= hi)
        else:
            mask = (p >= lo) & (p < hi)
        count = int(np.sum(mask))
        if count == 0:
            continue
        avg_conf = float(np.mean(p[mask]))
        avg_acc = float(np.mean(y[mask]))
        ece += (count / n) * abs(avg_acc - avg_conf)
    return float(ece)


def compute_calibration_metrics(
    y_true: list[int] | np.ndarray,
    probs: list[float] | np.ndarray,
    raw_scores: list[float] | np.ndarray | None = None,
    n_bins: int = 10,
) -> dict[str, float]:
    """Compute threshold-free PR-AUC (Average Precision), Brier score, and ECE."""
    y = np.asarray(y_true, dtype=int).reshape(-1)
    p = np.clip(np.asarray(probs, dtype=float).reshape(-1), 0.0, 1.0)
    if y.size == 0:
        return {"pr_auc": 0.0, "pr_auc_calibrated": 0.0, "brier_score": 0.0, "ece": 0.0}

    has_both = np.unique(y).size >= 2
    pr_auc_cal = float(average_precision_score(y, p)) if has_both else 0.0
    if raw_scores is not None and has_both:
        raw_arr = np.asarray(raw_scores, dtype=float).reshape(-1)
        pr_auc_raw = float(average_precision_score(y, raw_arr))
    else:
        pr_auc_raw = pr_auc_cal

    return {
        "pr_auc": pr_auc_raw,
        "pr_auc_calibrated": pr_auc_cal,
        "brier_score": float(brier_score_loss(y, p)),
        "ece": compute_ece(y, p, n_bins=n_bins),
    }


def tune_fbeta_threshold_on_dev(
    probs: np.ndarray,
    y_true: np.ndarray,
    beta: float = 1.0,
) -> float:
    """Select probability threshold maximizing positive-class F-beta strictly on dev data."""
    p = np.asarray(probs, dtype=float).reshape(-1)
    y = np.asarray(y_true, dtype=int).reshape(-1)
    if p.size == 0:
        return 0.5
    if int(np.sum(y == 1)) == 0:
        return 1.0
    if int(np.sum(y == 1)) == y.size:
        return 0.0

    grid = np.unique(np.concatenate([np.linspace(0.02, 0.98, 97), np.quantile(p, np.linspace(0.05, 0.99, 40))]))
    best_thresh = 0.5
    best_score = -1.0
    for thr in grid:
        preds = (p >= thr).astype(int)
        val = float(fbeta_score(y, preds, beta=beta, pos_label=1, zero_division=0))
        if val > best_score:
            best_score = val
            best_thresh = float(thr)
    return best_thresh


def select_operating_points_on_dev(
    dev_probs: np.ndarray,
    dev_y: np.ndarray,
    eval_probs: np.ndarray | None = None,
    eval_y: np.ndarray | None = None,
    eval_explicitness: list[str] | None = None,
) -> dict[str, dict[str, float | None]]:
    """Calibrate 3 transparent operating points on dev and optionally score on held-out eval.

    - `balanced_f1` (beta=1.0): standard scientific balance.
    - `high_recall_f2` (beta=2.0): human-in-the-loop review mode prioritizing implicit evidence recall.
    - `high_precision_f05` (beta=0.5): conservative high-confidence evidence mode.
    """
    specs = {
        "balanced_f1": 1.0,
        "high_recall_f2": 2.0,
        "high_precision_f05": 0.5,
    }
    target_p = np.asarray(eval_probs if eval_probs is not None else dev_probs, dtype=float)
    target_y = np.asarray(eval_y if eval_y is not None else dev_y, dtype=int)

    report: dict[str, dict[str, float | None]] = {}
    for name, beta in specs.items():
        thr = tune_fbeta_threshold_on_dev(dev_probs, dev_y, beta=beta)
        preds = (target_p >= thr).astype(int)
        imp_rec: float | None = None
        if eval_explicitness is not None:
            imp_mask = [
                i for i, (t, ex) in enumerate(zip(target_y, eval_explicitness))
                if int(t) == 1 and (ex or "").lower() == "implicit"
            ]
            if imp_mask:
                imp_rec = float(np.mean([preds[i] == 1 for i in imp_mask]))

        report[name] = {
            "beta": beta,
            "threshold_prob": round(thr, 4),
            "precision_pos": round(float(precision_score(target_y, preds, pos_label=1, zero_division=0)), 4),
            "recall_pos": round(float(recall_score(target_y, preds, pos_label=1, zero_division=0)), 4),
            "f_beta": round(float(fbeta_score(target_y, preds, beta=beta, pos_label=1, zero_division=0)), 4),
            "f1_pos": round(float(fbeta_score(target_y, preds, beta=1.0, pos_label=1, zero_division=0)), 4),
            "implicit_recall": round(imp_rec, 4) if imp_rec is not None else None,
        }
    return report
