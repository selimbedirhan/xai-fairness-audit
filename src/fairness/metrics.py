"""
src/fairness/metrics.py

Algorithmic Fairness Metrics for binary classification.

Implements the four canonical group fairness criteria:
  1. Demographic Parity (Statistical Parity)
  2. Equalized Odds  (TPR + FPR parity across groups)
  3. Equal Opportunity (TPR parity only)
  4. Disparate Impact Ratio
  5. Calibration by group

Reference:
  Hardt, Price, Srebro (2016) — Equality of Opportunity in Supervised Learning
  Chouldechova (2017) — Fair Prediction with Disparate Impact
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import Dict


@dataclass
class GroupMetrics:
    """Per-group statistics."""
    name: str
    n:    int
    positive_rate: float    # P(Ŷ=1 | A=a)
    tpr: float              # P(Ŷ=1 | Y=1, A=a)  — True Positive Rate
    fpr: float              # P(Ŷ=1 | Y=0, A=a)  — False Positive Rate
    tnr: float              # P(Ŷ=0 | Y=0, A=a)
    fnr: float              # P(Ŷ=0 | Y=1, A=a)
    ppv: float              # P(Y=1 | Ŷ=1, A=a)  — Precision
    accuracy: float
    prevalence: float       # P(Y=1 | A=a)


@dataclass
class FairnessReport:
    """Full fairness audit result."""
    group_metrics: Dict[int, GroupMetrics]
    protected_labels: Dict[int, str]

    # ── Demographic Parity ─────────────────────────────────────────────────
    demographic_parity_difference: float   # should be close to 0
    demographic_parity_ratio: float        # disparate impact; should be ≥ 0.8

    # ── Equalized Odds ─────────────────────────────────────────────────────
    equalized_odds_tpr_diff: float         # TPR gap
    equalized_odds_fpr_diff: float         # FPR gap

    # ── Equal Opportunity ──────────────────────────────────────────────────
    equal_opportunity_diff: float          # same as TPR diff

    # ── Calibration ────────────────────────────────────────────────────────
    calibration_diff: float                # |PPV_0 - PPV_1|

    # ── Overall accuracy parity ────────────────────────────────────────────
    accuracy_parity_diff: float

    # ── Verdict ────────────────────────────────────────────────────────────
    violations: list = field(default_factory=list)

    def to_dataframe(self) -> pd.DataFrame:
        """Summary table for Streamlit display."""
        rows = []
        for gid, gm in self.group_metrics.items():
            rows.append({
                "Group": self.protected_labels.get(gid, str(gid)),
                "N": gm.n,
                "Prevalence": f"{gm.prevalence:.2%}",
                "Positive Rate": f"{gm.positive_rate:.2%}",
                "TPR (Recall)": f"{gm.tpr:.2%}",
                "FPR": f"{gm.fpr:.2%}",
                "Precision (PPV)": f"{gm.ppv:.2%}",
                "Accuracy": f"{gm.accuracy:.2%}",
            })
        return pd.DataFrame(rows)


def _safe_div(a: float, b: float, default: float = 0.0) -> float:
    return a / b if b != 0 else default


def compute_group_metrics(y_true: np.ndarray, y_pred: np.ndarray,
                          protected: np.ndarray,
                          protected_labels: dict) -> Dict[int, GroupMetrics]:
    metrics = {}
    for gid in np.unique(protected):
        mask     = protected == gid
        yt, yp   = y_true[mask], y_pred[mask]
        n        = int(mask.sum())
        pos_rate = float(yp.mean())
        prev     = float(yt.mean())

        tp = int(((yp == 1) & (yt == 1)).sum())
        tn = int(((yp == 0) & (yt == 0)).sum())
        fp = int(((yp == 1) & (yt == 0)).sum())
        fn = int(((yp == 0) & (yt == 1)).sum())

        tpr = _safe_div(tp, tp + fn)
        fpr = _safe_div(fp, fp + tn)
        tnr = _safe_div(tn, tn + fp)
        fnr = _safe_div(fn, fn + tp)
        ppv = _safe_div(tp, tp + fp)
        acc = _safe_div(tp + tn, n)

        metrics[int(gid)] = GroupMetrics(
            name=protected_labels.get(int(gid), str(gid)),
            n=n, positive_rate=pos_rate,
            tpr=tpr, fpr=fpr, tnr=tnr, fnr=fnr,
            ppv=ppv, accuracy=acc, prevalence=prev
        )
    return metrics


def audit(y_true: np.ndarray, y_pred: np.ndarray,
          protected: np.ndarray, protected_labels: dict,
          privileged_group: int = 0) -> FairnessReport:
    """
    Full fairness audit.

    Parameters
    ----------
    y_true           : ground truth labels
    y_pred           : predicted labels (binary)
    protected        : protected attribute array (integer-coded)
    protected_labels : {0: 'Group A', 1: 'Group B'}
    privileged_group : group id considered 'privileged' (default 0)

    Returns
    -------
    FairnessReport dataclass
    """
    groups = np.unique(protected)
    assert len(groups) == 2, "Currently supports exactly 2 groups."

    gm = compute_group_metrics(y_true, y_pred, protected, protected_labels)

    priv = privileged_group
    unpriv = [g for g in groups if g != privileged_group][0]

    # ── Demographic Parity ────────────────────────────────────────────────
    dp_diff = gm[unpriv].positive_rate - gm[priv].positive_rate
    dp_ratio = _safe_div(gm[unpriv].positive_rate, gm[priv].positive_rate)

    # ── Equalized Odds ────────────────────────────────────────────────────
    tpr_diff = gm[unpriv].tpr - gm[priv].tpr
    fpr_diff = gm[unpriv].fpr - gm[priv].fpr

    # ── Calibration ───────────────────────────────────────────────────────
    cal_diff = abs(gm[unpriv].ppv - gm[priv].ppv)

    # ── Accuracy parity ───────────────────────────────────────────────────
    acc_diff = abs(gm[unpriv].accuracy - gm[priv].accuracy)

    # ── Detect violations ─────────────────────────────────────────────────
    THRESHOLD_DP   = 0.05    # ±5% acceptable demographic parity gap
    THRESHOLD_EO   = 0.05    # ±5% TPR/FPR gap
    THRESHOLD_DI   = 0.80    # disparate impact < 0.8 → violation (4/5 rule)
    THRESHOLD_CAL  = 0.05

    violations = []
    if abs(dp_diff) > THRESHOLD_DP:
        violations.append(
            f"⚠️ Demographic Parity violated: gap = {dp_diff:+.1%} "
            f"(threshold ±{THRESHOLD_DP:.0%})"
        )
    if dp_ratio < THRESHOLD_DI:
        violations.append(
            f"⚠️ Disparate Impact (4/5 Rule) violated: ratio = {dp_ratio:.3f} "
            f"(threshold ≥ {THRESHOLD_DI})"
        )
    if abs(tpr_diff) > THRESHOLD_EO:
        violations.append(
            f"⚠️ Equal Opportunity violated: TPR gap = {tpr_diff:+.1%} "
            f"(threshold ±{THRESHOLD_EO:.0%})"
        )
    if abs(fpr_diff) > THRESHOLD_EO:
        violations.append(
            f"⚠️ Equalized Odds (FPR) violated: FPR gap = {fpr_diff:+.1%} "
            f"(threshold ±{THRESHOLD_EO:.0%})"
        )
    if cal_diff > THRESHOLD_CAL:
        violations.append(
            f"⚠️ Calibration disparity: PPV gap = {cal_diff:.1%} "
            f"(threshold {THRESHOLD_CAL:.0%})"
        )

    if not violations:
        violations.append("✅ No violations detected at the defined thresholds.")

    return FairnessReport(
        group_metrics=gm,
        protected_labels=protected_labels,
        demographic_parity_difference=dp_diff,
        demographic_parity_ratio=dp_ratio,
        equalized_odds_tpr_diff=tpr_diff,
        equalized_odds_fpr_diff=fpr_diff,
        equal_opportunity_diff=tpr_diff,
        calibration_diff=cal_diff,
        accuracy_parity_diff=acc_diff,
        violations=violations
    )


def calibration_curve_by_group(y_true: np.ndarray, y_prob: np.ndarray,
                                protected: np.ndarray,
                                protected_labels: dict,
                                n_bins: int = 10) -> pd.DataFrame:
    """
    Computes calibration curve data per group.
    Returns a DataFrame suitable for Plotly line chart.
    """
    from sklearn.calibration import calibration_curve
    rows = []
    for gid in np.unique(protected):
        mask = protected == gid
        if mask.sum() < 20:
            continue
        prob_true, prob_pred = calibration_curve(
            y_true[mask], y_prob[mask], n_bins=n_bins, strategy="uniform"
        )
        for pt, pp in zip(prob_true, prob_pred):
            rows.append({
                "Group": protected_labels.get(int(gid), str(gid)),
                "Mean Predicted Probability": float(pp),
                "Fraction of Positives": float(pt)
            })
    return pd.DataFrame(rows)
