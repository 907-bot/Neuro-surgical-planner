"""
Retrospective validation and calibration for surgical outcome datasets.

Expected CSV columns:
patient_id,blood_loss_ml,nerve_damage, recovery_score,mortality,icu_days,
pred_blood_loss_ml,pred_nerve_damage_prob,pred_recovery_score,
pred_mortality_risk,pred_icu_days
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List

import numpy as np

try:
    import pandas as pd
    from sklearn.calibration import calibration_curve
    from sklearn.metrics import brier_score_loss, mean_absolute_error, roc_auc_score
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False


@dataclass
class ValidationReport:
    n_cases: int
    ready_for_clinical_claims: bool
    metrics: Dict[str, float]
    warnings: List[str]

    def to_dict(self) -> Dict:
        return asdict(self)


class RetrospectiveValidator:
    """Evaluate model predictions against historical surgical outcomes."""

    MIN_CASES = 100

    def validate_csv(self, csv_path: str) -> ValidationReport:
        if not SKLEARN_AVAILABLE:
            raise RuntimeError("pandas and scikit-learn are required for retrospective validation.")

        path = Path(csv_path)
        if not path.exists():
            raise FileNotFoundError(path)

        df = pd.read_csv(path)
        required = {
            "patient_id",
            "blood_loss_ml",
            "nerve_damage",
            "recovery_score",
            "mortality",
            "icu_days",
            "pred_blood_loss_ml",
            "pred_nerve_damage_prob",
            "pred_recovery_score",
            "pred_mortality_risk",
            "pred_icu_days",
        }
        missing = sorted(required - set(df.columns))
        if missing:
            raise ValueError(f"Missing retrospective validation columns: {missing}")

        metrics = {
            "blood_loss_mae_ml": float(mean_absolute_error(df["blood_loss_ml"], df["pred_blood_loss_ml"])),
            "recovery_score_mae": float(mean_absolute_error(df["recovery_score"], df["pred_recovery_score"])),
            "icu_days_mae": float(mean_absolute_error(df["icu_days"], df["pred_icu_days"])),
            "nerve_damage_brier": float(brier_score_loss(df["nerve_damage"], df["pred_nerve_damage_prob"])),
            "mortality_brier": float(brier_score_loss(df["mortality"], df["pred_mortality_risk"])),
        }
        metrics["nerve_damage_auc"] = _safe_auc(df["nerve_damage"], df["pred_nerve_damage_prob"])
        metrics["mortality_auc"] = _safe_auc(df["mortality"], df["pred_mortality_risk"])

        warnings = []
        if len(df) < self.MIN_CASES:
            warnings.append(f"Need at least {self.MIN_CASES} retrospective cases; found {len(df)}.")
        for col in ["nerve_damage", "mortality"]:
            if df[col].nunique() < 2:
                warnings.append(f"{col} has only one class; AUC is not clinically informative.")

        # ── Data source gate: only real IRB-approved outcomes can claim clinical readiness ──
        irb_approved = False
        if "data_source" in df.columns:
            irb_approved = (df["data_source"] == "irb_approved").all()
            if not irb_approved:
                unique_sources = df["data_source"].unique().tolist()
                warnings.append(
                    f"Data source is not IRB-approved outcome data (found: {unique_sources}). "
                    "ready_for_clinical_claims requires data_source='irb_approved' for all rows. "
                    "Current data is simulation/weak-label derived and does not constitute "
                    "validated retrospective surgical evidence."
                )
        else:
            warnings.append(
                "CSV missing 'data_source' column. "
                "Cannot verify IRB approval status. Treating as non-clinical."
            )

        ready = (
            len(df) >= self.MIN_CASES
            and irb_approved
            and not warnings
        )
        return ValidationReport(n_cases=len(df), ready_for_clinical_claims=ready, metrics=metrics, warnings=warnings)

    def calibration_bins(self, csv_path: str, outcome: str = "mortality", n_bins: int = 10) -> Dict:
        if not SKLEARN_AVAILABLE:
            raise RuntimeError("pandas and scikit-learn are required for calibration.")
        df = pd.read_csv(csv_path)
        pred_col = f"pred_{outcome}_risk" if outcome == "mortality" else f"pred_{outcome}_prob"
        if outcome not in df or pred_col not in df:
            raise ValueError(f"CSV must include {outcome} and {pred_col}")
        observed, predicted = calibration_curve(df[outcome], df[pred_col], n_bins=n_bins, strategy="uniform")
        return {"outcome": outcome, "mean_predicted": predicted.tolist(), "fraction_observed": observed.tolist()}


def _safe_auc(y_true, y_pred) -> float:
    try:
        if len(set(np.asarray(y_true).astype(int))) < 2:
            return 0.0
        return float(roc_auc_score(y_true, y_pred))
    except Exception:
        return 0.0
