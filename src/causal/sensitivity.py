"""
src/causal/sensitivity.py
Causal Sensitivity Analysis — implements Rosenbaum-style sensitivity bounds
for surgical plan outcomes under unobserved confounding (Gamma).
"""

from __future__ import annotations

import numpy as np
from copy import deepcopy
from typing import Dict, List, Tuple
from src.causal.scm import BrainTumorSCM
from src.causal.do_calculus import DoCalculusEngine, SurgicalAction

class CausalSensitivityAnalysis:
    """
    Computes Rosenbaum-style sensitivity bounds for surgical plans.
    Varying Gamma (1.0 to 2.0) represents the strength of an unobserved confounder.
    Outputs upper and lower bounds of the expected recovery score.
    """

    def __init__(self, scm: BrainTumorSCM):
        self.scm = scm

    def compute_bounds(
        self,
        actions: List[SurgicalAction],
        gamma_range: List[float] = None,
    ) -> List[Dict[str, float]]:
        """
        Compute recovery score bounds for a list of Gamma values.
        
        Args:
            actions: Sequence of surgical actions representing the plan.
            gamma_range: List of Gamma values to evaluate (defaults to [1.0, 1.1, ..., 2.0]).
            
        Returns:
            A list of dicts containing 'gamma', 'lower_bound', 'upper_bound', and 'expected_recovery'.
        """
        if gamma_range is None:
            gamma_range = [round(x, 2) for x in np.arange(1.0, 2.1, 0.1)]

        results = []
        
        # Base SCM evaluation with no confounding (Gamma = 1.0)
        scm_base = deepcopy(self.scm)
        engine_base = DoCalculusEngine(scm_base)
        for act in actions:
            engine_base.intervene(act, noise=False)
        base_state = scm_base.evaluate(noise=False)
        expected_recovery = base_state.get("recovery_score", 0.0)

        # Variables influencing recovery (directly or indirectly)
        # We shift exogenous noise of intermediate nodes by ln(gamma) * noise_std
        # higher is better for: blood_flow, oxygen_saturation, neural_function, recovery_score
        # lower is better for: intracranial_pressure, edema_volume, vascular_compression, surgical_risk
        
        positive_vars = {"blood_flow", "oxygen_saturation", "neural_function", "recovery_score"}
        negative_vars = {"intracranial_pressure", "edema_volume", "vascular_compression", "surgical_risk", "mass_effect"}

        for gamma in gamma_range:
            if gamma == 1.0:
                results.append({
                    "gamma": 1.0,
                    "lower_bound": expected_recovery,
                    "upper_bound": expected_recovery,
                    "expected_recovery": expected_recovery
                })
                continue

            ln_gamma = np.log(gamma)

            # Lower Bound: shift noise to worsen recovery
            scm_lower = deepcopy(self.scm)
            engine_lower = DoCalculusEngine(scm_lower)
            for act in actions:
                engine_lower.intervene(act, noise=False)
            
            # Apply shifts in structural equations
            self._apply_confounding_shifts(scm_lower, ln_gamma, shift_direction="worsen", positive_vars=positive_vars, negative_vars=negative_vars)
            lower_state = scm_lower.evaluate(noise=False)
            lower_recovery = lower_state.get("recovery_score", 0.0)

            # Upper Bound: shift noise to improve recovery
            scm_upper = deepcopy(self.scm)
            engine_upper = DoCalculusEngine(scm_upper)
            for act in actions:
                engine_upper.intervene(act, noise=False)
            
            self._apply_confounding_shifts(scm_upper, ln_gamma, shift_direction="improve", positive_vars=positive_vars, negative_vars=negative_vars)
            upper_state = scm_upper.evaluate(noise=False)
            upper_recovery = upper_state.get("recovery_score", 0.0)

            results.append({
                "gamma": float(gamma),
                "lower_bound": float(np.clip(lower_recovery, 0.0, 1.0)),
                "upper_bound": float(np.clip(upper_recovery, 0.0, 1.0)),
                "expected_recovery": float(expected_recovery)
            })

        return results

    def _apply_confounding_shifts(
        self,
        scm: BrainTumorSCM,
        ln_gamma: float,
        shift_direction: str,
        positive_vars: set,
        negative_vars: set
    ):
        """Helper to shift the evaluation of structural equations by ln_gamma."""
        for var_name, eq in scm.equations.items():
            # Estimate standard deviation of noise for this equation (default 0.02 if zero/none)
            std = eq.noise_std if (hasattr(eq, "noise_std") and eq.noise_std > 0) else 0.02
            shift_magnitude = ln_gamma * std

            # Determine direction of shift
            if shift_direction == "worsen":
                # To worsen recovery, we decrease positive variables and increase negative variables
                if var_name in positive_vars:
                    shift = -shift_magnitude
                elif var_name in negative_vars:
                    shift = shift_magnitude
                else:
                    shift = 0.0
            else:  # improve
                if var_name in positive_vars:
                    shift = shift_magnitude
                elif var_name in negative_vars:
                    shift = -shift_magnitude
                else:
                    shift = 0.0

            # Wrap the original equation function to inject the shift
            original_fn = eq.fn
            def confounded_fn(p: Dict[str, float], n: float, s=shift, orig=original_fn) -> float:
                return orig(p, n + s)
            
            eq.fn = confounded_fn
