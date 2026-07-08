"""
src/causal/vital_monitor.py
Intraoperative Vital Stream Hazard Monitor — compares actual patient telemetry
against predicted SCM trajectories to trigger warning alerts.
"""

from __future__ import annotations

import numpy as np
from copy import deepcopy
from typing import Dict, List, Any, Optional
from src.causal.scm import BrainTumorSCM
from src.causal.clinical_validator import Units

class IntraoperativeVitalMonitor:
    """
    Monitors patient vital sign streams (e.g., ICP, Cerebral Blood Flow) in real-time.
    Compares the incoming clinical values with SCM-predicted trajectories and triggers
    alerts if deviations exceed tolerance corridors (e.g. indicating surgical complications).
    """

    def __init__(self, tolerance_sd: float = 2.0):
        """
        Args:
            tolerance_sd: Number of standard deviations allowed before triggering an alert.
        """
        self.tolerance_sd = tolerance_sd

    def evaluate_vital_stream(
        self,
        scm: BrainTumorSCM,
        surgical_event: Dict[str, float],
        time_points: List[float],
        actual_icp: List[float],  # in mmHg
        actual_cbf: List[float],  # in mL/100g/min
    ) -> Dict[str, Any]:
        """
        Evaluates a patient's telemetry stream against predicted SCM corridors.
        
        Returns:
            Dict containing:
                - 'time_points': List of evaluation time points
                - 'predicted_icp_mean': Expected SCM ICP (mmHg)
                - 'predicted_icp_sd': Expected SCM ICP SD (mmHg)
                - 'predicted_cbf_mean': Expected SCM CBF (mL/100g/min)
                - 'predicted_cbf_sd': Expected SCM CBF SD (mL/100g/min)
                - 'alerts': List of clinical hazard alerts triggered
                - 'has_anomaly': Boolean if any alert is active
        """
        alerts = []
        has_anomaly = False
        
        icp_predicted_means = []
        icp_predicted_sds = []
        cbf_predicted_means = []
        cbf_predicted_sds = []

        # Run multiple simulations (e.g. 50) to estimate mean and standard deviation
        n_runs = 50
        simulated_trajectories = []
        
        for _ in range(n_runs):
            # Create a clean copy of the SCM for this stochastic simulation run
            scm_run = deepcopy(scm)
            traj = scm_run.simulate_trajectory(surgical_event, time_points=time_points, noise=True)
            simulated_trajectories.append(traj)

        # For each timepoint, compute the mean and SD in clinical units
        for i, t in enumerate(time_points):
            icp_vals_scm = [run[i]["intracranial_pressure"] for run in simulated_trajectories]
            cbf_vals_scm = [run[i]["blood_flow"] for run in simulated_trajectories]

            # Convert SCM [0, 1] to clinical units
            icp_vals_clinical = [Units.to_clinical("intracranial_pressure", val) for val in icp_vals_scm]
            cbf_vals_clinical = [Units.to_clinical("blood_flow", val) for val in cbf_vals_scm]

            icp_mean = float(np.mean(icp_vals_clinical))
            icp_sd = float(np.std(icp_vals_clinical))
            # Establish a minimum standard deviation floor to avoid divide-by-zero or overly narrow corridors
            icp_sd = max(icp_sd, 1.5)  # 1.5 mmHg floor

            cbf_mean = float(np.mean(cbf_vals_clinical))
            cbf_sd = float(np.std(cbf_vals_clinical))
            cbf_sd = max(cbf_sd, 2.5)  # 2.5 mL/100g/min floor

            icp_predicted_means.append(icp_mean)
            icp_predicted_sds.append(icp_sd)
            cbf_predicted_means.append(cbf_mean)
            cbf_predicted_sds.append(cbf_sd)

            # Compare actual vitals if provided
            act_icp = actual_icp[i]
            act_cbf = actual_cbf[i]

            # ICP checks (Hypertension)
            icp_z = (act_icp - icp_mean) / icp_sd
            if icp_z > self.tolerance_sd:
                alerts.append({
                    "time_hour": float(t),
                    "parameter": "intracranial_pressure",
                    "severity": "CRITICAL" if icp_z > self.tolerance_sd + 1.0 else "WARNING",
                    "message": f"Raised ICP: observed {act_icp:.1f} mmHg, expected {icp_mean:.1f} ± {self.tolerance_sd * icp_sd:.1f} mmHg.",
                    "code": "CRITICAL_HYPERTENSION_ALERT" if icp_z > self.tolerance_sd + 1.0 else "HIGH_ICP_WARNING"
                })
                has_anomaly = True

            # CBF checks (Hypoperfusion / Ischemia)
            cbf_z = (cbf_mean - act_cbf) / cbf_sd  # Positive z means actual is lower than mean
            if cbf_z > self.tolerance_sd:
                alerts.append({
                    "time_hour": float(t),
                    "parameter": "blood_flow",
                    "severity": "CRITICAL" if act_cbf < 20.0 else "WARNING",  # Ischemic threshold is 20 mL/100g/min
                    "message": f"Hypoperfusion: observed {act_cbf:.1f} mL/100g/min, expected {cbf_mean:.1f} ± {self.tolerance_sd * cbf_sd:.1f}.",
                    "code": "ISCHEMIC_ALERT" if act_cbf < 20.0 else "LOW_CBF_WARNING"
                })
                has_anomaly = True

        return {
            "time_points": time_points,
            "predicted_icp_mean": icp_predicted_means,
            "predicted_icp_sd": icp_predicted_sds,
            "predicted_cbf_mean": cbf_predicted_means,
            "predicted_cbf_sd": cbf_predicted_sds,
            "actual_icp": actual_icp,
            "actual_cbf": actual_cbf,
            "alerts": alerts,
            "has_anomaly": has_anomaly
        }
