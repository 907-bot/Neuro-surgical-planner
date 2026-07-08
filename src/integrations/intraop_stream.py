"""
Adapters for intraoperative MEP/SEP/EEG streams.

The adapters normalize vendor/device payloads into the physiology monitor's
channel dictionary. Real device clients can call IntraoperativeSignalStream.ingest
as samples arrive over serial, TCP, HL7, or a vendor SDK.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, List, Optional

from src.simulation.snn_physiology import IntraoperativeMonitor, IntraoperativeState


@dataclass
class NeurophysiologySample:
    timestamp_ms: float
    mep_amplitude_uv: Optional[float] = None
    sep_amplitude_uv: Optional[float] = None
    eeg_bis: Optional[float] = None
    eeg_suppression_ratio: Optional[float] = None
    vitals: Optional[Dict[str, float]] = None

    def to_dict(self) -> Dict:
        return asdict(self)


class IntraoperativeSignalStream:
    """Combines MEP/SEP/EEG samples with the SNN physiology monitor."""

    def __init__(self, monitor: Optional[IntraoperativeMonitor] = None):
        self.monitor = monitor or IntraoperativeMonitor()
        self.samples: List[NeurophysiologySample] = []

    def ingest(self, sample: NeurophysiologySample) -> IntraoperativeState:
        self.samples.append(sample)
        vitals = dict(sample.vitals or {})
        vitals.update(self._neuro_to_vitals(sample))
        return self.monitor.update(vitals, timestamp_ms=sample.timestamp_ms)

    def _neuro_to_vitals(self, sample: NeurophysiologySample) -> Dict[str, float]:
        mapped: Dict[str, float] = {}
        if sample.mep_amplitude_uv is not None:
            mapped["mep_amplitude_uv"] = sample.mep_amplitude_uv
            if sample.mep_amplitude_uv < 50:
                mapped.setdefault("cerebral_blood_flow", 25.0)
        if sample.sep_amplitude_uv is not None:
            mapped["sep_amplitude_uv"] = sample.sep_amplitude_uv
            if sample.sep_amplitude_uv < 0.5:
                mapped.setdefault("spo2", 91.0)
        if sample.eeg_bis is not None:
            mapped["eeg_bis"] = sample.eeg_bis
        if sample.eeg_suppression_ratio is not None:
            mapped["eeg_suppression_ratio"] = sample.eeg_suppression_ratio
            if sample.eeg_suppression_ratio > 0.4:
                mapped.setdefault("cerebral_blood_flow", 28.0)
        return mapped
