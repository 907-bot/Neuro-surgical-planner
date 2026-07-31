"""
Simulated intraoperative neurophysiology devices (MEP / SEP / EEG).

Produces vendor-style payloads similar to NIM Eclipse / Cadwell Cascade when
monitoring a patient under general anesthesia. Use when physical IONM hardware
is unavailable for development and integration testing.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Dict, List, Optional

import numpy as np

from src.integrations.intraop_stream import IntraoperativeSignalStream, NeurophysiologySample


class SurgeryPhase(str, Enum):
    INDUCTION = "induction"
    BASELINE = "baseline"
    RESECTION = "resection"
    VASCULAR_EVENT = "vascular_event"
    RECOVERY = "recovery"


@dataclass
class ChannelTrace:
    name: str
    amplitude_uv: float
    latency_ms: float
    waveform_uv: List[float]
    status: str  # NORMAL | WARNING | CRITICAL | ABSENT

    def to_dict(self) -> Dict:
        return asdict(self)


@dataclass
class DeviceFrame:
    device: str
    vendor: str
    timestamp_ms: float
    phase: str
    channels: Dict[str, Dict]
    eeg_bis: float
    eeg_suppression_ratio: float
    vitals: Dict[str, float] = field(default_factory=dict)
    alerts: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict:
        return asdict(self)


class NeurophysiologyDeviceSimulator:
    """
    Generates human-like MEP/SEP/EEG traces across a craniotomy timeline.

    Typical awake baseline (not used under GA):
      MEP 800–1500 µV, SEP 0.8–2.5 µV

    Under anesthesia with IONM:
      MEP 400–1200 µV stable; drops to 20–400 during nerve stretch;
      SEP 0.5–1.8 µV; drops below 0.5 during ischemia
      BIS 40–60; suppression ratio 0–0.35
    """

    DEVICE_NAME = "NIM-Eclipse-Simulator"
    VENDOR = "Medtronic-Compatible-Dev"

    MEP_CHANNELS = ["mep_left_tibialis", "mep_right_tibialis", "mep_left_abductor", "mep_right_abductor"]
    SEP_CHANNELS = ["sep_median_left", "sep_posterior_tibial_right"]

    def __init__(self, seed: int = 7, sample_rate_hz: float = 1000.0, window_ms: float = 20.0):
        self.rng = np.random.RandomState(seed)
        self.sample_rate_hz = sample_rate_hz
        self.window_ms = window_ms
        self.elapsed_ms = 0.0
        self.phase = SurgeryPhase.INDUCTION
        self.stream = IntraoperativeSignalStream()

    def reset(self, seed: Optional[int] = None):
        if seed is not None:
            self.rng = np.random.RandomState(seed)
        self.elapsed_ms = 0.0
        self.phase = SurgeryPhase.INDUCTION
        self.stream = IntraoperativeSignalStream()

    def advance(self, dt_ms: float = 100.0) -> DeviceFrame:
        self.elapsed_ms += dt_ms
        self.phase = self._phase_at(self.elapsed_ms)
        return self.frame_at(self.elapsed_ms)

    def stream_surgery(
        self,
        duration_ms: int = 120_000,
        dt_ms: float = 100.0,
        tumor_resection_start_ms: int = 30_000,
        vascular_event_ms: Optional[int] = 75_000,
    ) -> List[DeviceFrame]:
        frames: List[DeviceFrame] = []
        t = 0.0
        while t <= duration_ms:
            self.phase = self._phase_at(t, tumor_resection_start_ms, vascular_event_ms)
            frames.append(self._build_frame(t, tumor_resection_start_ms, vascular_event_ms))
            t += dt_ms
        self.elapsed_ms = t
        return frames

    def frame_at(self, timestamp_ms: float) -> DeviceFrame:
        return self._build_frame(timestamp_ms)

    def ingest_frame(self, frame: DeviceFrame):
        """Push a simulated device frame through the intraoperative monitor."""
        mep_vals = [c["amplitude_uv"] for k, c in frame.channels.items() if k.startswith("mep_")]
        sep_vals = [c["amplitude_uv"] for k, c in frame.channels.items() if k.startswith("sep_")]
        sample = NeurophysiologySample(
            timestamp_ms=frame.timestamp_ms,
            mep_amplitude_uv=float(np.mean(mep_vals)) if mep_vals else None,
            sep_amplitude_uv=float(np.mean(sep_vals)) if sep_vals else None,
            eeg_bis=frame.eeg_bis,
            eeg_suppression_ratio=frame.eeg_suppression_ratio,
            vitals=frame.vitals,
        )
        return self.stream.ingest(sample)

    def _phase_at(
        self,
        t_ms: float,
        resection_start_ms: int = 30_000,
        vascular_event_ms: Optional[int] = 75_000,
    ) -> SurgeryPhase:
        if t_ms < 5_000:
            return SurgeryPhase.INDUCTION
        if t_ms < resection_start_ms:
            return SurgeryPhase.BASELINE
        if vascular_event_ms and vascular_event_ms <= t_ms < vascular_event_ms + 8_000:
            return SurgeryPhase.VASCULAR_EVENT
        if t_ms >= resection_start_ms and t_ms < resection_start_ms + 45_000:
            return SurgeryPhase.RESECTION
        if t_ms >= 110_000:
            return SurgeryPhase.RECOVERY
        return SurgeryPhase.BASELINE

    def _build_frame(
        self,
        timestamp_ms: float,
        resection_start_ms: int = 30_000,
        vascular_event_ms: Optional[int] = 75_000,
    ) -> DeviceFrame:
        phase = self._phase_at(timestamp_ms, resection_start_ms, vascular_event_ms)
        channels: Dict[str, Dict] = {}
        alerts: List[str] = []

        for name in self.MEP_CHANNELS:
            trace = self._mep_channel(name, phase, timestamp_ms)
            channels[name] = trace.to_dict()
            if trace.status in {"WARNING", "CRITICAL", "ABSENT"}:
                alerts.append(f"{name}: {trace.status}")

        for name in self.SEP_CHANNELS:
            trace = self._sep_channel(name, phase, timestamp_ms)
            channels[name] = trace.to_dict()
            if trace.status in {"WARNING", "CRITICAL", "ABSENT"}:
                alerts.append(f"{name}: {trace.status}")

        eeg_bis, eeg_sup = self._eeg_metrics(phase, timestamp_ms)
        vitals = self._vitals(phase, timestamp_ms)

        return DeviceFrame(
            device=self.DEVICE_NAME,
            vendor=self.VENDOR,
            timestamp_ms=timestamp_ms,
            phase=phase.value,
            channels=channels,
            eeg_bis=eeg_bis,
            eeg_suppression_ratio=eeg_sup,
            vitals=vitals,
            alerts=alerts,
        )

    def _mep_channel(self, name: str, phase: SurgeryPhase, t_ms: float) -> ChannelTrace:
        side_factor = 0.95 if "left" in name else 1.05
        if phase == SurgeryPhase.INDUCTION:
            base, latency = 250.0, 22.0
        elif phase == SurgeryPhase.BASELINE:
            base, latency = 950.0 * side_factor, 18.5
        elif phase == SurgeryPhase.RESECTION:
            # intermittent nerve stretch during tumor dissection
            stress = 0.35 + 0.45 * abs(np.sin(t_ms / 900.0))
            base, latency = max(35.0, 900.0 * (1.0 - stress) * side_factor), 19.5 + stress * 4
        elif phase == SurgeryPhase.VASCULAR_EVENT:
            base, latency = self.rng.uniform(15.0, 120.0), 24.0
        elif phase == SurgeryPhase.RECOVERY:
            base, latency = 780.0 * side_factor, 18.8
        else:
            base, latency = 700.0, 19.0

        noise = self.rng.normal(0, base * 0.04)
        amplitude = max(0.0, base + noise)
        status = self._signal_status(amplitude, normal_min=400.0, warn_min=150.0, crit_min=50.0)
        waveform = self._mep_waveform(amplitude, latency)

        return ChannelTrace(
            name=name,
            amplitude_uv=round(amplitude, 1),
            latency_ms=round(latency, 2),
            waveform_uv=[round(v, 2) for v in waveform],
            status=status,
        )

    def _sep_channel(self, name: str, phase: SurgeryPhase, t_ms: float) -> ChannelTrace:
        if phase == SurgeryPhase.INDUCTION:
            base, latency = 0.25, 38.0
        elif phase == SurgeryPhase.BASELINE:
            base, latency = 1.35, 31.0
        elif phase == SurgeryPhase.RESECTION:
            base, latency = 0.95 + 0.25 * np.cos(t_ms / 1200.0), 32.5
        elif phase == SurgeryPhase.VASCULAR_EVENT:
            base, latency = self.rng.uniform(0.08, 0.35), 36.0
        elif phase == SurgeryPhase.RECOVERY:
            base, latency = 1.2, 31.5
        else:
            base, latency = 1.0, 32.0

        amplitude = max(0.01, base + self.rng.normal(0, base * 0.06))
        status = self._signal_status(amplitude, normal_min=0.5, warn_min=0.25, crit_min=0.1)
        waveform = self._sep_waveform(amplitude, latency)

        return ChannelTrace(
            name=name,
            amplitude_uv=round(amplitude, 3),
            latency_ms=round(latency, 2),
            waveform_uv=[round(v, 4) for v in waveform],
            status=status,
        )

    def _eeg_metrics(self, phase: SurgeryPhase, t_ms: float) -> tuple[float, float]:
        if phase == SurgeryPhase.INDUCTION:
            bis = 75.0 + self.rng.normal(0, 4)
            sup = 0.05
        elif phase == SurgeryPhase.VASCULAR_EVENT:
            bis = 38.0 + self.rng.normal(0, 3)
            sup = min(0.65, 0.25 + 0.35 * abs(np.sin(t_ms / 500.0)))
        else:
            bis = 48.0 + 4.0 * np.sin(t_ms / 4000.0) + self.rng.normal(0, 2)
            sup = max(0.0, 0.12 + 0.08 * abs(np.sin(t_ms / 2500.0)))

        return round(float(np.clip(bis, 25, 85)), 1), round(float(np.clip(sup, 0.0, 0.7)), 3)

    def _vitals(self, phase: SurgeryPhase, t_ms: float) -> Dict[str, float]:
        base = {
            "blood_pressure_systolic": 118.0,
            "blood_pressure_diastolic": 72.0,
            "heart_rate": 68.0,
            "spo2": 98.5,
            "intracranial_pressure": 12.0,
            "cerebral_blood_flow": 58.0,
            "eto2": 30.0,
            "etco2": 34.0,
        }
        if phase == SurgeryPhase.RESECTION:
            base["intracranial_pressure"] = 16.0 + 2.0 * np.sin(t_ms / 3000.0)
        if phase == SurgeryPhase.VASCULAR_EVENT:
            base["cerebral_blood_flow"] = 26.0
            base["spo2"] = 92.0
            base["blood_pressure_systolic"] = 105.0
        return {k: round(float(v), 1) for k, v in base.items()}

    def _signal_status(self, amplitude: float, normal_min: float, warn_min: float, crit_min: float) -> str:
        if amplitude < crit_min:
            return "CRITICAL" if amplitude > 0 else "ABSENT"
        if amplitude < warn_min:
            return "WARNING"
        if amplitude >= normal_min:
            return "NORMAL"
        return "WARNING"

    def _mep_waveform(self, amplitude_uv: float, latency_ms: float) -> List[float]:
        n = int(self.sample_rate_hz * (self.window_ms / 1000.0))
        t = np.linspace(0, self.window_ms, n)
        latency_idx = int(min(n - 1, (latency_ms / self.window_ms) * n))
        signal = np.zeros(n)
        width = max(3, n // 25)
        for i in range(max(0, latency_idx - width), min(n, latency_idx + width)):
            dist = abs(i - latency_idx) / max(width, 1)
            signal[i] = amplitude_uv * np.exp(-dist * dist * 3)
        signal += self.rng.normal(0, amplitude_uv * 0.03, size=n)
        return signal.tolist()

    def _sep_waveform(self, amplitude_uv: float, latency_ms: float) -> List[float]:
        n = int(self.sample_rate_hz * (self.window_ms / 1000.0))
        t = np.linspace(0, self.window_ms, n)
        signal = np.zeros(n)
        for peak_ms, weight in [(latency_ms, 1.0), (latency_ms + 4.5, 0.45), (latency_ms + 9.0, 0.2)]:
            idx = int(min(n - 1, (peak_ms / self.window_ms) * n))
            width = max(2, n // 30)
            for i in range(max(0, idx - width), min(n, idx + width)):
                dist = abs(i - idx) / max(width, 1)
                signal[i] += amplitude_uv * weight * np.exp(-dist * dist * 4)
        signal += self.rng.normal(0, max(amplitude_uv * 0.05, 0.01), size=n)
        return signal.tolist()
