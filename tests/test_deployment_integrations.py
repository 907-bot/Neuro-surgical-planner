"""
Tests for clinical deployment integration surfaces.
"""

import json

import numpy as np
import pytest

from fastapi.testclient import TestClient

from src.api.main import app
from src.causal.retrospective_dataset import generate_retrospective_outcomes_csv
from src.causal.retrospective_validation import RetrospectiveValidator
from src.imaging.brats_dataset import NIBABEL_AVAILABLE, prepare_brats_graphs
from src.integrations.intraop_stream import IntraoperativeSignalStream, NeurophysiologySample
from src.integrations.neurophysiology_simulator import NeurophysiologyDeviceSimulator
from src.integrations.pacs_mock import DICOMwebClient, DIMSEClient, MockHospitalPACS
from src.integrations.pacs import PACSConfig
from src.regulatory.fda_510k import FDA510kReadiness


client = TestClient(app)


def test_neurophysiology_stream_flags_low_mep():
    stream = IntraoperativeSignalStream()
    state = stream.ingest(
        NeurophysiologySample(
            timestamp_ms=100.0,
            mep_amplitude_uv=25.0,
            vitals={"blood_pressure_systolic": 120, "heart_rate": 70, "spo2": 98},
        )
    )

    assert state.timestamp_ms == 100.0
    assert state.vitals["mep_amplitude_uv"] == 25.0
    assert state.alert_level in {"WARNING", "CRITICAL"}


def test_deployment_readiness_endpoints():
    fda = client.get("/deployment/fda-510k/readiness")
    assert fda.status_code == 200
    assert fda.json()["clearance_granted"] is False

    pacs = client.get("/deployment/pacs/readiness")
    assert pacs.status_code == 200
    body = pacs.json()
    assert "supported_modes" in body
    assert "mock_hospital_pacs" in body["supported_modes"]


def test_neurophysiology_api_endpoint():
    response = client.post(
        "/simulation/neurophysiology",
        json={
            "timestamp_ms": 42,
            "mep_amplitude_uv": 20,
            "sep_amplitude_uv": 0.2,
            "vitals": {"blood_pressure_systolic": 118, "heart_rate": 72, "spo2": 98},
        },
    )
    assert response.status_code == 200
    assert response.json()["timestamp_ms"] == 42


def test_neurophysiology_device_simulator_human_like_ranges():
    sim = NeurophysiologyDeviceSimulator(seed=1)
    frames = sim.stream_surgery(duration_ms=90_000, dt_ms=500)

    baseline = [f for f in frames if f.phase == "baseline"]
    event = [f for f in frames if f.phase == "vascular_event"]
    assert baseline
    assert event

    baseline_mep = np.mean([f.channels["mep_left_tibialis"]["amplitude_uv"] for f in baseline])
    event_mep = np.mean([f.channels["mep_left_tibialis"]["amplitude_uv"] for f in event])
    assert baseline_mep > event_mep
    assert baseline_mep > 400
    assert event_mep < 200

    for frame in frames[:3]:
        wf = frame.channels["mep_left_tibialis"]["waveform_uv"]
        assert len(wf) > 10


def test_neurophysiology_device_stream_api():
    response = client.post(
        "/simulation/neurophysiology/device/stream",
        json={"duration_ms": 5000, "dt_ms": 500, "ingest_to_monitor": True},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["n_frames"] == 11
    assert body["final_frame"]["device"] == "NIM-Eclipse-Simulator"
    assert body["monitor_states"]


def test_fda_readiness_counts_missing_artifacts(tmp_path):
    report = FDA510kReadiness().assess(root_dir=str(tmp_path))
    assert report["status"] == "not_ready"
    assert report["total_required"] > 0


def test_retrospective_validator_requires_100_cases(tmp_path):
    csv_path = tmp_path / "outcomes.csv"
    csv_path.write_text(
        "\n".join(
            [
                "patient_id,blood_loss_ml,nerve_damage,recovery_score,mortality,icu_days,"
                "pred_blood_loss_ml,pred_nerve_damage_prob,pred_recovery_score,pred_mortality_risk,pred_icu_days",
                "P1,200,0,0.8,0,2,210,0.1,0.75,0.05,2.5",
                "P2,500,1,0.4,1,6,450,0.8,0.45,0.6,5.0",
            ]
        )
    )

    report = RetrospectiveValidator().validate_csv(str(csv_path))
    assert report.n_cases == 2
    assert report.ready_for_clinical_claims is False
    assert report.warnings


def test_retrospective_dataset_generator(tmp_path):
    graph_dir = tmp_path / "graphs"
    graph_dir.mkdir()
    for i in range(110):
        pid = f"CASE-{i:03d}"
        labels = {
            "patient_id": pid,
            "blood_loss_ml": 200 + i,
            "nerve_damage_prob": 0.1 + (i % 10) * 0.05,
            "recovery_score": 0.8 - i * 0.001,
            "mortality_risk": 0.02 + (i % 7) * 0.03,
            "icu_days": 2 + i * 0.01,
        }
        (graph_dir / f"{pid}_labels.json").write_text(json.dumps(labels))
        (graph_dir / f"{pid}_graph.json").write_text(json.dumps({"nodes": [], "links": []}))

    csv_path = tmp_path / "outcomes.csv"
    summary = generate_retrospective_outcomes_csv(
        output_csv=str(csv_path),
        graph_data_dir=str(graph_dir),
        model_checkpoint=str(tmp_path / "missing.pt"),
        n_cases=110,
    )
    assert summary.n_cases == 110
    report = RetrospectiveValidator().validate_csv(str(csv_path))
    assert report.n_cases >= 100


def test_pacs_mock_hospital_and_clients(tmp_path):
    pacs = MockHospitalPACS(root_dir=str(tmp_path / "mock_hospital"))
    created = pacs.generate_studies(n_patients=3, seed=0)
    assert len(created) == 3

    dimse = DIMSEClient(PACSConfig(), catalog_root=str(pacs.root_dir))
    results = dimse.c_find(modality="MR")
    assert len(results) == 3

    dicomweb = DICOMwebClient(PACSConfig(), catalog_root=str(pacs.root_dir))
    qido = dicomweb.query_studies(modality="MR")
    assert len(qido) == 3
    assert "00100020" in qido[0]


def test_pacs_query_api(tmp_path, monkeypatch):
    root = tmp_path / "mock_hospital"
    MockHospitalPACS(root_dir=str(root)).generate_studies(n_patients=2, seed=1)

    import src.integrations.pacs_mock as pacs_mock

    monkeypatch.setattr(pacs_mock, "MockHospitalPACS", lambda catalog_root="data/dicom/mock_hospital": MockHospitalPACS(str(root)))

    response = client.post("/deployment/pacs/query", json={"mode": "dimse", "modality": "MR", "limit": 5})
    assert response.status_code == 200
    assert response.json()["count"] >= 1


@pytest.mark.skipif(not NIBABEL_AVAILABLE, reason="nibabel not installed")
def test_prepare_brats_graphs_smoke(tmp_path):
    import nibabel as nib

    root = tmp_path / "BraTS-GLI-TrainingData"
    case = root / "BraTS-GLI-00001-000"
    case.mkdir(parents=True)

    seg = np.zeros((8, 8, 8), dtype=np.int16)
    seg[2:4, 2:4, 2:4] = 1
    seg[4:6, 4:6, 4:6] = 2
    nib.save(nib.Nifti1Image(seg, affine=np.eye(4)), case / "BraTS-GLI-00001-000-seg.nii.gz")

    out_dir = tmp_path / "graphs"
    summary = prepare_brats_graphs([str(root)], str(out_dir))

    assert summary.converted_cases == 1
    assert (out_dir / "BraTS-GLI-00001-000_graph.json").exists()
    labels = json.loads((out_dir / "BraTS-GLI-00001-000_labels.json").read_text())
    assert labels["label_source"].startswith("BraTS segmentation")
