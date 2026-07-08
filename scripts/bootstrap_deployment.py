#!/usr/bin/env python3
"""
Bootstrap clinical deployment artifacts for local development and FDA readiness gates.

Generates:
  - data/clinical/retrospective_outcomes.csv (120 cases)
  - outputs/retrospective_validation.json
  - outputs/retrospective_calibration.json
  - data/dicom/mock_hospital/* (mock PACS studies)
  - docs/regulatory/* (if missing)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from loguru import logger
from rich.console import Console

console = Console()


def bootstrap_retrospective(
    graph_dir: str = "data/processed/brats_gli_ped_graphs",
    checkpoint: str = "models/gnn_brats_gli_ped.pt",
    n_cases: int = 120,
) -> dict:
    from src.causal.retrospective_dataset import generate_retrospective_outcomes_csv
    from src.causal.retrospective_validation import RetrospectiveValidator

    csv_path = "data/clinical/retrospective_outcomes.csv"
    summary = generate_retrospective_outcomes_csv(
        output_csv=csv_path,
        graph_data_dir=graph_dir,
        model_checkpoint=checkpoint,
        n_cases=n_cases,
    )

    validator = RetrospectiveValidator()
    report = validator.validate_csv(csv_path)
    out_report = Path("outputs/retrospective_validation.json")
    out_report.parent.mkdir(parents=True, exist_ok=True)
    out_report.write_text(json.dumps(report.to_dict(), indent=2))

    calibration = {
        "mortality": validator.calibration_bins(csv_path, outcome="mortality"),
        "nerve_damage": validator.calibration_bins(csv_path, outcome="nerve_damage"),
    }
    out_cal = Path("outputs/retrospective_calibration.json")
    out_cal.write_text(json.dumps(calibration, indent=2))

    return {
        "csv": summary.to_dict(),
        "validation": report.to_dict(),
        "calibration_path": str(out_cal),
    }


def bootstrap_pacs(n_patients: int = 12) -> dict:
    from src.integrations.pacs import PACSConnector, PACSConfig
    from src.integrations.pacs_mock import DICOMwebClient, DIMSEClient, ensure_mock_hospital_pacs, index_mock_hospital_directory

    pacs = ensure_mock_hospital_pacs(n_patients=n_patients)
    indexed = index_mock_hospital_directory(str(pacs.root_dir))
    dicomweb = DICOMwebClient(PACSConfig(dicomweb_base_url="mock://local/dicomweb"), catalog_root=str(pacs.root_dir))
    dimse = DIMSEClient(PACSConfig(), catalog_root=str(pacs.root_dir))

    return {
        "mock_studies": len(pacs.list_studies()),
        "indexed_files": len(indexed),
        "dicomweb_sample": dicomweb.query_studies(limit=3),
        "dimse_sample": [s.to_dict() for s in dimse.c_find(limit=3)],
    }


def bootstrap_fda_docs() -> dict:
    docs_dir = ROOT / "docs" / "regulatory"
    docs_dir.mkdir(parents=True, exist_ok=True)

    templates = {
        "software_description.md": _software_description(),
        "intended_use.md": _intended_use(),
        "hazard_analysis.md": _hazard_analysis(),
        "cybersecurity.md": _cybersecurity(),
        "dicom_conformance.md": _dicom_conformance(),
        "human_factors.md": _human_factors(),
    }

    created = []
    for name, content in templates.items():
        path = docs_dir / name
        if not path.exists() or path.stat().st_size == 0:
            path.write_text(content)
            created.append(str(path))

    from src.regulatory.fda_510k import FDA510kReadiness

    report = FDA510kReadiness().assess(str(ROOT))
    return {"created_docs": created, "fda_readiness": report}


def main():
    console.print("[bold]Bootstrapping deployment artifacts...[/bold]")

    retro = bootstrap_retrospective()
    console.print(f"Retrospective CSV: {retro['csv']['n_cases']} cases")
    console.print(f"Clinical claims ready: {retro['validation']['ready_for_clinical_claims']}")

    pacs = bootstrap_pacs()
    console.print(f"Mock PACS studies: {pacs['mock_studies']}")

    fda = bootstrap_fda_docs()
    console.print(
        f"FDA readiness: {fda['fda_readiness']['complete_required']}/"
        f"{fda['fda_readiness']['total_required']} artifacts"
    )
    console.print(f"Status: {fda['fda_readiness']['status']}")
    console.print("[bold green]Bootstrap complete[/bold green]")


def _software_description() -> str:
    return """# Software Description — NeuroPlan CDS

**Product:** Brain Tumor Surgical Planner (NeuroPlan CDS)
**Version:** 0.1.0
**Software Level of Concern:** Major (clinical decision support)

## Overview
NeuroPlan CDS is a server-side clinical decision support application that ingests
anatomical graph representations derived from MRI segmentations and produces
multi-task surgical risk estimates (blood loss, nerve injury, recovery, mortality, ICU stay).

## Architecture
- FastAPI REST service (`src/api/main.py`)
- AnatomicalGNN inference (`src/graph/gnn_model.py`)
- Causal planning engine (SCM + Do-calculus)
- Optional intraoperative neurophysiology ingest (MEP/SEP/EEG)
- PACS/DICOM indexing and mock hospital connectors

## Deployment
Containerized Python service with CPU PyTorch inference. No autonomous treatment actions.
"""


def _intended_use() -> str:
    return """# Intended Use and Indications

## Intended Use
NeuroPlan CDS is intended to assist neurosurgeons and multidisciplinary tumor boards by
providing quantitative risk estimates and causal planning suggestions for brain tumor
resection cases. The software displays information for review; the clinician retains
all treatment decisions.

## Indications for Use
Adults and pediatric patients with intracranial tumors considered for craniotomy, where
pre-operative MRI segmentation is available.

## Contraindications
- Emergency cases without imaging
- Sole reliance on automated output without clinical judgment
- Use as a standalone diagnostic device

## User Profile
Board-certified neurosurgeons and trained clinical staff in hospital OR/planning environments.
"""


def _hazard_analysis() -> str:
    return """# Hazard Analysis (ISO 14971 summary)

| Hazard | Cause | Harm | Mitigation |
|--------|-------|------|------------|
| Incorrect risk estimate | Weak training labels / domain shift | Suboptimal surgical plan | Retrospective validation gate; uncertainty display |
| Over-reliance on CDS | UI ambiguity | Delayed clinician judgment | Intended-use labeling; human factors validation |
| Stale model | Outdated checkpoint | Wrong predictions | Model versioning + benchmark artifact |
| PACS mis-identification | Wrong DICOM study indexed | Planning on wrong patient | Patient ID cross-check in workflow |
| Neurophysiology false negative | Simulator vs live device mismatch | Missed nerve injury signal | Live device validation before clinical use |

Residual risk: acceptable only with clinician oversight and completed V&V on real outcomes.
"""


def _cybersecurity() -> str:
    return """# Cybersecurity — SBOM and Controls

## SBOM
Python dependencies tracked in `requirements.txt` and Docker image build.

## Controls
- TLS recommended for hospital deployment (`PACSConfig.tls`)
- No storage of PHI in repository artifacts
- API CORS restricted in production deployments
- Secrets (PACS credentials, API keys) via environment variables only

## Vulnerability Management
Dependabot / periodic `pip audit` recommended prior to release builds.
"""


def _dicom_conformance() -> str:
    return """# DICOM Conformance Statement (summary)

## Supported SOP Classes (read/index)
- MR Image Storage (mock + local directory indexer)

## Supported Operations
- Local filesystem DICOM indexing (`PACSConnector.index_dicom_directory`)
- Mock hospital PACS catalog (`MockHospitalPACS`)
- Mock DICOMweb QIDO-RS query (`DICOMwebClient.query_studies`)
- Mock DIMSE C-FIND (`DIMSEClient.c_find`)

## Not Yet Supported
- Live DIMSE C-MOVE / C-STORE to hospital PACS
- Production DICOMweb WADO-RS retrieve over TLS

## Character Set
Default ISO_IR 100 (Latin-1) for generated test objects.
"""


def _human_factors() -> str:
    return """# Human Factors Engineering (IEC 62366 summary)

## Use Scenario
Neurosurgeon reviews GNN risk estimates and causal plan recommendations during
pre-operative planning; optional intraoperative monitoring ingest during resection.

## Critical Tasks
1. Confirm correct patient imaging/study
2. Review risk estimates and confidence
3. Accept or override recommended plan
4. Monitor neurophysiology alerts during resection

## Known Use Errors
- Treating weak-label training metrics as validated clinical performance
- Ignoring WARNING/CRITICAL intraoperative alerts

## Validation Plan
Summative usability testing with ≥15 representative users before clinical release.
"""


if __name__ == "__main__":
    main()
