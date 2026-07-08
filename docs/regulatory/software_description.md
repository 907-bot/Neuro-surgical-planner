# Software Description — NeuroPlan CDS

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
