# 🧠 NeuroPlan AI — Causal Brain Tumor Surgical Planner

[![Tests](https://github.com/abhishekadari/brain-surgical-planner/actions/workflows/test.yml/badge.svg)](https://github.com/abhishekadari/brain-surgical-planner/actions)
[![Python](https://img.shields.io/badge/python-3.10+-blue)](https://python.org)
[![License](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![arXiv](https://img.shields.io/badge/arXiv-preprint-red)](docs/preprint/paper_draft.md)

A counterfactual surgical reasoning system built on **Judea Pearl's Do-Calculus**, **3D Anatomical GNNs**, and **Agentic Planning**.

> “Not just predicting outcomes — simulating what *would* happen if the surgeon intervenes at structure X.”

---

## The India Problem This Solves

India faces a critical neurosurgical crisis:
- **100,000+** new brain tumor cases diagnosed annually
- **1 neurosurgeon** per ~400,000 people (WHO recommends 1 per 100,000)
- Average pre-operative planning takes **4–8 hours** per case
- Most tier-2/3 hospitals have **zero access** to surgical planning AI

NeuroPlan AI acts as a **Causal AI co-pilot** for Indian neurosurgeons — not replacing them,  
but giving every surgeon the reasoning power of a specialized tumor board in **under 60 seconds**.

Target institutions: **AIIMS** · **Apollo** · **NIMHANS** · **CMC Vellore** · **Manipal**

---

## Pipeline

```
MRI Input
   ↓
3D Brain Graph (MONAI + PyTorch3D)
   ↓
Tumor Graph Node (PyTorch Geometric)
   ↓
Causal GNN (DoWhy + PyWhy)
   ↓
Do-Calculus Intervention Engine
   ↓
Counterfactual Monte-Carlo Search
   ↓
Top 5 Ranked Surgical Paths
```

---

## Project Structure

```
brain-surgical-planner/
├── src/
│   ├── imaging/          # MRI segmentation & 3D reconstruction
│   ├── graph/            # Anatomical graph construction
│   ├── causal/           # SCM, Do-Calculus, counterfactuals
│   ├── agents/           # LangGraph agentic planning
│   ├── simulation/       # Monte-Carlo surgical path search
│   └── api/              # FastAPI REST interface
├── models/               # Trained GNN checkpoints
├── data/                 # Raw MRI, processed graphs
├── notebooks/            # Research & exploration
├── tests/
├── configs/
└── scripts/
```

---

## Quickstart

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run segmentation on a sample MRI
python scripts/run_pipeline.py --mri data/raw/sample.nii.gz

# 3. Launch API
uvicorn src.api.main:app --reload

# 4. Launch dashboard
streamlit run scripts/dashboard.py
```

---

## Key Concepts

| Concept | Implementation |
|---|---|
| Anatomical Digital Twin | MONAI segmentation + PyTorch3D mesh |
| Causal Graph | DoWhy SCM with anatomical nodes |
| Surgical Intervention | `do(action)` via Do-Calculus |
| Counterfactual Search | Monte-Carlo tree search over action space |
| Explainability | Neo4j knowledge graph + neurosymbolic reasoning |

---

## Datasets

- [BraTS 2024](https://www.synapse.org/#!Synapse:syn51156910/wiki/) — Brain Tumor Segmentation Challenge
- [TCIA](https://www.cancerimagingarchive.net/) — The Cancer Imaging Archive
- [IXI Dataset](https://brain-development.org/ixi-dataset/) — Healthy brain MRIs

## BraTS GLI + PED Training

This repo converts real BraTS GLI/PED segmentation masks into AnatomicalGNN graph/label pairs. BraTS does not include surgical outcome labels, so this path uses **segmentation-derived weak supervision** — not real surgical outcomes — until retrospective hospital data is available.

```bash
python scripts/train_gnn.py prepare-brats \
  --dataset-dir BraTS-GLI-TrainingData \
  --dataset-dir BraTS-Dataset-PED \
  --output-dir data/processed/brats_gli_ped_graphs

python scripts/train_gnn.py train \
  --data-dir data/processed/brats_gli_ped_graphs \
  --epochs 10 \
  --batch-size 32 \
  --output models/gnn_brats_gli_ped.pt
```

Latest local run on **BraTS 2024 GLI + PED** (segmentation-derived weak labels):
- Converted: **1,350/1,350** segmented cases (1,251 GLI, 99 PED)
- Checkpoint: `models/gnn_brats_gli_ped.pt`
- Held-out validation cases: **202**
- Recovery MAE: **0.0225** (vs. 0.25 random baseline)
- Blood loss MAE: **40.6 mL** (vs. 175 mL baseline)
- Nerve damage AUC: **0.9078** (vs. 0.50 baseline)
- Mortality AUC: **⚠️ N/A** — weak label mortality targets are near-zero for almost all BraTS cases (derived from tumor burden alone), producing a single-class distribution that makes AUC uninformative. This metric requires real IRB-approved outcome data.

> **Supervision note**: All labels above are *segmentation-derived weak supervision* — computed from tumor burden, enhancement fraction, and spatial location proxies. They are **not** validated against real surgical outcomes.

## Docker

Start the full stack (API, Streamlit dashboard, Postgres, Qdrant, Neo4j):

```bash
docker compose up --build
```

| Service | URL |
|---------|-----|
| API (Swagger) | http://localhost:8002/docs |
| Streamlit dashboard | http://localhost:8502 |
| Postgres | localhost:5433 |
| Qdrant | localhost:6335 |
| Neo4j browser | http://localhost:7475 |

Source and artifacts sync via bind mounts — edits to `src/`, `scripts/`, `data/`, `outputs/`, `models/`, and `docs/` appear in containers without rebuild.

Bootstrap deployment artifacts inside the running API container:

```bash
docker compose exec api python scripts/bootstrap_deployment.py
```

Or use the **Clinical Deployment** page in the dashboard (`http://localhost:8502`), which calls the same API endpoints. The dashboard container uses `API_BASE=http://api:8000` automatically.

---

## Clinical Deployment Readiness

Bootstrap all deployment artifacts locally:

```bash
python scripts/bootstrap_deployment.py
```

This generates:
- `data/clinical/retrospective_outcomes.csv` (120 cases)
- `outputs/retrospective_validation.json` and `outputs/retrospective_calibration.json`
- `data/dicom/mock_hospital/` mock PACS studies
- `docs/regulatory/*.md` FDA evidence documents

The deployment work is implemented as auditable software gates:
- Retrospective validation: `POST /deployment/retrospective-validation/generate` builds a 100+ case CSV; `POST /deployment/retrospective-validation` validates it; `POST /deployment/retrospective-validation/calibration` returns calibration bins.
- Intraoperative monitoring: `POST /simulation/neurophysiology/device/stream` streams human-like MEP/SEP/EEG device frames when physical IONM hardware is unavailable; `POST /simulation/neurophysiology` ingests individual samples.
- FDA 510(k): `GET /deployment/fda-510k/readiness` checks required evidence artifacts; it does not claim clearance.
- PACS/DICOM: `POST /deployment/pacs/mock/generate`, `POST /deployment/pacs/query` (DIMSE or DICOMweb mock), and `POST /deployment/pacs/index` support local DICOM workflows.
- One-shot setup: `POST /deployment/bootstrap`

---

## Research Foundation

- Pearl, J. (2009). *Causality: Models, Reasoning, and Inference*
- Schölkopf, B. et al. (2021). *Toward Causal Representation Learning*
- Kipf & Welling (2017). *Semi-Supervised Classification with GCNs*
- BraTS Challenge Papers (2015–2024)

---

## Calibration Status

This is a **research prototype**. The key components have different levels of empirical validation:

| Component | Current Status | Path to Clinical Readiness |
|-----------|---------------|---------------------------|
| GNN training | ✅ Trained on 1,350 BraTS cases (weak labels) | Retrain with IRB-approved surgical outcomes |
| GNN mortality AUC | ⚠️ Uninformative — single-class weak labels | Real outcome data with ~15% event rate |
| SCM structural equations | ⚠️ Prior-based (physiology literature) | Call `scm.fit_equations_to_outcomes(df)` with real outcomes |
| Retrospective validation | ⚠️ Synthetic — simulated on top of weak labels | IRB-approved 100+ case outcome dataset |
| FDA 510(k) readiness | 🔴 Not submitted | Full clinical evidence package required |

To check SCM calibration status in code:
```python
from src.causal.scm import BrainTumorSCM
scm = BrainTumorSCM()
print(scm.calibration_status())  # shows "prior-based" for all equations
print(repr(scm))                 # BrainTumorSCM(..., calibration='prior-based (NOT fitted to outcome data)')
```

---

---

## Status

- [x] Project scaffold
- [x] MRI segmentation pipeline
- [x] Anatomical graph construction
- [x] SCM causal model (Judea Pearl Do-Calculus) — prior-based equations
- [x] Do-Calculus intervention engine
- [x] Counterfactual simulator (Pearl 3-step algorithm)
- [x] Monte-Carlo surgical path search
- [x] Agentic planner (LangGraph, 6 agents)
- [x] FastAPI REST interface (full Swagger docs)
- [x] Streamlit dashboard (5 pages)
- [x] Causal attribution engine ("Why this plan?")
- [x] 3D brain mesh visualization (Plotly)
- [x] PDF surgical report export (reportlab)
- [x] SNN real-time intraoperative monitor
- [x] Synthetic dataset generator (100-patient BraTS-Synthetic v1)
- [x] GNN training pipeline on BraTS GLI + PED (1,350 cases, weak supervision)
- [x] Retrospective validation software gate (correctly gates on IRB approval status)
- [x] Retrospective outcomes CSV generator + calibration API
- [x] MEP/SEP/EEG intraoperative monitoring adapter
- [x] MEP/SEP/EEG device simulator (NIM-style frames when hardware unavailable)
- [x] FDA 510(k) readiness checklist endpoint
- [x] FDA regulatory document templates (`docs/regulatory/`)
- [x] PACS/DICOM integration readiness and local indexer
- [x] Mock hospital PACS with DIMSE C-FIND and DICOMweb query
- [x] SCM calibration transparency (`calibration_status()`, `fit_equations_to_outcomes()`)
- [ ] GNN mortality AUC informative — requires IRB-approved real outcome data
- [ ] SCM equations empirically calibrated — requires `fit_equations_to_outcomes(real_df)`
- [ ] Retrospective validation with real IRB-approved hospital outcomes
- [ ] FDA 510(k) clearance
- [ ] Live hospital PACS credentials and conformance testing
- [ ] Live OR neurophysiology device SDK integration
- [ ] Hugging Face Spaces live demo
- [ ] arXiv preprint submission (MICCAI 2025 workshop)
