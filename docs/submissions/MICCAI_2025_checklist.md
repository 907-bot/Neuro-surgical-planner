# MICCAI 2025 Workshop Submission Checklist
**Target:** 8th International Workshop on AI-Assisted Interventions (MICCAI-CAI 2025)

---

## 📅 Important Dates (Typical Schedule)
- **Paper Submission Deadline:** June 15, 2025
- **Notification of Acceptance:** July 20, 2025
- **Camera Ready Due:** August 5, 2025
- **Workshop Date:** September 2025

---

## 📝 Document Checklist

### 1. Paper Preparation
- [ ] **Formatting:** LNCS (Lecture Notes in Computer Science) format, strictly 8–10 pages (including references).
- [ ] **Anonymization:** Double-blind review ready. Remove all author names, affiliations, and git repo links from code/text.
- [ ] **Title:** "CausalNeuro: A Do-Calculus Framework for Counterfactual Surgical Planning in Brain Resection".
- [ ] **Abstract:** ~150 words summarizing: clinical gap in India, SCM + Do-Calculus approach, GNN training, and benchmark results.

### 2. Core Technical Sections
- [ ] **Introduction:** Contrast correlation-based AI with causal AI; introduce the neurosurgical resource crisis in India.
- [ ] **Methodology:**
  - [ ] Node features and edge indexing for Heterogeneous Graph representation.
  - [ ] Structural Equations formulation for SCM.
  - [ ] Do-Calculus intervention model.
  - [ ] Monte-Carlo search over counterfactual surgical plans.
- [ ] **Experiments & Ablation Study:**
  - [ ] Compare GNN+SCM against standard random and rule-based baselines.
  - [ ] Ablation: SCM-only vs. SCM + GNN vs. SCM + GNN + Monte-Carlo Search.
- [ ] **Results:** Pull metrics from `outputs/RESULTS.md`:
  - [ ] Recovery score MAE.
  - [ ] Mortality AUC-ROC.
  - [ ] Blood loss estimation error.
  - [ ] Cranial nerve damage risk.
- [ ] **Discussion:** Address limitations (synthetic data validation) and path to real clinical deployment.

### 3. Visual Assets
- [ ] **Figure 1: Pipeline Overview:** MRI segmentations → Graph → SCM → Counterfactual ranking.
- [ ] **Figure 2: Causal DAG:** Networkx graph showing causal pathways between structures.
- [ ] **Figure 3: Causal Attribution:** Waterfall chart (A vs. B comparison) from dashboard.
- [ ] **Figure 4: 3D Visualization:** Plotly brain mesh + safest corridor entry trajectory.

---

## 🚀 Code & Open Science
- [ ] Upload anonymous GitHub repository containing:
  - [ ] `src/` modules (GNN, SCM, Do-Calculus).
  - [ ] Gradio/Streamlit UI code.
  - [ ] Pre-trained weights `models/gnn_checkpoint.pt`.
- [ ] Provide dataset access link (Zenodo/OSF) with synthetic patient cohort.
