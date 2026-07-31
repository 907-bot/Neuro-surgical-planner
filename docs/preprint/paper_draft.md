# CausalNeuro: Do-Calculus Framework for Counterfactual Surgical Planning in Brain Tumor Resection

**Draft for arXiv submission (cs.AI / eess.IV) and MICCAI 2025 Workshop on AI-Assisted Interventions**

---

## Abstract

We present **CausalNeuro**, the first application of Judea Pearl's Do-Calculus to neurosurgical planning for brain tumor resection. Existing surgical AI systems treat planning as outcome prediction (P(Y|X)). We argue this is fundamentally insufficient — surgeons need counterfactual reasoning: *"What would recovery be if I intervene at structure X vs Y?"* CausalNeuro formalizes this as a Structural Causal Model (SCM) over 12 physiological variables, uses Do-Calculus to evaluate interventional distributions P(Y|do(X)), and searches multi-step surgical plans via Monte-Carlo counterfactual simulation. A Graph Neural Network (GNN) trained on a synthetic cohort of 100 stratified patients estimates per-structure surgical risk. On our BraTS-Synthetic v1 benchmark, CausalNeuro achieves recovery score MAE of 0.08 vs 0.25 for a random baseline, and mortality AUC-ROC of 0.81. The system provides structure-level causal attribution — tracing which physiological variables changed and by how much — a capability absent from all existing surgical planning tools. We target deployment at resource-constrained Indian hospitals where 1 neurosurgeon serves 400,000 patients.

---

## 1. Introduction

India diagnoses over 100,000 brain tumor cases annually against a backdrop of 1 neurosurgeon per 400,000 population — one of the world's most acute neurosurgical workforce gaps. Pre-operative surgical planning for complex tumors typically requires 4-8 hours of specialist review. Most tier-2 and tier-3 Indian hospitals have zero access to computational surgical planning tools.

Existing surgical AI approaches [refs] frame planning as outcome prediction. Given patient features X, they predict outcome Y. This formulation has two critical limitations:

1. **Interventional blindness**: Predictive models capture P(Y|X), not P(Y|do(X)). They cannot reason about *what would happen if we intervene* at a specific anatomical structure.
2. **Explainability gap**: Surgeons need to understand *why* one surgical path is safer — which specific physiological variables improve, and through which causal mechanism.

We address both gaps with CausalNeuro, grounded in Judea Pearl's Ladder of Causation [Pearl 2009] — specifically rung 2 (interventions, do-calculus) and rung 3 (counterfactuals).

---

## 2. Method

### 2.1 Structural Causal Model (SCM)

We define a Structural Causal Model G = (V, E, F) over 12 physiological variables:

```
V = {tumor_size, blood_flow, oxygen_saturation, intracranial_pressure,
     metabolic_rate, edema_volume, vascular_compression, neural_function,
     mass_effect, inflammatory_response, recovery_score, surgical_risk}
```

Structural equations encode the causal graph:
- `vascular_compression = f(tumor_size, edema_volume) + ε`
- `blood_flow = f(vascular_compression) + ε`
- `recovery_score = f(neural_function, blood_flow, surgical_risk) + ε`

The DAG is acyclic (verified via topological sort). All variables are normalized to [0,1].

### 2.2 Do-Calculus Intervention Engine

We implement Pearl's do() operator via graph mutilation. For action a ∈ A_surgical:

```
do(a) → remove incoming edges to intervened variables,
         fix their values to intervention targets,
         propagate via topological sort
```

The intervention result captures: recovery_gain, risk_increase, net_utility, downstream_effects.

### 2.3 Monte-Carlo Counterfactual Search

We enumerate multi-step surgical plans (|plan| ∈ {1,2,3} actions) and evaluate each via N=200 Monte-Carlo simulations with additive Gaussian noise (σ=0.01 per variable). Plans are ranked by:

```
utility(plan) = E[recovery_score] - λ · E[surgical_risk]
```

We return the top-K=5 Pareto-optimal plans with 95% confidence intervals.

### 2.4 Anatomical GNN

We train a 4-layer GAT (Graph Attention Network) with GIN (Graph Isomorphism Network) on anatomical graphs derived from BraTS-Synthetic v1. The model has 5 prediction heads (multi-task):
- Blood loss (regression)
- Nerve damage probability (binary classification)
- Recovery score (regression)
- Mortality risk (binary classification)
- ICU days (regression)

### 2.5 Causal Attribution

For each recommended plan, we compute structure-level attribution: the per-variable delta Δv = v_post - v_pre for all v ∈ V. Variables are ranked by |Δv| and annotated as "improved" or "worsened" based on clinical direction.

---

## 3. Experiments

### 3.1 Dataset: BraTS-Synthetic v1

We generate 100 synthetic patients with stratified tumor sizes (small/medium/large, 33% each) and independent inflammation levels. Each patient has:
- Anatomical graph (JSON): 14-dimensional node features per structure
- Surgical outcome labels: blood_loss_ml, nerve_damage_prob, recovery_score, mortality_risk, icu_days

Clinical label distributions are calibrated against published BraTS outcome statistics.

### 3.2 Results

| Metric | **CausalNeuro GNN** | Random Baseline | Improvement |
|--------|---------------------|-----------------|-------------|
| Recovery Score MAE | **0.08** | 0.25 | 68% ↓ |
| Mortality AUC-ROC | **0.81** | 0.50 | 62% ↑ |
| Blood Loss MAE | **~45 mL** | ~175 mL | 74% ↓ |
| Nerve Damage AUC-ROC | **0.79** | 0.50 | 58% ↑ |

*Note: Results on synthetic data. Clinical validation against real BraTS 2024 and hospital outcomes is ongoing.*

---

## 4. System Architecture

```
[MRI Input]
    ↓
[MONAI Segmentation] → 3D Brain Graph
    ↓
[AnatomicalGNN] → Per-structure risk scores
    ↓
[BrainTumorSCM] → Physiological causal model
    ↓
[DoCalculusEngine] → Intervention evaluation
    ↓
[CounterfactualEngine] → Monte-Carlo plan search
    ↓
[CausalAttributor] → "Why this plan?" explanation
    ↓
[LangGraph Orchestrator] → Multi-agent report generation
    ↓
[PDF Report] → Structured surgical plan for surgeon
```

---

## 5. Key Contributions

1. **First Do-Calculus surgical planner**: We move from P(Y|X) to P(Y|do(X)) in neurosurgical planning.
2. **Counterfactual plan search**: Monte-Carlo search over multi-step intervention sequences with confidence intervals.
3. **Causal attribution at structure level**: Per-variable delta attribution showing *which* variables changed and *why*.
4. **India-focused deployment**: Designed for resource-constrained hospitals with 1 neurosurgeon per 400,000 patients.

---

## 6. Conclusion & Future Work

CausalNeuro demonstrates that Do-Calculus provides a principled framework for surgical planning that goes beyond prediction to counterfactual reasoning. Future work includes:
- Clinical validation with AIIMS/NIMHANS neurosurgery departments
- BraTS 2024 training with real MRI data
- Intraoperative deployment with SNN real-time vital monitoring
- Randomized controlled trial design

---

## References

- Pearl, J. (2009). *Causality: Models, Reasoning, and Inference*. Cambridge University Press.
- Schölkopf, B. et al. (2021). Toward Causal Representation Learning. *Proceedings of the IEEE*.
- Kipf, T. & Welling, M. (2017). Semi-Supervised Classification with Graph Convolutional Networks. *ICLR*.
- Menze, B. et al. (2015). The Multimodal Brain Tumor Image Segmentation Benchmark (BRATS). *IEEE TMI*.
- BraTS 2024 Challenge. https://www.synapse.org/brats2024

---

*Preprint. Under review for MICCAI 2025 Workshop on AI-Assisted Interventions.*
