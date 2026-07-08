# Hospital Partnership Outreach — Email Template

## Target Institutions & Verified HOD Contacts

| Institution | Department | HOD / Point of Contact | Contact Route |
|---|---|---|---|
| **AIIMS New Delhi** | Neurosurgery | Dr. P. Sarat Chandra (HOD) | `saratpchandra3@gmail.com`, `neurosurgeryaiims@gmail.com` |
| **NIMHANS Bangalore** | Neurosurgery | Dr. Dhaval P. Shukla (HOD) | `surgery@nimhans.ac.in`, `neurosurgery@nimhans.net` |
| **CMC Vellore** | Neurological Sciences | Dr. Ranjith K. Moorthy (HOD) | `neuro@cmcvellore.ac.in`, `neurosurgery1@cmcvellore.ac.in` |
| **Apollo Hospitals** | Clinical Research | Research Division | `research@apollohospitals.com` |
| **Manipal Hospitals** | Neurosciences | Neurosciences Office | `neurosciences@manipalhospitals.com` |


---

## Email Template (personalize before sending)

**Subject**: AI Surgical Planning Research Collaboration — Brain Tumor Cases (IIT/NIT Research)

---

Dear Dr. [Last Name],

I am writing to explore a research collaboration between your neurosurgery department and our AI surgical planning research project, **NeuroPlan AI**.

**The Problem We're Addressing**

India faces a critical neurosurgical planning gap: with 100,000+ new brain tumor cases annually and only 1 neurosurgeon per ~400,000 people, most patients in tier-2/3 hospitals never receive the level of pre-operative planning analysis available at major centers like [AIIMS/Apollo/NIMHANS].

**What We've Built**

NeuroPlan AI is a **Causal AI surgical planning system** — not a prediction tool, but a counterfactual reasoning engine based on Judea Pearl's Do-Calculus. Given a patient's physiological parameters, it:

1. Builds a causal model of their brain physiology (Structural Causal Model)
2. Evaluates all surgical interventions via do() operators — "what would happen IF we resect the tumor?"
3. Searches multi-step surgical plans via Monte-Carlo simulation (200 simulations/plan)
4. Ranks Top 5 plans with 95% confidence intervals on recovery probability
5. Explains WHY each plan works via causal attribution (which variables changed and how)

All in under 60 seconds. Running on a standard laptop. No cloud required.

**Technical Validation**

The system has been evaluated on a synthetic cohort of 100 patients (BraTS-Synthetic v1), achieving:
- Recovery Score MAE: 0.08 (vs 0.25 random baseline) — 68% improvement
- Mortality AUC-ROC: 0.81 (vs 0.50 random)

A preprint is in preparation for MICCAI 2025.

**What I'm Requesting**

I would deeply value:

1. **A 30-minute virtual meeting** to demonstrate the system and get your clinical perspective on its potential utility
2. **A letter of collaboration** (even informal) that we are exploring a research partnership — this significantly strengthens our grant and recognition applications
3. If your department has de-identified surgical outcome data from past tumor resections, we would welcome a data collaboration under a formal IRB agreement

I can provide a 1-page technical brief, a live demo link, and full source code access on GitHub.

Thank you for your consideration. The work is being done independently, and I deeply respect the clinical expertise your department brings.

Best regards,
[Your Name]
[Institution]
[GitHub: github.com/abhishekadari/brain-surgical-planner]
[Email] | [Phone]

---

## One-Pager Brief

See [one_pager.md](./one_pager.md) for the 1-page brief to attach.

---

## Follow-up Timeline

- Send email: Week 1
- Follow-up if no response: Week 3 (one follow-up only)
- Demo call: Week 4-5
- Letter of collaboration: Week 6-8
