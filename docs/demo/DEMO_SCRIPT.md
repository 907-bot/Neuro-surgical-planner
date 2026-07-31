# 🎬 90-Second Demo Video Script — NeuroPlan AI

**Platform**: Loom (free) or OBS Studio (free)  
**Target length**: 85–95 seconds  
**Resolution**: 1920×1080, screen recording  
**Upload to**: YouTube (unlisted) + LinkedIn post

---

## Pre-recording Setup

1. Open dashboard: `streamlit run scripts/dashboard.py`
2. Set patient params: Tumor Size=0.60, Edema=0.40, ICP=0.45, Blood Flow=0.50, Inflammation=0.50
3. Run plan search once to pre-cache (hide loading time in edit)
4. Have the 3D view rendered
5. Use browser zoom 110% for readability

---

## Scene-by-Scene Script

### 00:00–00:08 — Title Card (text overlay)
```
"India has 100,000+ new brain tumor cases every year.
 1 neurosurgeon serves 400,000 patients.
 Pre-op planning takes 4-8 hours per case.
 What if AI could do it in 60 seconds?"
```
*Background: dark screen, purple text, slow fade in*

---

### 00:08–00:18 — Patient Input
**[Screen: NeuroPlan AI dashboard sidebar]**

Narration (voiceover):
> "Meet NeuroPlan AI. A causal AI surgical co-pilot for Indian neurosurgeons."

*Move sliders: Tumor Size to 0.60, ICP to 0.45*

> "I'm configuring a high-risk patient — large tumor, elevated intracranial pressure."

---

### 00:18–00:35 — Baseline + Causal Graph
**[Screen: Baseline physiological state metrics + SCM DAG]**

> "The system builds a causal model of this patient's brain physiology — using Judea Pearl's Do-Calculus."

*Pan across the causal variable web / DAG visualization*

> "This isn't a black-box prediction. Every connection is a real causal mechanism."

---

### 00:35–00:50 — Running the Search
**[Screen: Click 'Run Search' → Monte-Carlo running]**

> "We search all possible surgical plans via Monte-Carlo counterfactual simulation."

*Plans populate in the list*

> "In under 10 seconds, we have the Top 5 surgical plans ranked by expected recovery probability."

---

### 00:50–01:05 — 3D Brain View
**[Screen: 3D Brain Anatomy tab — rotate the brain slowly]**

> "The 3D view shows the tumor — in red — the critical structures, and the safest surgical approach corridor in green."

*Slowly rotate the brain 180 degrees*

> "The surgeon can see exactly where to enter, and which structures to avoid."

---

### 01:05–01:20 — Causal Attribution ("Why This Plan?")
**[Screen: Why This Plan? section, Plan #1 tab, waterfall chart]**

> "But the real breakthrough is this: we explain WHY Plan 1 is safer."

*Point to waterfall bars*

> "Resecting the tumor reduces ICP by 34%... which restores neural function by 22%... which gives a 78% recovery probability — with a 95% confidence interval."

> "No existing surgical planning tool can do this."

---

### 01:20–01:30 — Intraoperative Mode
**[Screen: SNN Simulation Monitor — streaming vitals]**

> "During surgery, real-time vital monitoring alerts the team the moment a critical threshold is crossed."

*Show alert level changing from NORMAL → WARNING*

---

### 01:30–01:42 — Closing
**[Screen: Dashboard fade out → text overlay]**

```
"NeuroPlan AI"
"Causal AI for India's Neurosurgeons"
"Built on: Pearl Do-Calculus · Graph Neural Networks · LangGraph"
"Targeting: AIIMS · Apollo · NIMHANS · CMC Vellore"
""
"github.com/abhishekadari/brain-surgical-planner"
"⚠ Research prototype — not for clinical use"
```

---

## Recording Tips

- **Narrate slowly** — aim for ~130 words/minute (not 150+)
- **Mouse movements**: slow, deliberate, highlight what you're narrating
- **Music**: Soft ambient (Pixabay free license) — volume 15%
- **Edit in**: DaVinci Resolve (free) or CapCut
- **Captions**: Auto-generate in YouTube Studio, then edit for accuracy

## Upload Checklist

- [ ] YouTube: Title = "NeuroPlan AI — Causal Brain Tumor Surgical Planner for India | Forbes Demo"
- [ ] YouTube: Tags = AI, surgical planning, causal AI, India, brain tumor, Do-Calculus
- [ ] LinkedIn post with 3 screenshots + video link
- [ ] Tag: #IndiaHealthtech #CausalAI #MedicalAI #Forbes30Under30
- [ ] Mention: @AIIMS @ApolloHospitals @NIMHANS
