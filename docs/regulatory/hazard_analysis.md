# Hazard Analysis (ISO 14971 summary)

| Hazard | Cause | Harm | Mitigation |
|--------|-------|------|------------|
| Incorrect risk estimate | Weak training labels / domain shift | Suboptimal surgical plan | Retrospective validation gate; uncertainty display |
| Over-reliance on CDS | UI ambiguity | Delayed clinician judgment | Intended-use labeling; human factors validation |
| Stale model | Outdated checkpoint | Wrong predictions | Model versioning + benchmark artifact |
| PACS mis-identification | Wrong DICOM study indexed | Planning on wrong patient | Patient ID cross-check in workflow |
| Neurophysiology false negative | Simulator vs live device mismatch | Missed nerve injury signal | Live device validation before clinical use |

Residual risk: acceptable only with clinician oversight and completed V&V on real outcomes.
