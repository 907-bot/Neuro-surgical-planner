"""
FDA 510(k) readiness tracker.

This does not grant clearance; it records the software artifacts required before
a clinical decision support 510(k) submission can be responsibly assembled.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List


@dataclass
class FDAReadinessItem:
    name: str
    required: bool
    complete: bool
    evidence_path: str
    notes: str

    def to_dict(self) -> Dict:
        return asdict(self)


class FDA510kReadiness:
    """Auditable checklist for the clinical decision support software pathway."""

    ITEMS = [
        ("software_description", True, "docs/regulatory/software_description.md"),
        ("intended_use_and_indications", True, "docs/regulatory/intended_use.md"),
        ("hazard_analysis", True, "docs/regulatory/hazard_analysis.md"),
        ("cybersecurity", True, "docs/regulatory/cybersecurity.md"),
        ("verification_validation", True, "outputs/benchmark_results.json"),
        ("retrospective_validation_100_cases", True, "outputs/retrospective_validation.json"),
        ("dicom_conformance", True, "docs/regulatory/dicom_conformance.md"),
        ("human_factors", True, "docs/regulatory/human_factors.md"),
    ]

    def assess(self, root_dir: str = ".") -> Dict:
        root = Path(root_dir)
        items: List[FDAReadinessItem] = []
        for name, required, evidence in self.ITEMS:
            path = root / evidence
            complete = path.exists() and path.stat().st_size > 0
            items.append(
                FDAReadinessItem(
                    name=name,
                    required=required,
                    complete=complete,
                    evidence_path=evidence,
                    notes="present" if complete else "missing evidence artifact",
                )
            )
        required_items = [i for i in items if i.required]
        complete_required = sum(1 for i in required_items if i.complete)
        return {
            "status": "ready_for_regulatory_review" if complete_required == len(required_items) else "not_ready",
            "complete_required": complete_required,
            "total_required": len(required_items),
            "items": [i.to_dict() for i in items],
            "clearance_granted": False,
        }
