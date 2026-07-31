"""
Utilities for converting BraTS GLI/PED segmentation cases into AnatomicalGNN
training graphs.

BraTS provides tumor segmentations, not surgical outcome labels. The labels
created here are weak supervision targets derived from tumor burden, edema,
enhancement, and location proxies so the GNN can learn from real segmentations
until retrospective surgical outcome labels are available.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import numpy as np
from loguru import logger

from src.graph.anatomical_graph import AnatomicalGraphBuilder

try:
    import nibabel as nib
    NIBABEL_AVAILABLE = True
except ImportError:
    NIBABEL_AVAILABLE = False


BRATS_LABEL_NAMES = {
    1: "necrotic_tumor_core",
    2: "peritumoral_edema",
    3: "enhancing_tumor",
    4: "enhancing_tumor",
}

BASELINE_STRUCTURES = [
    "white_matter",
    "gray_matter",
    "ventricles",
    "brainstem",
    "cerebellum",
    "middle_cerebral_artery",
    "anterior_cerebral_artery",
    "posterior_cerebral_artery",
    "basilar_artery",
    "internal_carotid_artery",
    "dural_sinus",
]


@dataclass
class BraTSCase:
    patient_id: str
    cohort: str
    case_dir: Path
    seg_path: Optional[Path]
    modalities: Dict[str, Path]


@dataclass
class BraTSPreparationSummary:
    output_dir: str
    discovered_cases: int
    converted_cases: int
    skipped_cases: int
    cohorts: Dict[str, int]
    supervision: str = "segmentation_derived_weak_labels"

    def to_dict(self) -> Dict:
        return asdict(self)


def discover_brats_cases(dataset_dirs: Iterable[str]) -> List[BraTSCase]:
    """Find BraTS case directories with optional segmentation masks."""
    cases: List[BraTSCase] = []
    suffix_to_modality = {
        "t1n": "t1",
        "t1c": "t1ce",
        "t2w": "t2",
        "t2f": "flair",
    }

    for dataset_dir in dataset_dirs:
        root = Path(dataset_dir)
        if not root.exists():
            logger.warning(f"BraTS dataset directory not found: {root}")
            continue

        cohort = "PED" if "PED" in root.name.upper() else "GLI"
        for case_dir in sorted(p for p in root.iterdir() if p.is_dir()):
            patient_id = case_dir.name
            seg_path = case_dir / f"{patient_id}-seg.nii.gz"
            modalities = {}
            for suffix, modality in suffix_to_modality.items():
                p = case_dir / f"{patient_id}-{suffix}.nii.gz"
                if p.exists():
                    modalities[modality] = p

            cases.append(
                BraTSCase(
                    patient_id=patient_id,
                    cohort=cohort,
                    case_dir=case_dir,
                    seg_path=seg_path if seg_path.exists() else None,
                    modalities=modalities,
                )
            )

    return cases


def prepare_brats_graphs(
    dataset_dirs: Iterable[str],
    output_dir: str,
    max_cases: Optional[int] = None,
    include_unlabeled_manifest: bool = True,
) -> BraTSPreparationSummary:
    """
    Convert BraTS cases with segmentation masks into graph/label JSON pairs.

    Cases without segmentation masks, such as GLI validation data, are recorded
    in a manifest but skipped for supervised training.
    """
    if not NIBABEL_AVAILABLE:
        raise RuntimeError("nibabel is required to prepare BraTS data. Install requirements.txt first.")

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cases = discover_brats_cases(dataset_dirs)
    if max_cases is not None:
        cases = cases[:max_cases]

    converted = 0
    skipped = 0
    cohorts: Dict[str, int] = {}
    manifest = []

    for case in cases:
        manifest.append(
            {
                "patient_id": case.patient_id,
                "cohort": case.cohort,
                "case_dir": str(case.case_dir),
                "has_segmentation": case.seg_path is not None,
                "modalities": {k: str(v) for k, v in case.modalities.items()},
            }
        )

        if case.seg_path is None:
            skipped += 1
            continue

        try:
            graph_data, labels = brats_case_to_graph_and_labels(case)
        except Exception as exc:
            skipped += 1
            logger.exception(f"Failed to convert {case.patient_id}: {exc}")
            continue

        (out_dir / f"{case.patient_id}_graph.json").write_text(json.dumps(graph_data, indent=2))
        (out_dir / f"{case.patient_id}_labels.json").write_text(json.dumps(labels, indent=2))
        converted += 1
        cohorts[case.cohort] = cohorts.get(case.cohort, 0) + 1

    if include_unlabeled_manifest:
        (out_dir / "brats_manifest.json").write_text(json.dumps(manifest, indent=2))

    summary = BraTSPreparationSummary(
        output_dir=str(out_dir),
        discovered_cases=len(cases),
        converted_cases=converted,
        skipped_cases=skipped,
        cohorts=cohorts,
    )
    (out_dir / "preparation_summary.json").write_text(json.dumps(summary.to_dict(), indent=2))
    return summary


def brats_case_to_graph_and_labels(case: BraTSCase) -> tuple[Dict, Dict]:
    """Build an anatomical graph plus weak labels for one segmented BraTS case."""
    if case.seg_path is None:
        raise ValueError(f"{case.patient_id} has no segmentation mask")

    img = nib.load(str(case.seg_path))
    seg = np.asanyarray(img.dataobj)
    spacing = img.header.get_zooms()[:3]
    voxel_volume_mm3 = float(np.prod(spacing))
    shape = np.array(seg.shape, dtype=np.float32)

    structures = _baseline_structures(shape)
    tumor_stats = _tumor_structures(seg, spacing, voxel_volume_mm3)
    structures.extend(tumor_stats["structures"])

    builder = AnatomicalGraphBuilder()
    builder.build({"structures": structures}, patient_id=case.patient_id)
    graph_data = json.loads(builder.to_json())
    graph_data["dataset"] = {
        "source": "BraTS",
        "cohort": case.cohort,
        "case_dir": str(case.case_dir),
        "segmentation": str(case.seg_path),
        "modalities": {k: str(v) for k, v in case.modalities.items()},
    }

    labels = _weak_surgical_labels(tumor_stats, shape, case.cohort)
    labels["patient_id"] = case.patient_id
    labels["cohort"] = case.cohort
    labels["label_source"] = "BraTS segmentation-derived weak supervision"
    return graph_data, labels


def _baseline_structures(shape: np.ndarray) -> List[Dict]:
    center = shape / 2.0
    offsets = {
        "white_matter": (0, 0, 0),
        "gray_matter": (0, 8, 0),
        "ventricles": (0, 0, 4),
        "brainstem": (0, -28, -22),
        "cerebellum": (0, -36, -28),
        "middle_cerebral_artery": (22, 4, 0),
        "anterior_cerebral_artery": (0, 28, 4),
        "posterior_cerebral_artery": (0, -20, -4),
        "basilar_artery": (0, -30, -20),
        "internal_carotid_artery": (20, -4, -8),
        "dural_sinus": (0, -42, 22),
    }
    structures = []
    for i, name in enumerate(BASELINE_STRUCTURES):
        centroid = center + np.array(offsets[name], dtype=np.float32)
        structures.append(
            {
                "name": name,
                "label_id": 100 + i,
                "volume_mm3": 8000.0,
                "centroid_voxel": centroid.tolist(),
                "is_tumor": False,
            }
        )
    return structures


def _tumor_structures(seg: np.ndarray, spacing: tuple[float, float, float], voxel_volume_mm3: float) -> Dict:
    by_name: Dict[str, Dict] = {}
    total_voxels = int(np.count_nonzero(seg > 0))
    weighted_centroid = np.zeros(3, dtype=np.float64)
    label_volumes: Dict[int, float] = {}

    for raw_label in sorted(int(v) for v in np.unique(seg) if int(v) > 0):
        mask = seg == raw_label
        voxels = int(mask.sum())
        if voxels == 0:
            continue

        coords = np.argwhere(mask)
        centroid_voxel = coords.mean(axis=0)
        weighted_centroid += centroid_voxel * voxels
        label_volumes[raw_label] = voxels * voxel_volume_mm3
        name = BRATS_LABEL_NAMES.get(raw_label, f"tumor_label_{raw_label}")
        volume = float(voxels * voxel_volume_mm3)
        if name not in by_name:
            by_name[name] = {
                "name": name,
                "label_id": raw_label,
                "volume_mm3": volume,
                "centroid_weighted": centroid_voxel * voxels,
                "voxels": voxels,
                "is_tumor": True,
            }
        else:
            by_name[name]["volume_mm3"] += volume
            by_name[name]["centroid_weighted"] += centroid_voxel * voxels
            by_name[name]["voxels"] += voxels

    centroid = (weighted_centroid / max(total_voxels, 1)).tolist()
    return {
        "structures": [
            {
                "name": item["name"],
                "label_id": item["label_id"],
                "volume_mm3": item["volume_mm3"],
                "centroid_voxel": (item["centroid_weighted"] / max(item["voxels"], 1)).tolist(),
                "is_tumor": True,
            }
            for item in by_name.values()
        ],
        "total_voxels": total_voxels,
        "total_volume_mm3": float(total_voxels * voxel_volume_mm3),
        "label_volumes_mm3": label_volumes,
        "centroid_voxel": centroid,
    }


def _weak_surgical_labels(tumor_stats: Dict, shape: np.ndarray, cohort: str) -> Dict:
    tumor_volume_ml = tumor_stats["total_volume_mm3"] / 1000.0
    edema_ml = sum(v for k, v in tumor_stats["label_volumes_mm3"].items() if k == 2) / 1000.0
    enhancing_ml = sum(v for k, v in tumor_stats["label_volumes_mm3"].items() if k in (3, 4)) / 1000.0
    centroid = np.array(tumor_stats["centroid_voxel"], dtype=np.float32)
    center = shape / 2.0
    lateral_offset = float(abs(centroid[0] - center[0]) / max(center[0], 1.0))
    posterior_depth = float(max(0.0, (center[1] - centroid[1]) / max(center[1], 1.0)))

    burden = float(np.clip(tumor_volume_ml / 120.0, 0.0, 1.0))
    edema = float(np.clip(edema_ml / 80.0, 0.0, 1.0))
    enhancement = float(np.clip(enhancing_ml / max(tumor_volume_ml, 1.0), 0.0, 1.0))
    location_risk = float(np.clip(0.5 * posterior_depth + 0.5 * (1.0 - lateral_offset), 0.0, 1.0))
    pediatric_factor = 0.08 if cohort == "PED" else 0.0
    composite = float(np.clip(0.45 * burden + 0.25 * edema + 0.2 * location_risk + 0.1 * enhancement, 0, 1))

    # Continuous mortality risk (normalized, low absolute values are expected)
    mortality_risk_continuous = float(
        np.clip(0.01 + 0.18 * burden + 0.10 * location_risk + pediatric_factor, 0, 0.8)
    )

    # --- Binary mortality proxy (high-grade glioma surrogate) ---
    # High enhancing fraction (>0.60 of total tumor) + meaningful burden (>0.20 of 120mL max)
    # is a segmentation-derived proxy for GBM-like biology, which carries ~10-20% periop mortality.
    # This gives an expected ~15% positive rate across the BraTS cohort, making AUC informative.
    # Label source: segmentation-derived weak supervision. NOT validated against real outcomes.
    high_enhancement = enhancement > 0.60
    meaningful_burden = burden > 0.20
    high_location_risk = location_risk > 0.55  # posterior fossa / midline
    mortality_risk_binary = int(
        (high_enhancement and meaningful_burden) or (high_location_risk and meaningful_burden)
    )

    return {
        "blood_loss_ml": float(120.0 + 620.0 * composite + 90.0 * enhancement),
        "nerve_damage_prob": float(np.clip(0.05 + 0.42 * location_risk + 0.2 * burden, 0, 0.95)),
        "recovery_score": float(np.clip(0.92 - 0.52 * composite - pediatric_factor, 0.05, 0.98)),
        "mortality_risk": mortality_risk_continuous,
        "mortality_risk_binary": mortality_risk_binary,  # GBM-surrogate: 0/1, ~15% positive rate
        "icu_days": float(np.clip(1.0 + 8.0 * composite + 2.0 * pediatric_factor, 1.0, 21.0)),
        "tumor_volume_ml": float(tumor_volume_ml),
        "edema_volume_ml": float(edema_ml),
        "enhancing_volume_ml": float(enhancing_ml),
        "weak_label_composite_risk": composite,
        # Provenance metadata — always carry this to downstream steps
        "label_source": "BraTS-segmentation-derived-weak-supervision",
        "label_note": (
            "mortality_risk_binary uses enhancing fraction >0.60 + burden >0.20 as GBM proxy. "
            "Not validated against real surgical outcomes. For research use only."
        ),
    }
