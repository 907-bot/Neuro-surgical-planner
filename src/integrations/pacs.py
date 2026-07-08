"""
Hospital PACS / DICOM connectivity helpers.

This module supports local DICOM directory indexing today and provides a clear
configuration surface for DIMSEweb/DICOMweb clients when hospital credentials
are available.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional

try:
    import pydicom
    PYDICOM_AVAILABLE = True
except ImportError:
    PYDICOM_AVAILABLE = False


@dataclass
class PACSConfig:
    ae_title: str = "NEUROPLAN"
    host: str = "localhost"
    port: int = 104
    dicomweb_base_url: Optional[str] = None
    tls: bool = True

    def to_dict(self) -> Dict:
        return asdict(self)


@dataclass
class DICOMStudy:
    patient_id: str
    study_instance_uid: str
    series_instance_uid: str
    modality: str
    path: str
    rows: Optional[int] = None
    columns: Optional[int] = None

    def to_dict(self) -> Dict:
        return asdict(self)


class PACSConnector:
    """Indexes local DICOM files and stores PACS connection metadata."""

    def __init__(self, config: Optional[PACSConfig] = None):
        self.config = config or PACSConfig()

    def index_dicom_directory(self, directory: str) -> List[DICOMStudy]:
        if not PYDICOM_AVAILABLE:
            raise RuntimeError("pydicom is required for DICOM/PACS integration.")

        root = Path(directory)
        if not root.exists():
            raise FileNotFoundError(root)

        studies: List[DICOMStudy] = []
        for path in sorted(p for p in root.rglob("*") if p.is_file()):
            try:
                ds = pydicom.dcmread(str(path), stop_before_pixels=True, force=True)
            except Exception:
                continue

            if not getattr(ds, "StudyInstanceUID", None):
                continue

            studies.append(
                DICOMStudy(
                    patient_id=str(getattr(ds, "PatientID", "")),
                    study_instance_uid=str(getattr(ds, "StudyInstanceUID", "")),
                    series_instance_uid=str(getattr(ds, "SeriesInstanceUID", "")),
                    modality=str(getattr(ds, "Modality", "")),
                    path=str(path),
                    rows=getattr(ds, "Rows", None),
                    columns=getattr(ds, "Columns", None),
                )
            )
        return studies

    def readiness(self) -> Dict:
        mock_catalog = Path("data/dicom/mock_hospital/mock_pacs_catalog.json")
        return {
            "configured": bool(self.config.host or self.config.dicomweb_base_url),
            "pydicom_available": PYDICOM_AVAILABLE,
            "config": self.config.to_dict(),
            "supported_modes": [
                "local_dicom_index",
                "mock_hospital_pacs",
                "dicomweb_query",
                "dimse_c_find",
            ],
            "mock_hospital_catalog_present": mock_catalog.exists(),
            "mock_hospital_studies": self._mock_study_count(mock_catalog),
        }

    @staticmethod
    def _mock_study_count(catalog_path: Path) -> int:
        if not catalog_path.exists():
            return 0
        try:
            import json

            return len(json.loads(catalog_path.read_text()))
        except Exception:
            return 0
