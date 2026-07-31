"""
Mock hospital PACS with DICOMweb and DIMSE-style query interfaces.

Generates minimal DICOM studies for integration testing when hospital credentials
are unavailable. Network clients operate against the local mock catalog.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

from loguru import logger

from src.integrations.pacs import DICOMStudy, PACSConfig, PACSConnector

try:
    import pydicom
    from pydicom.dataset import Dataset, FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian, generate_uid, MRImageStorage
    PYDICOM_AVAILABLE = True
except ImportError:
    PYDICOM_AVAILABLE = False


@dataclass
class MockStudyRecord:
    patient_id: str
    patient_name: str
    study_instance_uid: str
    series_instance_uid: str
    study_date: str
    modality: str
    description: str
    path: str

    def to_dict(self) -> Dict:
        return asdict(self)


class MockHospitalPACS:
    """In-process hospital PACS backed by generated DICOM files."""

    CATALOG_FILE = "mock_pacs_catalog.json"

    def __init__(self, root_dir: str = "data/dicom/mock_hospital"):
        self.root_dir = Path(root_dir)
        self.root_dir.mkdir(parents=True, exist_ok=True)
        self.catalog_path = self.root_dir / self.CATALOG_FILE
        self.records: List[MockStudyRecord] = self._load_catalog()

    def generate_studies(self, n_patients: int = 12, seed: int = 42) -> List[MockStudyRecord]:
        import numpy as np

        rng = np.random.RandomState(seed)
        created: List[MockStudyRecord] = []

        for i in range(n_patients):
            patient_id = f"MRN{10000 + i:05d}"
            patient_name = f"TEST^{i:03d}^BRAIN"
            study_uid = f"1.2.826.0.1.3680043.8.498.{seed}.{i}"
            series_uid = f"1.2.826.0.1.3680043.8.498.{seed}.{i}.1"
            study_date = datetime.utcnow().strftime("%Y%m%d")
            modality = "MR"
            description = rng.choice(
                ["Brain tumor follow-up", "Pre-op craniotomy planning", "Post-op surveillance"]
            )

            patient_dir = self.root_dir / patient_id / study_uid
            patient_dir.mkdir(parents=True, exist_ok=True)
            dicom_path = patient_dir / f"{series_uid}.dcm"

            if PYDICOM_AVAILABLE:
                self._write_minimal_mr_dicom(
                    path=dicom_path,
                    patient_id=patient_id,
                    patient_name=patient_name,
                    study_uid=study_uid,
                    series_uid=series_uid,
                    study_date=study_date,
                    description=description,
                )
            else:
                dicom_path.write_bytes(b"DICM")  # placeholder for local indexing without pydicom
                logger.warning("pydicom unavailable; wrote placeholder DICOM stub for catalog testing.")

            record = MockStudyRecord(
                patient_id=patient_id,
                patient_name=patient_name,
                study_instance_uid=study_uid,
                series_instance_uid=series_uid,
                study_date=study_date,
                modality=modality,
                description=description,
                path=str(dicom_path),
            )
            created.append(record)

        self.records.extend(created)
        self._save_catalog()
        logger.info(f"Generated {len(created)} mock DICOM studies in {self.root_dir}")
        return created

    def list_studies(self) -> List[MockStudyRecord]:
        return list(self.records)

    def _load_catalog(self) -> List[MockStudyRecord]:
        if not self.catalog_path.exists():
            return []
        raw = json.loads(self.catalog_path.read_text())
        return [MockStudyRecord(**item) for item in raw]

    def _save_catalog(self):
        self.catalog_path.write_text(json.dumps([r.to_dict() for r in self.records], indent=2))

    def _write_minimal_mr_dicom(
        self,
        path: Path,
        patient_id: str,
        patient_name: str,
        study_uid: str,
        series_uid: str,
        study_date: str,
        description: str,
    ):
        import numpy as np

        file_meta = FileMetaDataset()
        file_meta.MediaStorageSOPClassUID = MRImageStorage
        file_meta.MediaStorageSOPInstanceUID = generate_uid()
        file_meta.TransferSyntaxUID = ExplicitVRLittleEndian

        ds = Dataset()
        ds.file_meta = file_meta
        ds.is_little_endian = True
        ds.is_implicit_VR = False

        ds.PatientID = patient_id
        ds.PatientName = patient_name
        ds.PatientSex = "O"
        ds.StudyInstanceUID = study_uid
        ds.SeriesInstanceUID = series_uid
        ds.SOPClassUID = MRImageStorage
        ds.SOPInstanceUID = file_meta.MediaStorageSOPInstanceUID
        ds.Modality = "MR"
        ds.StudyDate = study_date
        ds.StudyDescription = description
        ds.SeriesDescription = "T1 post-contrast axial"
        ds.Rows = 64
        ds.Columns = 64
        ds.BitsAllocated = 16
        ds.BitsStored = 16
        ds.HighBit = 15
        ds.PixelRepresentation = 0
        ds.SamplesPerPixel = 1
        ds.PhotometricInterpretation = "MONOCHROME2"
        ds.PixelData = np.random.randint(0, 4096, size=(64, 64), dtype=np.uint16).tobytes()

        pydicom.dcmwrite(str(path), ds)


class DICOMwebClient:
    """Mock DICOMweb QIDO-RS client over the local mock hospital catalog."""

    def __init__(self, config: PACSConfig, catalog_root: str = "data/dicom/mock_hospital"):
        self.config = config
        self.pacs = MockHospitalPACS(catalog_root)

    def query_studies(
        self,
        patient_id: Optional[str] = None,
        modality: Optional[str] = None,
        limit: int = 50,
    ) -> List[Dict]:
        studies = self.pacs.list_studies()
        if patient_id:
            studies = [s for s in studies if s.patient_id == patient_id]
        if modality:
            studies = [s for s in studies if s.modality.upper() == modality.upper()]
        return [self._to_dicomweb_resource(s) for s in studies[:limit]]

    def retrieve_instance(self, study_instance_uid: str) -> Optional[Dict]:
        for record in self.pacs.list_studies():
            if record.study_instance_uid == study_instance_uid:
                return record.to_dict()
        return None

    def readiness(self) -> Dict:
        return {
            "mode": "dicomweb",
            "base_url": self.config.dicomweb_base_url or "mock://local/dicomweb",
            "studies_indexed": len(self.pacs.list_studies()),
            "connected": True,
        }

    def _to_dicomweb_resource(self, record: MockStudyRecord) -> Dict:
        return {
            "00100020": {"vr": "LO", "Value": [record.patient_id]},
            "00100010": {"vr": "PN", "Value": [{"Alphabetic": record.patient_name}]},
            "0020000D": {"vr": "UI", "Value": [record.study_instance_uid]},
            "0020000E": {"vr": "UI", "Value": [record.series_instance_uid]},
            "00080060": {"vr": "CS", "Value": [record.modality]},
            "00080020": {"vr": "DA", "Value": [record.study_date]},
            "00081030": {"vr": "LO", "Value": [record.description]},
            "local_path": record.path,
        }


class DIMSEClient:
    """Mock DIMSE C-FIND client over the local mock hospital catalog."""

    def __init__(self, config: PACSConfig, catalog_root: str = "data/dicom/mock_hospital"):
        self.config = config
        self.pacs = MockHospitalPACS(catalog_root)

    def c_find(
        self,
        patient_id: Optional[str] = None,
        patient_name: Optional[str] = None,
        modality: Optional[str] = None,
        limit: int = 50,
    ) -> List[DICOMStudy]:
        studies = self.pacs.list_studies()
        if patient_id:
            studies = [s for s in studies if s.patient_id == patient_id]
        if patient_name:
            studies = [s for s in studies if patient_name.upper() in s.patient_name.upper()]
        if modality:
            studies = [s for s in studies if s.modality.upper() == modality.upper()]

        return [
            DICOMStudy(
                patient_id=s.patient_id,
                study_instance_uid=s.study_instance_uid,
                series_instance_uid=s.series_instance_uid,
                modality=s.modality,
                path=s.path,
                rows=64,
                columns=64,
            )
            for s in studies[:limit]
        ]

    def readiness(self) -> Dict:
        return {
            "mode": "dimse",
            "ae_title": self.config.ae_title,
            "host": self.config.host,
            "port": self.config.port,
            "studies_indexed": len(self.pacs.list_studies()),
            "connected": True,
        }


def ensure_mock_hospital_pacs(n_patients: int = 12) -> MockHospitalPACS:
    pacs = MockHospitalPACS()
    if not pacs.list_studies():
        pacs.generate_studies(n_patients=n_patients)
    return pacs


def index_mock_hospital_directory(catalog_root: str = "data/dicom/mock_hospital") -> List[DICOMStudy]:
    connector = PACSConnector(PACSConfig())
    if PYDICOM_AVAILABLE:
        try:
            return connector.index_dicom_directory(catalog_root)
        except Exception:
            pass
    return _studies_from_mock_catalog(catalog_root)


def _studies_from_mock_catalog(catalog_root: str) -> List[DICOMStudy]:
    catalog_path = Path(catalog_root) / MockHospitalPACS.CATALOG_FILE
    if not catalog_path.exists():
        return []
    records = json.loads(catalog_path.read_text())
    return [
        DICOMStudy(
            patient_id=item["patient_id"],
            study_instance_uid=item["study_instance_uid"],
            series_instance_uid=item["series_instance_uid"],
            modality=item.get("modality", "MR"),
            path=item["path"],
            rows=64,
            columns=64,
        )
        for item in records
    ]
