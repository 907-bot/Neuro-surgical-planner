# DICOM Conformance Statement (summary)

## Supported SOP Classes (read/index)
- MR Image Storage (mock + local directory indexer)

## Supported Operations
- Local filesystem DICOM indexing (`PACSConnector.index_dicom_directory`)
- Mock hospital PACS catalog (`MockHospitalPACS`)
- Mock DICOMweb QIDO-RS query (`DICOMwebClient.query_studies`)
- Mock DIMSE C-FIND (`DIMSEClient.c_find`)

## Not Yet Supported
- Live DIMSE C-MOVE / C-STORE to hospital PACS
- Production DICOMweb WADO-RS retrieve over TLS

## Character Set
Default ISO_IR 100 (Latin-1) for generated test objects.
