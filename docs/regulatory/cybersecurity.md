# Cybersecurity — SBOM and Controls

## SBOM
Python dependencies tracked in `requirements.txt` and Docker image build.

## Controls
- TLS recommended for hospital deployment (`PACSConfig.tls`)
- No storage of PHI in repository artifacts
- API CORS restricted in production deployments
- Secrets (PACS credentials, API keys) via environment variables only

## Vulnerability Management
Dependabot / periodic `pip audit` recommended prior to release builds.
