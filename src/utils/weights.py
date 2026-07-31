# src/utils/weights.py
"""Utility for downloading model checkpoints and verifying checksums."""

import hashlib
import urllib.request
from pathlib import Path
from loguru import logger


def download_weights(url: str, dest_path: Path, expected_sha256: str = None) -> bool:
    """Download weights from url to dest_path and verify checksum."""
    if dest_path.exists():
        if expected_sha256:
            if verify_checksum(dest_path, expected_sha256):
                logger.info(f"Weights already exist at {dest_path} and checksum is verified.")
                return True
            else:
                logger.warning(f"Checksum mismatch for local weights at {dest_path}. Re-downloading.")
        else:
            logger.info(f"Weights already exist at {dest_path}. Skipping download.")
            return True

    try:
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        logger.info(f"Downloading weights from {url} to {dest_path}...")
        urllib.request.urlretrieve(url, str(dest_path))

        if expected_sha256:
            if verify_checksum(dest_path, expected_sha256):
                logger.info("Weights downloaded and checksum verified successfully.")
                return True
            else:
                logger.error(f"Downloaded weights checksum mismatch. Deleting {dest_path}")
                if dest_path.exists():
                    dest_path.unlink()
                return False
        else:
            logger.info("Weights downloaded successfully.")
            return True
    except Exception as e:
        logger.error(f"Failed to download weights from {url}: {e}")
        return False


def verify_checksum(file_path: Path, expected_sha256: str) -> bool:
    """Verify SHA-256 checksum of a file."""
    sha256_hash = hashlib.sha256()
    try:
        with open(file_path, "rb") as f:
            for byte_block in iter(lambda: f.read(4096), b""):
                sha256_hash.update(byte_block)
        return sha256_hash.hexdigest() == expected_sha256
    except Exception as e:
        logger.error(f"Checksum verification failed for {file_path}: {e}")
        return False
