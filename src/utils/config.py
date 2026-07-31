# src/utils/config.py
"""Central configuration management for the Neuro-Surgical-Planner.

Loads configurations from config.yaml and overrides them with .env parameters.
"""

import os
from pathlib import Path
from typing import Any, Dict, Optional
from dotenv import load_dotenv
from omegaconf import OmegaConf
from loguru import logger

# Load environment variables from .env if present
project_root = Path(__file__).resolve().parents[2]
env_path = project_root / ".env"
if env_path.exists():
    load_dotenv(dotenv_path=env_path)
else:
    load_dotenv()


class AppConfig:
    _config = None

    @classmethod
    def get_config(cls) -> OmegaConf:
        if cls._config is None:
            cls._config = cls._load_config()
        return cls._config

    @classmethod
    def _load_config(cls) -> OmegaConf:
        config_path = project_root / "configs" / "config.yaml"

        # Load base yaml config
        if config_path.exists():
            try:
                base_cfg = OmegaConf.load(config_path)
                logger.info(f"Loaded base config from {config_path}")
            except Exception as e:
                logger.error(f"Failed to load yaml config from {config_path}: {e}")
                base_cfg = OmegaConf.create()
        else:
            logger.warning(f"Config file not found at {config_path}. Using empty config.")
            base_cfg = OmegaConf.create()

        # Merge with environment variables
        env_mappings = {
            "DATASET_PATH": "storage.dataset_path",
            "MODEL_PATH": "storage.model_path",
            "OUTPUT_DIR": "patient.output_dir",
            "LOG_LEVEL": "project.log_level",
            "API_HOST": "api.host",
            "API_PORT": "api.port",
            "API_RELOAD": "api.reload",
            "API_WORKERS": "api.workers",
            "POSTGRES_URL": "storage.postgres_url",
            "QDRANT_URL": "storage.qdrant_url",
            "NEO4J_URL": "storage.neo4j_url",
            "NEO4J_USER": "storage.neo4j_user",
            "NEO4J_PASSWORD": "storage.neo4j_password",
        }

        for env_key, config_path_str in env_mappings.items():
            val = os.getenv(env_key)
            if val is not None:
                # Convert values where necessary
                if env_key in ("API_PORT", "API_WORKERS"):
                    try:
                        val = int(val)
                    except ValueError:
                        pass
                elif env_key == "API_RELOAD":
                    val = val.lower() in ("true", "1", "yes")

                # Update config dynamically
                OmegaConf.update(base_cfg, config_path_str, val)
                logger.debug(f"Overriding {config_path_str} from environment variable {env_key}")

        return base_cfg


def get_config() -> OmegaConf:
    """Get the central configuration object."""
    return AppConfig.get_config()
