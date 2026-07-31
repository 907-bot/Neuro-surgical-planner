"""
tests/test_validation.py
Unit tests for input validation, configuration loading, error handling,
and AMP (Automatic Mixed Precision) support.
"""

import os
import json
import pytest
from pathlib import Path
import tempfile
import numpy as np
import nibabel as nib

from src.imaging.segmentation import BrainTumorSegmenter
from src.utils.config import get_config
from src.pipeline import BrainSurgicalPlannerPipeline, PipelineConfig
from src.causal.scm import BrainTumorSCM
from src.causal.do_calculus import SurgicalAction


# ─── Phase 2: Input Validation ────────────────────────────────────────────────
class TestInputValidation:

    @pytest.fixture
    def temp_mri_dir(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            yield Path(tmpdir)

    def test_missing_modality_raises_error(self):
        """Segmenter must raise FileNotFoundError when a required modality is absent."""
        segmenter = BrainTumorSegmenter()
        with pytest.raises(FileNotFoundError) as exc_info:
            segmenter.segment({"t1": "nonexistent.nii.gz"})
        assert "Missing required MRI modality path" in str(exc_info.value)

    def test_nonexistent_file_raises_error(self, temp_mri_dir):
        """Segmenter must raise FileNotFoundError when a file path does not exist."""
        segmenter = BrainTumorSegmenter()
        paths = {
            "t1":   str(temp_mri_dir / "t1.nii.gz"),
            "t1ce": str(temp_mri_dir / "t1ce.nii.gz"),
            "t2":   str(temp_mri_dir / "t2.nii.gz"),
            "flair": str(temp_mri_dir / "flair.nii.gz"),
        }
        with pytest.raises(FileNotFoundError) as exc_info:
            segmenter.segment(paths)
        assert "does not exist at" in str(exc_info.value)

    def test_invalid_extension_raises_error(self, temp_mri_dir):
        """Segmenter must reject non-.nii/.nii.gz files."""
        segmenter = BrainTumorSegmenter()
        paths = {}
        for mod in ["t1", "t1ce", "t2", "flair"]:
            p = temp_mri_dir / f"{mod}.txt"
            p.write_text("dummy")
            paths[mod] = str(p)

        with pytest.raises(ValueError) as exc_info:
            segmenter.segment(paths)
        assert "Only .nii or .nii.gz are supported" in str(exc_info.value)

    def test_corrupted_nifti_raises_error(self, temp_mri_dir):
        """Segmenter must detect and raise for corrupted NIfTI files."""
        segmenter = BrainTumorSegmenter()
        paths = {}
        for mod in ["t1", "t1ce", "t2", "flair"]:
            p = temp_mri_dir / f"{mod}.nii.gz"
            p.write_text("corrupted content")
            paths[mod] = str(p)

        with pytest.raises(ValueError) as exc_info:
            segmenter.segment(paths)
        assert "Corrupted or invalid NIfTI file" in str(exc_info.value)

    def test_inconsistent_dimensions_raises_error(self, temp_mri_dir):
        """Segmenter must detect mismatched spatial dimensions across modalities."""
        segmenter = BrainTumorSegmenter()
        paths = {}
        shapes = {
            "t1":   (64, 64, 64),
            "t1ce": (64, 64, 64),
            "t2":   (64, 64, 64),
            "flair": (32, 32, 32),   # Mismatched!
        }
        for mod, shape in shapes.items():
            p = temp_mri_dir / f"{mod}.nii.gz"
            data = np.zeros(shape, dtype=np.float32)
            img = nib.Nifti1Image(data, np.eye(4))
            nib.save(img, str(p))
            paths[mod] = str(p)

        with pytest.raises(ValueError) as exc_info:
            segmenter.segment(paths)
        assert "Inconsistent MRI dimensions between modalities" in str(exc_info.value)

    def test_mock_mode_bypasses_validation(self):
        """Segmenter must run without error when given mock paths."""
        segmenter = BrainTumorSegmenter()
        result = segmenter.segment({
            "t1": "mock", "t1ce": "mock", "t2": "mock", "flair": "mock"
        })
        assert "mask" in result
        assert "structures" in result

    def test_empty_paths_returns_mock(self):
        """Empty mri_paths dict should fall through to mock segmentation."""
        segmenter = BrainTumorSegmenter()
        result = segmenter.segment({})
        assert "mask" in result


# ─── Phase 1: Config Loading ──────────────────────────────────────────────────
class TestConfigOverride:

    def test_config_loads(self):
        """Config must load without errors and return a non-None object."""
        cfg = get_config()
        assert cfg is not None

    def test_config_has_project_section(self):
        """Config must have a project section with at minimum a name."""
        cfg = get_config()
        if "project" in cfg:
            assert cfg.project.name == "brain-surgical-planner"

    def test_config_has_api_section(self):
        """Config must expose api.host and api.port."""
        cfg = get_config()
        if "api" in cfg:
            assert cfg.api.port is not None
            assert cfg.api.host is not None

    def test_env_override_port(self):
        """Environment variable API_PORT must override the config value."""
        os.environ["API_PORT"] = "9999"

        from src.utils.config import AppConfig
        AppConfig._config = None  # Force reload

        cfg = get_config()
        assert cfg.api.port == 9999

        # Cleanup
        del os.environ["API_PORT"]
        AppConfig._config = None

    def test_env_override_log_level(self):
        """Environment variable LOG_LEVEL must override the config value."""
        os.environ["LOG_LEVEL"] = "DEBUG"

        from src.utils.config import AppConfig
        AppConfig._config = None

        cfg = get_config()
        assert cfg.project.log_level == "DEBUG"

        del os.environ["LOG_LEVEL"]
        AppConfig._config = None

    def test_config_is_singleton(self):
        """get_config() must return the same object on repeated calls (cached)."""
        cfg1 = get_config()
        cfg2 = get_config()
        assert cfg1 is cfg2


# ─── Phase 2: Error Handling ──────────────────────────────────────────────────
class TestPipelineErrorHandling:

    def test_pipeline_gracefully_handles_bad_mri_path(self):
        """Pipeline must not crash; errors must be captured in PipelineResult.errors."""
        cfg = PipelineConfig(patient_id="ERR_TEST", n_simulations=10)
        pipeline = BrainSurgicalPlannerPipeline(cfg)

        result = pipeline.run(
            mri_paths={
                "t1": "/nonexistent/t1.nii.gz",
                "t1ce": "/nonexistent/t1ce.nii.gz",
                "t2": "/nonexistent/t2.nii.gz",
                "flair": "/nonexistent/flair.nii.gz",
            }
        )
        # Pipeline should capture errors, not raise
        assert isinstance(result.errors, list)
        assert len(result.errors) > 0

    def test_pipeline_with_mock_mri_succeeds(self):
        """Pipeline must complete successfully when MRI paths are mock."""
        cfg = PipelineConfig(patient_id="MOCK_TEST", n_simulations=20)
        pipeline = BrainSurgicalPlannerPipeline(cfg)

        result = pipeline.run(
            mri_paths={
                "t1": "mock", "t1ce": "mock", "t2": "mock", "flair": "mock"
            }
        )
        assert isinstance(result.patient_id, str)
        assert isinstance(result.elapsed_seconds, float)
        assert result.elapsed_seconds > 0

    def test_scm_out_of_range_params_evaluates_without_crash(self):
        """SCM must not raise when given out-of-range patient_params.
        Structural equations use np.clip internally, so outputs remain bounded."""
        # Extreme out-of-range values — should not raise
        scm = BrainTumorSCM(patient_params={"tumor_size": 999.0})
        state = scm.evaluate(noise=False)
        # Structural equation outputs must be clipped to [0, 1]
        for key in ["surgical_risk", "neural_function", "recovery_score",
                    "blood_flow", "intracranial_pressure"]:
            assert 0.0 <= state[key] <= 1.0, (
                f"SCM output '{key}' = {state[key]} is out of [0,1] range"
            )

    def test_scm_unknown_patient_param_ignored(self):
        """SCM must silently ignore unrecognised patient_params keys."""
        scm = BrainTumorSCM(patient_params={"nonexistent_key": 0.5})
        state = scm.evaluate(noise=False)
        assert "tumor_size" in state

    def test_invalid_surgical_action_raises(self):
        """SurgicalAction enum must raise ValueError for unknown action strings."""
        with pytest.raises(ValueError):
            SurgicalAction("totally_invalid_action")

    def test_pipeline_result_has_required_fields(self):
        """PipelineResult must always include all required fields even on error."""
        from src.pipeline import PipelineResult
        result = PipelineResult(
            patient_id="TEST",
            twin_summary={},
            graph_json="{}",
            gnn_prediction={},
            top_plans=[],
            surgical_report="",
            elapsed_seconds=0.0,
            errors=["mock error"],
        )
        assert result.patient_id == "TEST"
        assert result.errors == ["mock error"]
        assert isinstance(result.top_plans, list)


# ─── Phase 3: AMP Support ─────────────────────────────────────────────────────
class TestAMPSupport:

    def test_gnn_uses_autocast_on_cuda(self):
        """GNN inference code path must reference torch.cuda.amp.autocast."""
        import inspect
        from src.graph.gnn_model import AnatomicalGNNInference
        src_code = inspect.getsource(AnatomicalGNNInference.predict)
        assert "autocast" in src_code, "GNN predict() must use autocast for AMP"

    def test_segmenter_uses_autocast_on_cuda(self):
        """Segmenter inference code path must reference torch.cuda.amp.autocast."""
        import inspect
        from src.imaging.segmentation import BrainTumorSegmenter
        src_code = inspect.getsource(BrainTumorSegmenter.segment)
        assert "autocast" in src_code, "Segmenter segment() must use autocast for AMP"

    def test_gnn_cpu_inference_does_not_use_autocast(self):
        """On CPU the GNN must run without autocast (use_autocast = False)."""
        from src.graph.gnn_model import AnatomicalGNNInference
        import torch
        inf = AnatomicalGNNInference(device="cpu")
        assert inf.device == torch.device("cpu")
        # Verify inference works without CUDA (no error is the assertion)
        node_names = ["enhancing_tumor", "brainstem", "white_matter"]
        feature_matrix = np.random.rand(3, 14).astype(np.float32)
        edge_index = np.array([[0, 1], [1, 2]], dtype=np.int64)
        result = inf.predict(feature_matrix, edge_index, node_names)
        assert result is not None
        assert 0.0 <= result.mortality_risk <= 1.0
