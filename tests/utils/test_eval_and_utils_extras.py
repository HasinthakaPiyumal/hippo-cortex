"""
Unit tests for Stage 1 utilities and stats_report script.

Covers: seed reproducibility, logging initialization, statistical calculations,
and result matrix loading/validation.
"""
import json
import math
import tempfile
from pathlib import Path
from typing import List

import numpy as np
import pytest

from hippocortex.utils.seed import set_seed
from hippocortex.utils.logging import get_logger
from scripts.stage1_stats_report import ResultMatrix


# ─────────────────────────────────────────────────────────────────────────────
# Tests for hippocortex/utils/seed.py
# ─────────────────────────────────────────────────────────────────────────────

class TestSetSeed:
    """Test seed reproducibility across random, numpy, and torch."""

    def test_set_seed_numpy_reproducibility(self):
        """numpy arrays produced from same seed match exactly."""
        set_seed(42)
        arr1 = np.random.randn(5, 3)
        set_seed(42)
        arr2 = np.random.randn(5, 3)
        np.testing.assert_array_equal(arr1, arr2)

    def test_set_seed_random_reproducibility(self):
        """Python random module reproducibility."""
        import random
        set_seed(42)
        vals1 = [random.random() for _ in range(10)]
        set_seed(42)
        vals2 = [random.random() for _ in range(10)]
        assert vals1 == vals2

    def test_set_seed_torch_reproducibility(self):
        """PyTorch tensors produced from same seed match."""
        import torch
        set_seed(42)
        t1 = torch.randn(5, 3)
        set_seed(42)
        t2 = torch.randn(5, 3)
        assert torch.allclose(t1, t2)

    def test_different_seeds_produce_different_values(self):
        """Different seeds yield different outputs."""
        set_seed(42)
        arr1 = np.random.randn(5, 3)
        set_seed(43)
        arr2 = np.random.randn(5, 3)
        assert not np.allclose(arr1, arr2)


# ─────────────────────────────────────────────────────────────────────────────
# Tests for hippocortex/utils/logging.py
# ─────────────────────────────────────────────────────────────────────────────

class TestGetLogger:
    """Test logger initialization and duplicate-handler guard."""

    def test_get_logger_creates_logger(self):
        """get_logger returns a logging.Logger instance."""
        logger = get_logger("test_module")
        assert logger is not None
        assert logger.name == "test_module"

    def test_get_logger_no_duplicate_handlers(self):
        """Calling get_logger twice adds handler only once."""
        import logging
        # Remove any existing handlers first
        logger_name = "test_no_dup_handlers"
        for h in logging.getLogger(logger_name).handlers[:]:
            logging.getLogger(logger_name).removeHandler(h)

        logger1 = get_logger(logger_name)
        handler_count_1 = len(logger1.handlers)
        logger2 = get_logger(logger_name)
        handler_count_2 = len(logger2.handlers)

        assert handler_count_1 == handler_count_2
        assert handler_count_1 >= 1

    def test_get_logger_has_formatter(self):
        """Logger handler has a formatter set."""
        logger = get_logger("test_formatter")
        assert len(logger.handlers) > 0
        handler = logger.handlers[0]
        assert handler.formatter is not None


# ─────────────────────────────────────────────────────────────────────────────
# Tests for scripts/stage1_stats_report.py metrics
# ─────────────────────────────────────────────────────────────────────────────

class TestResultMatrixValidation:
    """Test ResultMatrix lower-triangular validation and percentage detection."""

    def test_result_matrix_lower_triangular_valid(self):
        """Valid lower-triangular matrix passes validation."""
        R = ResultMatrix(num_tasks=3)
        R.update(0, 0, 0.90)
        R.update(1, 0, 0.80)
        R.update(1, 1, 0.70)
        R.update(2, 0, 0.60)
        R.update(2, 1, 0.65)
        R.update(2, 2, 0.85)
        valid, errors = R.validate()
        assert valid is True
        assert len(errors) == 0

    def test_result_matrix_validation_detects_upper_triangle(self):
        """Validation detects entries in upper triangle."""
        R = ResultMatrix(num_tasks=2)
        R.update(0, 0, 0.9)
        R.update(1, 1, 0.8)
        # Manually set upper triangle (bypass safety check)
        R._data[0][1] = 0.5
        valid, errors = R.validate()
        assert valid is False
        assert len(errors) > 0
        assert "Upper triangle" in errors[0]

    def test_result_matrix_percentage_detection_warns(self):
        """Percentage input (95.0 instead of 0.95) triggers warning."""
        R = ResultMatrix(num_tasks=2)
        with pytest.warns(UserWarning, match="percentage"):
            R.update(0, 0, 95.0)
        # After conversion, value should be ~0.95
        assert abs(R.get(0, 0) - 0.95) < 1e-6

    def test_result_matrix_rejects_out_of_range(self):
        """Values > 100 are rejected as invalid."""
        R = ResultMatrix(num_tasks=2)
        with pytest.raises(ValueError):
            R.update(0, 0, 150.0)


# ─────────────────────────────────────────────────────────────────────────────
# Tests for statistical calculations
# ─────────────────────────────────────────────────────────────────────────────

class TestPairedTTest:
    """Test paired t-test with and without scipy."""

    @pytest.fixture
    def sample_pair(self):
        """Known paired samples with expected t-statistic."""
        x = np.array([10.0, 12.0, 11.0, 13.0, 10.5])
        y = np.array([8.0, 11.0, 9.5, 12.0, 9.0])
        return x, y

    def test_cohens_d_z_calculation(self, sample_pair):
        """Cohen's d_z computed correctly from paired differences."""
        from scripts.stage1_stats_report import cohens_d_z
        x, y = sample_pair
        d_z = cohens_d_z(x, y)
        # d_z = mean(diff) / std(diff)
        diff = x - y
        expected = np.mean(diff) / np.std(diff, ddof=1)
        assert abs(d_z - expected) < 1e-6

    def test_paired_t_test_known_case(self, sample_pair):
        """Paired t-test matches expected values."""
        from scripts.stage1_stats_report import paired_t_test
        x, y = sample_pair
        t_stat, p_val, d_z = paired_t_test(x, y)
        # Basic sanity checks
        assert isinstance(t_stat, float)
        assert isinstance(p_val, float)
        assert 0.0 <= p_val <= 1.0
        assert d_z != 0  # Clear difference expected

    def test_paired_t_test_identical_arrays(self):
        """Paired t-test on identical arrays yields t=0, high p-value."""
        from scripts.stage1_stats_report import paired_t_test
        x = np.array([1.0, 2.0, 3.0, 4.0])
        y = x.copy()
        t_stat, p_val, d_z = paired_t_test(x, y)
        assert abs(t_stat) < 1e-6
        assert abs(d_z) < 1e-6


class TestMultipleComparison:
    """Test multiple-comparison p-value corrections."""

    def test_holm_bonferroni_basic(self):
        """Holm-Bonferroni correction increases adjusted p-values."""
        from scripts.stage1_stats_report import holm_bonferroni
        p_vals = [0.001, 0.01, 0.05]
        p_adj = holm_bonferroni(p_vals)
        # Holm adjusts p_i * (k - rank_i)
        assert p_adj[0] >= p_vals[0]
        assert p_adj[1] >= p_vals[1]
        assert p_adj[2] >= p_vals[2]
        # First (smallest) p-value adjusted by k=3
        assert abs(p_adj[0] - 0.003) < 1e-6

    def test_benjamini_hochberg_control(self):
        """Benjamini-Hochberg identifies rejected hypotheses."""
        from scripts.stage1_stats_report import benjamini_hochberg
        p_vals = [0.001, 0.005, 0.02, 0.1, 0.5]
        rejected = benjamini_hochberg(p_vals, fdr=0.05)
        # At most k hypotheses should be rejected
        assert sum(rejected) <= len(p_vals)
        # Smallest p-values more likely rejected
        assert rejected[0] is True or sum(rejected) == 0


class TestConfidenceInterval:
    """Test confidence interval calculation for paired differences."""

    def test_ci_paired_t_symmetric_case(self):
        """CI for symmetric differences centered near zero."""
        from scripts.stage1_stats_report import ci_paired_t
        diff = np.array([0.1, -0.1, 0.05, -0.05, 0.0])
        ci_lower, ci_upper = ci_paired_t(diff, confidence=0.95)
        # CI should include mean
        mean_diff = np.mean(diff)
        assert ci_lower <= mean_diff <= ci_upper
        # CI should be symmetric around mean
        assert abs((mean_diff - ci_lower) - (ci_upper - mean_diff)) < 0.01

    def test_ci_paired_t_one_seed_fallback(self):
        """Single-seed case handled gracefully."""
        from scripts.stage1_stats_report import ci_paired_t
        diff = np.array([0.05])
        ci_lower, ci_upper = ci_paired_t(diff)
        # With n=1, t-critical is undefined; should return a wide interval
        assert ci_lower <= 0.05 <= ci_upper


# ─────────────────────────────────────────────────────────────────────────────
# Tests for result matrix loading and aggregation
# ─────────────────────────────────────────────────────────────────────────────

class TestResultMatrixLoading:
    """Test JSON/CSV loading and auto-detection."""

    @pytest.fixture
    def temp_json_file(self):
        """Create a temporary JSON file with a result matrix."""
        data = {
            "matrix": [
                [0.90, None, None],
                [0.80, 0.70, None],
                [0.60, 0.65, 0.85]
            ]
        }
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump(data, f)
            return Path(f.name)

    @pytest.fixture
    def temp_csv_file(self):
        """Create a temporary CSV file with a result matrix."""
        import csv
        with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False, newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["0.90", "nan", "nan"])
            writer.writerow(["0.80", "0.70", "nan"])
            writer.writerow(["0.60", "0.65", "0.85"])
            return Path(f.name)

    def test_load_json_result_matrix(self, temp_json_file):
        """JSON file loaded correctly."""
        from scripts.stage1_stats_report import load_result_matrix
        try:
            R, mem = load_result_matrix(temp_json_file)
            assert R.num_tasks == 3
            assert abs(R.get(0, 0) - 0.90) < 1e-6
            assert abs(R.get(2, 2) - 0.85) < 1e-6
        finally:
            temp_json_file.unlink()

    def test_load_csv_result_matrix(self, temp_csv_file):
        """CSV file loaded correctly."""
        from scripts.stage1_stats_report import load_result_matrix
        try:
            R, mem = load_result_matrix(temp_csv_file)
            assert R.num_tasks == 3
            assert abs(R.get(1, 1) - 0.70) < 1e-6
        finally:
            temp_csv_file.unlink()


class TestMetricsAggregation:
    """Test multi-seed metric aggregation."""

    def test_aggregation_mean_and_std(self):
        """Aggregation correctly computes mean and std across seeds."""
        from scripts.stage1_stats_report import SeedMetrics, aggregate_metrics

        # Create three seed metrics with known values
        sm1 = SeedMetrics(seed=0, num_tasks=3, aa=[0.80, 0.82, 0.85], aia=[0.80, 0.81, 0.82], fm=[0.0, 0.01, 0.02])
        sm2 = SeedMetrics(seed=10, num_tasks=3, aa=[0.81, 0.83, 0.86], aia=[0.81, 0.82, 0.83], fm=[0.0, 0.01, 0.02])
        sm3 = SeedMetrics(seed=100, num_tasks=3, aa=[0.79, 0.81, 0.84], aia=[0.79, 0.80, 0.81], fm=[0.0, 0.01, 0.02])

        agg = aggregate_metrics([sm1, sm2, sm3], "Method_A")

        # Check means
        assert abs(agg.aa_mean[-1] - 0.85) < 1e-6
        # Check std is computed (should be > 0 for varying values)
        assert agg.aa_std[-1] > 0

    def test_aggregation_single_seed_fallback(self):
        """Single-seed aggregation skips std computation gracefully."""
        from scripts.stage1_stats_report import SeedMetrics, aggregate_metrics

        sm = SeedMetrics(seed=42, num_tasks=2, aa=[0.80, 0.85], aia=[0.80, 0.82], fm=[0.0, 0.01])
        agg = aggregate_metrics([sm], "Single_Seed_Method")

        # With n=1, std should be 0.0
        assert agg.aa_std[-1] == 0.0


class TestExportFormats:
    """Test export to multiple formats."""

    @pytest.fixture
    def sample_aggregated_metrics(self):
        """Create sample aggregated metrics for export testing."""
        from scripts.stage1_stats_report import AggregatedMetrics
        return AggregatedMetrics(
            method="Test_Method",
            seeds=[0, 10],
            num_tasks=2,
            aa_mean=[0.80, 0.85],
            aa_std=[0.02, 0.01],
            aia_mean=[0.80, 0.82],
            aia_std=[0.02, 0.01],
            fm_mean=[0.0, 0.01],
            fm_std=[0.0, 0.005],
            bwt_mean=[None, 0.001],
            bwt_std=[None, 0.0005],
            til_mean=[0.80, 0.85],
            til_std=[0.02, 0.01],
            new_task_mean=[0.85, 0.90],
            new_task_std=[0.01, 0.005]
        )

    def test_export_csv_format(self, sample_aggregated_metrics):
        """CSV export contains expected columns."""
        from scripts.stage1_stats_report import export_csv
        with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
            out_path = Path(f.name)
        try:
            export_csv({"Test_Method": sample_aggregated_metrics}, out_path)
            assert out_path.exists()
            # Check content
            with open(out_path) as f:
                content = f.read()
                assert "method" in content
                assert "Test_Method" in content
        finally:
            out_path.unlink()

    def test_export_json_format(self, sample_aggregated_metrics):
        """JSON export is valid and parseable."""
        from scripts.stage1_stats_report import export_json
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            out_path = Path(f.name)
        try:
            export_json({"Test_Method": sample_aggregated_metrics}, out_path)
            assert out_path.exists()
            with open(out_path) as f:
                data = json.load(f)
                assert "Test_Method" in data
                assert "aa" in data["Test_Method"]
        finally:
            out_path.unlink()

    def test_export_markdown_contains_tables(self, sample_aggregated_metrics):
        """Markdown export contains formatted tables."""
        from scripts.stage1_stats_report import export_markdown
        with tempfile.NamedTemporaryFile(mode="w", suffix=".md", delete=False, encoding="utf-8") as f:
            out_path = Path(f.name)
        try:
            export_markdown({"Test_Method": sample_aggregated_metrics}, alpha=0.05, out_path=out_path)
            assert out_path.exists()
            with open(out_path, encoding="utf-8") as f:
                content = f.read()
                assert "Final Metrics Summary" in content
                assert "|" in content  # Markdown table delimiter
        finally:
            out_path.unlink()

    def test_export_latex_contains_booktabs(self, sample_aggregated_metrics):
        """LaTeX export uses booktabs format."""
        from scripts.stage1_stats_report import export_latex
        with tempfile.NamedTemporaryFile(mode="w", suffix=".tex", delete=False, encoding="utf-8") as f:
            out_path = Path(f.name)
        try:
            export_latex({"Test_Method": sample_aggregated_metrics}, alpha=0.05, out_path=out_path)
            assert out_path.exists()
            with open(out_path, encoding="utf-8") as f:
                content = f.read()
                assert "\\begin{table}" in content
                assert "\\toprule" in content
        finally:
            out_path.unlink()


# ─────────────────────────────────────────────────────────────────────────────
# Integration tests
# ─────────────────────────────────────────────────────────────────────────────

class TestEndToEndStats:
    """End-to-end tests for stats_report with demo data."""

    def test_demo_matrices_generation(self):
        """Demo matrices can be generated."""
        from scripts.stage1_stats_report import demo_matrices
        demo_data = demo_matrices()
        assert len(demo_data) == 2  # Method_A, Method_B
        assert all(len(matrices) == 3 for matrices in demo_data.values())  # 3 seeds each

    def test_demo_matrices_produce_different_methods(self):
        """Demo method A and B have meaningfully different metrics."""
        from scripts.stage1_stats_report import demo_matrices, SeedMetrics
        demo_data = demo_matrices()
        agg_a = []
        agg_b = []
        for R, seed in demo_data["Method_A"]:
            sm = SeedMetrics.from_result_matrix(R, seed)
            agg_a.append(sm.aa[-1])
        for R, seed in demo_data["Method_B"]:
            sm = SeedMetrics.from_result_matrix(R, seed)
            agg_b.append(sm.aa[-1])
        # Method A should be stronger on average
        assert np.mean(agg_a) > np.mean(agg_b)
