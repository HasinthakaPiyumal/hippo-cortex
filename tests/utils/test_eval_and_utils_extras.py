"""
CPU-only unit tests for:
  - hippocortex/utils/seed.py
  - hippocortex/utils/logging.py
  - scripts/stage1_stats_report.py (hand-computed stats, validation, exports)
"""
from __future__ import annotations

import csv
import json
import logging
import math
import random
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SCRIPTS_DIR = _REPO_ROOT / "scripts"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

import stage1_stats_report as ssr  # noqa: E402
from hippocortex.utils import logging as hc_logging  # noqa: E402
from hippocortex.utils.seed import set_seed  # noqa: E402


# ---------------------------------------------------------------------------
# hippocortex/utils/seed.py
# ---------------------------------------------------------------------------


class TestSetSeed:
    def test_reproducibility_random_numpy_torch(self):
        set_seed(123)
        r1 = [random.random() for _ in range(5)]
        n1 = np.random.rand(5)
        t1 = torch.rand(5)

        set_seed(123)
        r2 = [random.random() for _ in range(5)]
        n2 = np.random.rand(5)
        t2 = torch.rand(5)

        assert r1 == r2
        np.testing.assert_array_equal(n1, n2)
        assert torch.equal(t1, t2)

    def test_different_seeds_differ(self):
        set_seed(0)
        t0 = torch.rand(4)
        set_seed(10)
        t10 = torch.rand(4)
        assert not torch.equal(t0, t10)

    def test_sets_cudnn_deterministic_flags(self):
        set_seed(7)
        assert torch.backends.cudnn.deterministic is True
        assert torch.backends.cudnn.benchmark is False


# ---------------------------------------------------------------------------
# hippocortex/utils/logging.py
# ---------------------------------------------------------------------------


class TestLoggingUtils:
    def test_get_logger_duplicate_handler_guard(self):
        name = "hippocortex.tests.dup_guard_check"
        raw = logging.getLogger(name)
        raw.handlers.clear()

        logger1 = hc_logging.get_logger(name)
        assert len(logger1.handlers) == 1
        assert logger1.level == logging.INFO

        logger2 = hc_logging.get_logger(name)
        assert logger2 is logger1
        assert len(logger2.handlers) == 1

        # Clean up global logging registry state
        raw.handlers.clear()

    def test_init_wandb_delegates_to_wandb_logger(self, tmp_path):
        cfg = OmegaConf.create(
            {
                "logging": {
                    "use_wandb": False,
                    "wandb_project": "hippocortex-stage1",
                    "checkpoint_dir": str(tmp_path),
                }
            }
        )
        with patch("hippocortex.utils.wandb_logger.init") as mock_init:
            hc_logging.init_wandb(cfg, run_name="ignored_deprecated")
        mock_init.assert_called_once_with(cfg)


# ---------------------------------------------------------------------------
# scripts/stage1_stats_report.py — validation & loading
# ---------------------------------------------------------------------------


class TestValidationAndLoading:
    def test_fraction_matrix_validates_without_warning(self):
        raw = [[0.9, None], [0.7, 0.8]]
        R, scale = ssr.validate_and_build_matrix(raw, context="frac_test")
        assert scale == "fraction"
        assert R.get(0, 0) == pytest.approx(0.9)
        assert R.get(1, 0) == pytest.approx(0.7)
        assert R.get(1, 1) == pytest.approx(0.8)

    def test_percentage_matrix_warns_and_normalizes(self):
        raw = [[90.0, None], [70.0, 80.0]]
        with pytest.warns(UserWarning, match="percentage"):
            R, scale = ssr.validate_and_build_matrix(raw, context="pct_test")
        assert scale == "percent"
        assert R.get(0, 0) == pytest.approx(0.90)
        assert R.get(1, 0) == pytest.approx(0.70)
        assert R.get(1, 1) == pytest.approx(0.80)

    def test_accepts_zero_upper_triangle_from_finetune_runner(self):
        raw = [[85.0, 0.0], [65.0, 80.0]]
        with pytest.warns(UserWarning, match="percentage"):
            R, scale = ssr.validate_and_build_matrix(raw, context="ft_zero_upper")
        assert scale == "percent"
        assert R.get(1, 0) == pytest.approx(0.65)

    def test_rejects_nonzero_upper_triangle(self):
        raw = [[0.9, 0.5], [0.7, 0.8]]
        with pytest.raises(ValueError, match="upper-triangular"):
            ssr.validate_and_build_matrix(raw, context="bad_upper")

    def test_rejects_missing_or_nan_lower_entry(self):
        with pytest.raises(ValueError, match="missing or NaN"):
            ssr.validate_and_build_matrix([[0.9, None], [float("nan"), 0.8]])
        with pytest.raises(ValueError, match="missing or NaN"):
            ssr.validate_and_build_matrix([[0.9, None], [None, 0.8]])

    def test_rejects_negative_or_above_100(self):
        with pytest.raises(ValueError, match="negative"):
            ssr.validate_and_build_matrix([[-0.1]])
        with pytest.raises(ValueError, match="exceeds 100"):
            ssr.validate_and_build_matrix([[105.0]])

    def test_rejects_non_square_matrix(self):
        with pytest.raises(ValueError, match="square"):
            ssr.validate_and_build_matrix([[0.9], [0.7, 0.8]])

    def test_load_json_single_and_csv_runs(self, tmp_path):
        json_path = tmp_path / "run.json"
        json_path.write_text(
            json.dumps(
                {
                    "method": "drift_mapped",
                    "seed": 0,
                    "n_tasks": 2,
                    "R": [[0.9, None], [0.75, 0.82]],
                    "TIL": 0.88,
                    "memory_mb": 1.25,
                }
            ),
            encoding="utf-8",
        )
        j_runs = ssr.load_json_runs(json_path)
        assert len(j_runs) == 1
        assert j_runs[0].method == "drift_mapped"
        assert j_runs[0].memory_mb == pytest.approx(1.25)

        csv_path = tmp_path / "runs.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["method", "seed", "task_i", "task_j", "accuracy", "memory_mb"])
            writer.writerows(
                [
                    ["plain_head", 0, 0, 0, 0.90, 0.0],
                    ["plain_head", 0, 1, 0, 0.40, 0.0],
                    ["plain_head", 0, 1, 1, 0.85, 0.0],
                ]
            )
        c_runs = ssr.load_csv_runs(csv_path)
        assert len(c_runs) == 1
        assert c_runs[0].matrix.get(1, 0) == pytest.approx(0.40)


# ---------------------------------------------------------------------------
# scripts/stage1_stats_report.py — hand-computed statistics
# ---------------------------------------------------------------------------


class TestStatistics:
    def test_paired_ttest_hand_computed_and_fallback_matches_scipy(self):
        # Differences d = [0.02, 0.04, 0.06]
        # mean(d) = 0.04, var(d, ddof=1) = 0.0004, std(d) = 0.02
        # se = 0.02 / sqrt(3), t = 0.04 / (0.02 / sqrt(3)) = 2 * sqrt(3) ≈ 3.4641016
        # d_z = mean(d) / std(d) = 2.0
        a = [0.62, 0.64, 0.66]
        b = [0.60, 0.60, 0.60]

        res_scipy = ssr.paired_ttest(a, b, common_seeds=(0, 10, 100), alpha=0.05, use_scipy=True)
        res_exact = ssr.paired_ttest(a, b, common_seeds=(0, 10, 100), alpha=0.05, use_scipy=False)

        expected_t = 2.0 * math.sqrt(3.0)
        assert res_scipy.mean_diff == pytest.approx(0.04, abs=1e-12)
        assert res_scipy.std_diff == pytest.approx(0.02, abs=1e-12)
        assert res_scipy.t_stat == pytest.approx(expected_t, rel=1e-10)
        assert res_scipy.cohens_dz == pytest.approx(2.0, rel=1e-10)
        assert res_scipy.df == 2

        assert res_exact.backend == "exact_fallback"
        assert res_exact.t_stat == pytest.approx(res_scipy.t_stat, rel=1e-10)
        assert res_exact.p_value == pytest.approx(res_scipy.p_value, abs=1e-10)
        assert res_exact.ci_low == pytest.approx(res_scipy.ci_low, abs=1e-9)
        assert res_exact.ci_high == pytest.approx(res_scipy.ci_high, abs=1e-9)
        assert res_exact.cohens_dz == pytest.approx(res_scipy.cohens_dz, rel=1e-10)

    def test_paired_ttest_single_seed_fallback(self):
        res = ssr.paired_ttest([0.75], [0.60], common_seeds=(0,))
        assert res.status == "insufficient_seeds"
        assert res.n_pairs == 1
        assert res.mean_diff == pytest.approx(0.15)
        assert res.std_diff is None
        assert res.t_stat is None
        assert res.p_value is None

    def test_paired_ttest_zero_variance(self):
        r_same = ssr.paired_ttest([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
        assert r_same.status == "zero_variance"
        assert r_same.t_stat == pytest.approx(0.0)
        assert r_same.p_value == pytest.approx(1.0)
        assert r_same.cohens_dz == pytest.approx(0.0)

        r_shift = ssr.paired_ttest([0.6, 0.7, 0.8], [0.5, 0.6, 0.7])
        assert r_shift.status == "zero_variance"
        assert math.isinf(r_shift.t_stat) and r_shift.t_stat > 0
        assert r_shift.p_value == pytest.approx(0.0)
        assert r_shift.cohens_dz is None

    def test_holm_bonferroni_hand_computed(self):
        # Sorted: [0.01, 0.04, 0.03] -> order indices [0, 2, 1]
        # m=3: rank 0: 3*0.01=0.03, rank 1: 2*0.03=0.06, rank 2: 1*0.04=0.04 -> cummax => 0.06
        adj = ssr.holm_bonferroni([0.01, 0.04, None, 0.03])
        assert adj[0] == pytest.approx(0.03)
        assert adj[1] == pytest.approx(0.06)
        assert adj[2] is None
        assert adj[3] == pytest.approx(0.06)

    def test_benjamini_hochberg_hand_computed(self):
        # Sorted: [0.01, 0.03, 0.04], m=3
        # raw: rank 0: (3/1)*0.01=0.03, rank 1: (3/2)*0.03=0.045, rank 2: (3/3)*0.04=0.04
        # cummin from right: [0.03, 0.04, 0.04]
        adj = ssr.benjamini_hochberg([0.01, 0.04, None, 0.03])
        assert adj[0] == pytest.approx(0.03)
        assert adj[1] == pytest.approx(0.04)
        assert adj[2] is None
        assert adj[3] == pytest.approx(0.04)

    def test_summary_stat_single_seed_format(self):
        st = ssr.summarize_values([0.71234])
        assert st.n == 1
        assert st.std is None
        assert st.format_pct() == "71.23"

    def test_fm_vs_bwt_and_old_new_metrics(self):
        # Task 0 starts at 0.80, improves to 0.90 at task 1, drops to 0.60 at task 2.
        # FM_2 for j=0: peak=0.90, final=0.60, drop=0.30
        # BWT_2 for j=0: final - diag = 0.60 - 0.80 = -0.20 (differs from -FM_2!)
        R, _ = ssr.validate_and_build_matrix(
            [
                [0.80, None, None],
                [0.90, 0.70, None],
                [0.60, 0.65, 0.85],
            ]
        )
        run = ssr.SeedRun(method="m", seed=0, matrix=R, scale_detected="fraction")
        sm = ssr.compute_seed_metrics(run)
        assert sm.fm == pytest.approx((0.30 + 0.05) / 2.0)
        assert sm.bwt == pytest.approx((-0.20 - 0.05) / 2.0)
        assert sm.new_acc == pytest.approx(0.85)
        assert sm.old_acc == pytest.approx((0.60 + 0.65) / 2.0)


# ---------------------------------------------------------------------------
# scripts/stage1_stats_report.py — exporters
# ---------------------------------------------------------------------------


class TestExporters:
    def test_demo_export_all_formats(self, tmp_path):
        rc = ssr.main(["--demo", "--out-dir", str(tmp_path), "--format", "all"])
        assert rc == 0

        md_text = (tmp_path / "report.md").read_text(encoding="utf-8")
        assert "Multi-Seed Summary" in md_text
        assert "Old-Task vs New-Task" in md_text
        assert "Task-by-Task Final Accuracy" in md_text
        assert "Pairwise Two-Sided Paired t-Tests" in md_text
        assert "Memory Efficiency Summary" in md_text

        tex_text = (tmp_path / "report_table.tex").read_text(encoding="utf-8")
        assert r"\toprule" in tex_text
        assert r"\midrule" in tex_text
        assert r"\bottomrule" in tex_text
        assert r"drift\_mapped" in tex_text

        payload = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
        assert set(payload["methods"].keys()) == {"plain_head", "stale_sleep", "drift_mapped"}
        assert len(payload["pairwise_tests"]) == 6
        assert len(payload["task_deltas"]) == 5

        with (tmp_path / "summary.csv").open(newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == 3

        with (tmp_path / "pairwise_stats.csv").open(newline="", encoding="utf-8") as f:
            p_rows = list(csv.DictReader(f))
        assert len(p_rows) == 6
        assert "p_holm" in p_rows[0] and "p_bh" in p_rows[0]

        with (tmp_path / "memory_efficiency.csv").open(newline="", encoding="utf-8") as f:
            m_rows = list(csv.DictReader(f))
        assert len(m_rows) == 3
        # Baseline plain_head has delta_memory_mb=0 -> aa_gain_per_mb must be blank (no div-by-zero)
        plain = next(r for r in m_rows if r["method"] == "plain_head")
        assert plain["aa_gain_per_mb"] == ""
